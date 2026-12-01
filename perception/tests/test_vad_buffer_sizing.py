"""The VAD circular buffer must be big enough for sherpa's force-cut to fire.

sherpa-onnx force-cuts an over-long utterance from the top of
``VoiceActivityDetector::AcceptWaveform``::

    if (buffer_.Size() > max_utterance_length_) {   // max_speech_duration
      model_->SetMinSilenceDuration(0.1);
      model_->SetThreshold(0.90);
    }

but ``CircularBuffer::Push`` resizes — and logs ``Overflow! ... Increase
capacity to:`` — as soon as ``n + size > capacity``
(``buffer_size_in_seconds``). ``Size()`` therefore cannot exceed
``max_utterance_length_`` unless ``Push`` has *already* overflowed, so setting
both to the same number makes the escape hatch structurally unreachable.

That is what shipped: both were 30. Counting out loud for 30 s produced the
overflow warning, a doubling of the buffer to 60 s that sherpa never gives
back, a 33.4 s segment rather than a 30 s one, and a spurious 1.1 s fragment
right after it (the force-cut leaves threshold 0.90 / min_silence 0.1 s in
place until the buffer drains).

These tests reproduce sherpa's own arithmetic rather than just asserting
``VAD_BUFFER_S > VAD_MAX_SPEECH_S``, so they stay honest if either constant
moves.
"""

import pytest

from plugins.asr import SAMPLE_RATE, VAD_BUFFER_S, VAD_MAX_SPEECH_S

# Silero window/shift used at plugins/asr.py's VAD config (window_size=512).
WINDOW_SHIFT = 512


def _simulate_continuous_speech(max_speech_s, buffer_s):
    """Push windows of unbroken speech; report which guard trips first.

    Mirrors CircularBuffer::Push and the AcceptWaveform force-cut check. During
    speech nothing is popped, so Size() just grows one window_shift at a time.

    Returns ``('force_cut', n)`` or ``('overflow', n)`` for the sample count at
    which that happened.
    """
    capacity = int(SAMPLE_RATE * buffer_s)
    max_utterance_length = int(SAMPLE_RATE * max_speech_s)
    size = 0
    # Bound the loop well past either guard so a bug cannot hang the suite.
    for _ in range(int(SAMPLE_RATE * (buffer_s + max_speech_s) / WINDOW_SHIFT)):
        # AcceptWaveform checks before pushing this batch of windows.
        if size > max_utterance_length:
            return "force_cut", size
        if WINDOW_SHIFT + size > capacity:
            return "overflow", size
        size += WINDOW_SHIFT
    raise AssertionError("neither guard tripped")


def test_force_cut_fires_before_the_buffer_overflows():
    outcome, _ = _simulate_continuous_speech(VAD_MAX_SPEECH_S, VAD_BUFFER_S)
    assert outcome == "force_cut", (
        "the circular buffer overflows before sherpa can force-cut a long "
        "utterance; VAD_BUFFER_S must exceed VAD_MAX_SPEECH_S by more than "
        "one window"
    )


def test_equal_sizes_are_the_regression_this_guards_against():
    # The shipped-and-broken configuration, kept as the negative control: it is
    # what makes the test above more than a restatement of `>`.
    outcome, _ = _simulate_continuous_speech(30, 30)
    assert outcome == "overflow"


def test_force_cut_has_room_to_actually_cut():
    # The force-cut does not truncate on the spot — it tightens the VAD and
    # waits for 0.1 s of silence at threshold 0.90. The buffer has to hold the
    # speech that keeps arriving in the meantime, so leave at least a second of
    # headroom past the force-cut point rather than a single window.
    assert (VAD_BUFFER_S - VAD_MAX_SPEECH_S) * SAMPLE_RATE >= SAMPLE_RATE


def test_pcm_history_outlives_the_longest_possible_segment():
    # _vad_worker sizes PcmHistory at VAD_BUFFER_S + 1 so pre_roll() can still
    # address the samples immediately before a maximum-length segment.
    from plugins.asr import PcmHistory

    history = PcmHistory(SAMPLE_RATE * (VAD_BUFFER_S + 1))
    longest_segment = int(SAMPLE_RATE * VAD_BUFFER_S)
    pre_roll = SAMPLE_RATE // 2

    history.append(b"\x00\x00" * (pre_roll + longest_segment))
    got = history.pre_roll(
        segment_start=pre_roll,
        segment_samples=longest_segment,
        pre_roll_samples=pre_roll,
        silence_samples=0,
    )
    assert len(got) == pre_roll * 2


def test_vad_worker_is_called_with_the_arguments_it_declares():
    """`_vad_worker` runs in a spawned process, so a stale positional argument
    is not a TypeError at import — it is a child that dies on start, with the
    parent reporting only that no audio ever arrived. Removing the `kws_cfg`
    parameter is exactly the kind of change that leaves one behind.
    """
    import inspect
    import re

    from plugins import asr

    params = inspect.signature(asr._vad_worker).parameters
    call = re.search(
        r"target=_vad_worker,\s*args=\((.*?)\),\s*\n\s*daemon=True",
        inspect.getsource(asr), re.S,
    )
    assert call, "could not find the Process(target=_vad_worker, ...) call site"
    args = [a.strip() for a in call.group(1).replace("\n", " ").split(",") if a.strip()]
    assert len(args) == len(params), (
        f"_vad_worker takes {len(params)} arguments {list(params)} but is called "
        f"with {len(args)}: {args}"
    )


def test_stop_flushes_and_emits_the_active_vad_segment(monkeypatch):
    """The online 50-65 s cases ended on a silence boundary; stopping the card
    while the VAD still held un-emitted speech dropped that tail. The worker
    must flush() on exit and push the buffered utterance to the result queue.
    """
    import queue
    import sys
    import types

    from plugins import asr
    from utils import model_downloader

    class _Segment:
        samples = [0] * 9000  # 18,000 PCM bytes > the 500 ms emit floor
        start = 0

    class _Vad:
        def __init__(self, _config, buffer_size_in_seconds=None):
            self._pending = [_Segment()]
            self._flushed = False

        def empty(self):
            return not (self._flushed and self._pending)

        def flush(self):
            self._flushed = True

        @property
        def front(self):
            return self._pending[0]

        def pop(self):
            self._pending.pop(0)

        def accept_waveform(self, _samples):
            pass

        def is_speech_detected(self):
            return False

    class _Queue:
        def __init__(self):
            self.items = []

        def get(self, timeout=None):
            raise queue.Empty

        def put(self, item):
            self.items.append(item)

    class _Stop:
        def is_set(self):
            return True

    fake = types.ModuleType("sherpa_onnx")
    fake.VadModelConfig = lambda **kwargs: kwargs
    fake.SileroVadModelConfig = lambda **kwargs: kwargs
    fake.VoiceActivityDetector = _Vad
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr(model_downloader, "ensure_model", lambda *a, **k: None)

    result_q = _Queue()
    asr._vad_worker(_Queue(), result_q, _Stop(), "silero", 0.35, 400)

    utterances = [item for item in result_q.items if isinstance(item, tuple)
                  and len(item) == 5]
    assert len(utterances) == 1, result_q.items
    assert len(utterances[0][0]) == 18000


def test_overlong_flushed_segment_is_split_before_the_decoder(monkeypatch):
    """Even if a VAD version hands us a 12.5 s segment, the worker must emit
    <=12 s chunks. This is the Python-side guarantee behind the 600 ms SDK
    target: one long AED decode must not sit on the worker for 2-15 s.

    The 0.5 s of capture history becomes pre-roll on the first chunk only. Chunk
    timestamps must stay contiguous and the last one must end where the original
    utterance ended, otherwise wake-direction windows point at the wrong audio.
    """
    import queue
    import sys
    import types

    from plugins import asr
    from utils import model_downloader

    class _Segment:
        samples = [0] * int(SAMPLE_RATE * 12.5)
        start = SAMPLE_RATE // 2

    class _Vad:
        def __init__(self, _config, buffer_size_in_seconds=None):
            self._pending = [_Segment()]
            self._flushed = False

        def empty(self):
            return not (self._flushed and self._pending)

        def flush(self):
            self._flushed = True

        @property
        def front(self):
            return self._pending[0]

        def pop(self):
            self._pending.pop(0)

        def accept_waveform(self, _samples):
            pass

        def is_speech_detected(self):
            return False

    class _InputQueue:
        def __init__(self):
            self.items = [(b"\x00\x00" * SAMPLE_RATE, 100.0, True)]

        def get(self, timeout=None):
            if not self.items:
                raise queue.Empty
            return self.items.pop(0)

    class _ResultQueue:
        def __init__(self):
            self.items = []

        def put(self, item):
            self.items.append(item)

    class _Stop:
        def __init__(self):
            self.calls = 0

        def is_set(self):
            self.calls += 1
            return self.calls > 1

    fake = types.ModuleType("sherpa_onnx")
    fake.VadModelConfig = lambda **kwargs: kwargs
    fake.SileroVadModelConfig = lambda **kwargs: kwargs
    fake.VoiceActivityDetector = _Vad
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr(model_downloader, "ensure_model", lambda *a, **k: None)

    result_q = _ResultQueue()
    asr._vad_worker(_InputQueue(), result_q, _Stop(), "silero", 0.35, 400)

    utterances = [item for item in result_q.items if isinstance(item, tuple)
                  and len(item) == 5]
    durations = [len(item[0]) / 2 / SAMPLE_RATE for item in utterances]
    assert len(durations) == 2, durations
    assert all(duration <= VAD_MAX_SPEECH_S for duration in durations)
    assert durations == pytest.approx([12, 1])
    assert sum(durations) == pytest.approx(13)

    for previous, current in zip(utterances, utterances[1:]):
        assert current[1] == pytest.approx(previous[2])
    assert utterances[-1][2] == pytest.approx(101.0)
    assert utterances[0][3] > 0
    assert all(item[3] == 0 for item in utterances[1:])
