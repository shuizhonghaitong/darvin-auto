"""WebSocket ASR must share the loaded model and preserve VAD segments."""

from __future__ import annotations

import types

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (installs ROS stubs)


def test_ws_handler_reuses_the_bundle_adapter(monkeypatch):
    import main
    from plugins import asr

    adapter = object()
    bundle = types.SimpleNamespace(
        _plugins=[types.SimpleNamespace(PREFIX="asr", _adapter=adapter)])
    monkeypatch.setattr(main, "_bundle", bundle)

    def fail_build(*args, **kwargs):
        raise AssertionError("websocket path built a second ASR adapter")

    monkeypatch.setattr(asr, "_build_asr_adapter", fail_build)
    assert main._get_shared_asr_adapter({}) is adapter


def test_vad_session_queues_every_completed_segment():
    from plugins import asr

    class _Segment:
        def __init__(self, start, samples):
            self.start = start
            self.samples = samples

    class _Vad:
        def __init__(self):
            self.pending = [_Segment(2, [0.5] * 2), _Segment(8, [-0.5] * 3)]

        def empty(self):
            return not self.pending

        @property
        def front(self):
            return self.pending[0]

        def pop(self):
            self.pending.pop(0)

    session = asr.VadSession.__new__(asr.VadSession)
    session._vad = _Vad()
    session._speech_start_ts = 1.25
    session._silence_ms = 0
    session._pre_roll_ms = 500
    session._history = asr.PcmHistory(32)
    session._completed = asr.deque()
    session._history.append(b"\x01\x00" * 16)

    session._collect_pending(end_ts=2.0)
    items = session._drain_completed()

    assert len(items) == 2, "a later segment must not overwrite an earlier one"
    assert session._drain_completed() == [], "draining must empty the queue"
    assert len(items[0][0]) > 2 * 2  # includes PCM pre-roll before sample 2
    assert items[1][1] == 2.0  # speech timestamp is consumed once
