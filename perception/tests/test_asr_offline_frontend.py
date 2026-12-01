"""
Offline-ASR invariants for the robot ASR card (competition 244, run
agent-c4244261130000000000000245) — no hardware or network needed.

Run from the repo root:
    python -m pytest perception/tests -q

These lock in the B-board lessons:
  1. with PHANTHY_OFFLINE=1 a missing baked weight is a hard error
     (OfflineModelMissingError), never a silent runtime download;
  2. PHANTHY_MODELS_DIR rebases historical /models/... paths so the card
     loads image-baked weights instead of the host-mounted /models;
  3. the numpy-only audio front-end is length-preserving, never raises,
     and degrades to a logged no-op on failure (it ships disabled in R2);
  4. ASRPlugin init validates the loaded adapter's transcribe contract;
  5. _ASRNode refuses to report started while ROS2 I/O is unregistered.
"""

from __future__ import annotations

import os
import struct
import sys
import types
from pathlib import Path

import pytest

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

# plugins.asr imports sherpa_onnx lazily inside adapters, but the device
# registry test stubs it at module import; do the same so the suite runs
# off-robot and in CI without the wheel.
sys.modules.setdefault("sherpa_onnx", types.ModuleType("sherpa_onnx"))

from plugins import asr  # noqa: E402
from plugins.audio_frontend import AudioFrontend, build_from_config  # noqa: E402
from utils import model_downloader  # noqa: E402
from utils.model_downloader import OfflineModelMissingError  # noqa: E402


# ── 1. offline guard ─────────────────────────────────────────────────────────

def test_offline_missing_weight_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    with pytest.raises(OfflineModelMissingError):
        model_downloader.ensure_model("vad", str(tmp_path / "absent"))


def test_offline_present_weight_is_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    d = tmp_path / "vad"
    d.mkdir()
    (d / "silero_vad.onnx").write_bytes(b"fake-onnx")
    model_downloader.ensure_model("vad", str(d))  # must return, not raise


def test_online_missing_weight_still_downloads_path(tmp_path, monkeypatch):
    # PHANTHY_OFFLINE unset: the historical behaviour is to attempt the fetch.
    # We do NOT let it hit the network — stub the downloader and prove the
    # guard did not short-circuit it.
    monkeypatch.delenv("PHANTHY_OFFLINE", raising=False)
    called = []
    monkeypatch.setattr(
        model_downloader, "_download_model",
        lambda *a, **k: called.append(a[0]))
    model_downloader.ensure_model("vad", str(tmp_path / "absent"))
    assert called == ["vad"]


# ── 2. model-dir rebasing ─────────────────────────────────────────────────────

def test_rebase_model_dir_maps_models_root(monkeypatch):
    monkeypatch.setattr(asr, "MODELS_ROOT", "/opt/phanthy/asr_models")
    got = asr._rebase_model_dir("/models/sherpa-onnx/vad")
    assert got == "/opt/phanthy/asr_models/sherpa-onnx/vad"
    # already-absolute custom dirs are untouched
    assert asr._rebase_model_dir("/elsewhere/x") == "/elsewhere/x"
    # default root: identity
    monkeypatch.setattr(asr, "MODELS_ROOT", "/models")
    assert asr._rebase_model_dir("/models/sherpa-onnx/vad") == "/models/sherpa-onnx/vad"


def test_model_dir_for_respects_override(monkeypatch):
    monkeypatch.setattr(asr, "MODELS_ROOT", "/opt/phanthy/asr_models")
    spec = {"dir": "/models/sherpa-onnx/sensevoice"}
    assert asr._model_dir_for({}, spec) == "/opt/phanthy/asr_models/sherpa-onnx/sensevoice"


# ── 3. audio front-end ────────────────────────────────────────────────────────

def _pcm(seconds=1.0, rate=16000, freq=440.0, amp=0.3):
    import math
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *[int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)])


def test_frontend_process_preserves_length_and_dtype():
    fe = AudioFrontend(enabled=True, hpf_cutoff=100.0, ss_enabled=True,
                       ss_over=1.2, ss_floor_db=-25.0, agc_enabled=True)
    raw = _pcm(1.2)
    out = fe.process(raw)
    assert isinstance(out, bytes)
    assert len(out) == len(raw)
    assert struct.unpack("<2h", out[:4])[0] != 0  # signal survived


def test_frontend_disabled_is_identity():
    fe = AudioFrontend(enabled=False)
    raw = _pcm()
    assert fe.process(raw) is raw


def test_frontend_tiny_buffer_is_identity():
    fe = AudioFrontend(enabled=True)
    raw = struct.pack("<200h", *([123] * 200))  # 12.5 ms < 16 ms floor
    assert fe.process(raw) is raw


def test_frontend_numeric_failure_degrades_to_raw(monkeypatch):
    import numpy as np
    fe = AudioFrontend(enabled=True)
    monkeypatch.setattr("plugins.audio_frontend._highpass",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    raw = _pcm()
    out = fe.process(raw)
    assert out == raw  # logged no-op, never an exception, never silence


def test_build_from_config_defaults_and_overrides():
    fe = build_from_config({})
    assert fe.enabled is True
    fe2 = build_from_config({"frontend": {"enabled": False, "hpf_cutoff": 0.0}})
    assert fe2.enabled is False
    fe3 = build_from_config({"frontend": {"denoise": "/models/sherpa-onnx/denoise/gtcrn_simple.onnx"}})
    assert fe3.denoise_model.endswith("gtcrn_simple.onnx")
    assert build_from_config(None) is not None  # non-dict cfg tolerated


# ── 4. adapter callback contract ──────────────────────────────────────────────

class _GoodAdapter(asr.ASRAdapter):
    def transcribe(self, wav_bytes: bytes, language: str) -> str:
        return "你好"

    def transcribe_rich(self, wav_bytes, language, **kw):
        return {}

    def transcribe_aligned(self, wav_bytes, language, **kw):
        return {}


class _BrokenSigAdapter(asr.ASRAdapter):
    def transcribe(self, wav_bytes: bytes) -> str:  # missing `language`
        return "x"

    def transcribe_rich(self, wav_bytes, language, **kw):
        return {}

    def transcribe_aligned(self, wav_bytes, language, **kw):
        return {}


def test_validate_adapter_callbacks_accepts_good_adapter():
    asr._validate_adapter_callbacks(_GoodAdapter())  # must not raise
    asr._validate_adapter_callbacks(None)             # unset adapter: skipped
    asr._validate_adapter_callbacks(object())         # test stubs: skipped


def test_validate_adapter_callbacks_rejects_bad_signature():
    with pytest.raises(RuntimeError, match="transcribe"):
        asr._validate_adapter_callbacks(_BrokenSigAdapter())


# ── 5. ROS2 I/O registration before start ─────────────────────────────────────

def test_start_inner_refuses_without_registered_io(monkeypatch):
    msg = types.ModuleType("audio_msgs.msg")
    msg.AudioChunk = object
    monkeypatch.setitem(sys.modules, "audio_msgs.msg", msg)
    node = asr._ASRNode("/mic", object(), "zh-CN")
    monkeypatch.setattr(node, "create_subscription", lambda *a, **k: None)
    with pytest.raises(AssertionError, match="not registered"):
        node._start_inner()


def test_asr_node_carries_shared_frontend():
    fe = AudioFrontend(enabled=False)
    node = asr._ASRNode("/mic", object(), "zh-CN", frontend=fe)
    assert node._frontend is fe


# ── 6. end-to-end offline plugin init (measured on this host; skipped in CI) ──

_WEIGHTS = os.environ.get("ASR_EVAL_WEIGHTS", "/workspace/work/models/sherpa")
_PARAFORMER_WEIGHTS = Path(os.environ.get(
    "ASR_EVAL_PARAFORMER_WEIGHTS",
    "/workspace/work/models/r2/paraformer/sherpa-onnx-paraformer-zh-int8-2025-10-07"))
_FIRERED_WEIGHTS = Path(os.environ.get(
    "ASR_EVAL_FIRERED_WEIGHTS",
    "/workspace/work/models/r2/fire_red2/"
    "sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26"))


def _link_weights(root: Path) -> None:
    fr = root / "sherpa-onnx" / "firered-asr2-zh-en-int8"
    fr.mkdir(parents=True, exist_ok=True)
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"):
        src = _FIRERED_WEIGHTS / name
        dst = fr / name
        if src.is_file() and not dst.exists():
            dst.symlink_to(src)
    pf = root / "sherpa-onnx" / "paraformer-zh"
    pf.mkdir(parents=True, exist_ok=True)
    for name in ("model.int8.onnx", "tokens.txt"):
        src = _PARAFORMER_WEIGHTS / name
        dst = pf / name
        if src.is_file() and not dst.exists():
            dst.symlink_to(src)
    sv = root / "sherpa-onnx" / "sensevoice"
    sv.mkdir(parents=True, exist_ok=True)
    for name in ("model.int8.onnx", "tokens.txt"):
        src = Path(_WEIGHTS) / "sensevoice" / name
        dst = sv / name
        if src.is_file() and not dst.exists():
            dst.symlink_to(src)
    vad = root / "sherpa-onnx" / "vad"
    vad.mkdir(parents=True, exist_ok=True)
    denoise = root / "sherpa-onnx" / "denoise"
    for name, parent in (("silero_vad.onnx", vad), ("gtcrn_simple.onnx", denoise)):
        parent.mkdir(parents=True, exist_ok=True)
        src = Path(_WEIGHTS) / name
        dst = parent / name
        if src.is_file() and not dst.exists():
            dst.symlink_to(src)


@pytest.mark.skipif(
    not (_FIRERED_WEIGHTS / "encoder.int8.onnx").is_file()
    or not (_FIRERED_WEIGHTS / "tokens.txt").is_file()
    or not (Path(_WEIGHTS) / "silero_vad.onnx").is_file(),
    reason="baked dev weights not present (CI); measured on the dev host only")
def test_asrplugin_offline_sync_load_end_to_end(tmp_path, monkeypatch):
    """With PHANTHY_OFFLINE=1 and rebaked weights on disk, ASRPlugin init must
    synchronously load the R4 FireRedASR2 default, validate callbacks, keep the
    measured HPF100 front-end enabled, and fail the instant any weight is
    missing."""
    # Drop the module-level empty stub so the real wheel (with
    # OfflineRecognizer) is imported for this measured end-to-end case.
    monkeypatch.delitem(sys.modules, "sherpa_onnx", raising=False)
    import sherpa_onnx  # real wheel required for this test
    assert hasattr(sherpa_onnx, "OfflineRecognizer")
    _link_weights(tmp_path)
    monkeypatch.setattr(asr, "MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    plugin = asr.ASRPlugin(
        {"asr_model": "firered-asr2-zh-en", "device": "cpu", "num_threads": 2,
         "warmup": True, "firered_cuda_trial": False,
         "frontend": {"enabled": True, "hpf_cutoff": 100.0}}, executor=None,
    )
    assert isinstance(plugin._adapter, asr.SherpaOnnxFireRedAsrAdapter)
    asr._validate_adapter_callbacks(plugin._adapter)
    assert plugin._frontend is not None and plugin._frontend.enabled is True
    assert asr.SPEECH_THRESH == 0.35

    # delete the default model's tokens -> init must raise, never download
    os.unlink(str(tmp_path / "sherpa-onnx" / "firered-asr2-zh-en-int8" / "tokens.txt"))
    with pytest.raises(OfflineModelMissingError):
        asr.ASRPlugin(
            {"asr_model": "firered-asr2-zh-en", "device": "cpu", "num_threads": 2,
             "warmup": False, "firered_cuda_trial": False,
             "frontend": {"enabled": True, "hpf_cutoff": 100.0}},
            executor=None,
        )


@pytest.mark.skipif(
    not (_PARAFORMER_WEIGHTS / "model.int8.onnx").is_file()
    or not (Path(_WEIGHTS) / "silero_vad.onnx").is_file(),
    reason="rollback weights not present (CI); measured on the dev host only")
def test_paraformer_rollback_still_loads_offline(tmp_path, monkeypatch):
    """The 49.04-scoring r3 model is not the default, but it must remain a
    one-config-key rollback that loads from the baked files."""
    monkeypatch.delitem(sys.modules, "sherpa_onnx", raising=False)
    import sherpa_onnx  # real wheel required for this test
    assert hasattr(sherpa_onnx, "OfflineRecognizer")
    _link_weights(tmp_path)
    monkeypatch.setattr(asr, "MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    plugin = asr.ASRPlugin(
        {"asr_model": "paraformer-zh", "device": "cpu", "num_threads": 2,
         "warmup": False, "frontend": {"enabled": False}}, executor=None,
    )
    assert isinstance(plugin._adapter, asr.SherpaOnnxParaformerAdapter)
