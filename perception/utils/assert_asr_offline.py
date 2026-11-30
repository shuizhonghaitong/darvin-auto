#!/usr/bin/env python3
"""
utils/assert_asr_offline.py — build-time (and boot-time) offline ASR assertion.

Competition B-board hard lesson #3: assert, at image build time, that every
required ASR weight is *present* AND that sherpa-onnx can actually *load and run*
it on this JetPack line, and that the shipped config matches the measured R2
combination. Any defect fails the build (fail fast) rather than surfacing at
robot start as a silent empty transcript or an `exit 1`.

R2 default: Paraformer-zh int8 + Silero VAD. The DSP front-end is deliberately
off, because it measured worse on Paraformer, and SenseVoice-small int8 remains
baked as the rollback. This script therefore loads and runs Paraformer, not the
old default, and rejects a config that still enables the front-end.

Usage:  PERCEPTION_SRC=/work python3 assert_asr_offline.py
Reads PHANTHY_MODELS_DIR (default /models) for the baked weights.
"""
import os
import struct
import sys

sys.path.insert(0, os.environ.get("PERCEPTION_SRC", "/work"))

root = os.environ.get("PHANTHY_MODELS_DIR", "/models")
paraformer = os.path.join(root, "sherpa-onnx", "paraformer-zh")
sv = os.path.join(root, "sherpa-onnx", "sensevoice")
required = [
    os.path.join(paraformer, "model.int8.onnx"),
    os.path.join(paraformer, "tokens.txt"),
    os.path.join(root, "sherpa-onnx", "vad", "silero_vad.onnx"),
    os.path.join(root, "sherpa-onnx", "denoise", "gtcrn_simple.onnx"),
    os.path.join(sv, "model.int8.onnx"),
    os.path.join(sv, "tokens.txt"),
]
for path in required:
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        raise SystemExit(f"[assert] missing baked ASR weight: {path}")

import yaml  # noqa: E402  (already required by main.py/config loading)
from plugins import audio_frontend  # noqa: E402  (numpy-only; no ROS2 needed)

config_path = os.environ.get(
    "CONFIG_PATH", os.path.join(os.environ.get("PERCEPTION_SRC", "/work"), "config.yaml"))
with open(config_path, "r", encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file) or {}
asr_cfg = (cfg.get("plugins") or {}).get("asr") or {}
assert asr_cfg.get("asr_model") == "paraformer-zh", \
    f"shipped asr_model is {asr_cfg.get('asr_model')!r}, expected 'paraformer-zh'"
frontend = asr_cfg.get("frontend") or {}
assert frontend.get("enabled") is False, \
    "shipped front-end must stay disabled: R2 measured it worse on Paraformer"
assert float((asr_cfg.get("vad") or {}).get("threshold")) == 0.35, \
    "shipped VAD threshold must be the measured 0.35"

# The front-end must import on the numpy-only path and the shipped config must
# build a true no-op, so a disabled config cannot accidentally process audio.
fe = audio_frontend.build_from_config(asr_cfg)
assert fe.enabled is False, "front-end built enabled despite config.enabled=false"
probe = struct.pack("<128h", *([0] * 128))
assert fe.process(probe) is probe, "disabled front-end is not an identity transform"

import sherpa_onnx  # noqa: E402  (installed earlier in the Dockerfile)

recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
    paraformer=os.path.join(paraformer, "model.int8.onnx"),
    tokens=os.path.join(paraformer, "tokens.txt"),
    num_threads=2, sample_rate=16000, provider="cpu",
)
stream = recognizer.create_stream()
stream.accept_waveform(16000, [0.0] * 16000)  # one silent inference proves loadability
recognizer.decode_streams([stream])
assert stream.result is not None

print(f"[assert] Paraformer-zh + VAD 0.35, front-end off, SenseVoice rollback "
      f"present: loadable (sherpa-onnx {sherpa_onnx.__version__})")
