#!/usr/bin/env python3
"""
utils/assert_asr_offline.py — build-time (and boot-time) offline ASR assertion.

Competition B-board hard lesson #3: assert, at image build time, that every
required ASR weight is *present* AND that sherpa-onnx can actually *load and run*
it on this JetPack line, and that the shipped config matches the measured R4
combination. Any defect fails the build (fail fast) rather than surfacing at
robot start as a silent empty transcript or an `exit 1`.

R4 default: FireRedASR2 AED int8 + HPF100 + Silero VAD. Paraformer-zh and
SenseVoice-small int8 remain baked as measured rollback paths. This script loads
and runs FireRedASR2 through the deployed wheel's `from_fire_red_asr`, because a
*present* weight the runtime cannot load is the same robot failure as a missing
one.

Usage:  PERCEPTION_SRC=/work python3 assert_asr_offline.py
Reads PHANTHY_MODELS_DIR (default /models) for the baked weights.
"""
import os
import struct
import sys

sys.path.insert(0, os.environ.get("PERCEPTION_SRC", "/work"))

root = os.environ.get("PHANTHY_MODELS_DIR", "/models")
firered = os.path.join(root, "sherpa-onnx", "firered-asr2-zh-en-int8")
paraformer = os.path.join(root, "sherpa-onnx", "paraformer-zh")
sv = os.path.join(root, "sherpa-onnx", "sensevoice")
required = [
    os.path.join(firered, "encoder.int8.onnx"),
    os.path.join(firered, "decoder.int8.onnx"),
    os.path.join(firered, "tokens.txt"),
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
assert asr_cfg.get("asr_model") == "firered-asr2-zh-en", \
    f"shipped asr_model is {asr_cfg.get('asr_model')!r}, expected 'firered-asr2-zh-en'"
frontend = asr_cfg.get("frontend") or {}
assert frontend.get("enabled") is True, \
    "shipped front-end must stay enabled: R4 measured HPF100 best on FireRedASR2"
assert float(frontend.get("hpf_cutoff")) == 100.0, \
    "shipped front-end must use the measured 100 Hz high-pass cutoff"
assert float((asr_cfg.get("vad") or {}).get("threshold")) == 0.35, \
    "shipped VAD threshold must be the measured 0.35"

# The front-end must import on the numpy-only path and the shipped config must
# build the measured HPF, not a silently disabled no-op.
fe = audio_frontend.build_from_config(asr_cfg)
assert fe.enabled is True, "front-end built disabled despite config.enabled=true"
probe = struct.pack("<128h", *([0] * 128))
assert len(fe.process(probe)) == len(probe), "enabled front-end changed the PCM length"

import sherpa_onnx  # noqa: E402  (installed earlier in the Dockerfile)

recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
    encoder=os.path.join(firered, "encoder.int8.onnx"),
    decoder=os.path.join(firered, "decoder.int8.onnx"),
    tokens=os.path.join(firered, "tokens.txt"),
    num_threads=2, provider="cpu",
)
stream = recognizer.create_stream()
stream.accept_waveform(16000, [0.0] * 16000)  # one silent inference proves loadability
recognizer.decode_streams([stream])
assert stream.result is not None

print(f"[assert] FireRedASR2 AED + HPF100 + VAD 0.35; Paraformer and SenseVoice "
      f"rollbacks present: loadable (sherpa-onnx {sherpa_onnx.__version__})")
