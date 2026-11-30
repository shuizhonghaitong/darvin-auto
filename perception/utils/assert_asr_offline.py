#!/usr/bin/env python3
"""
utils/assert_asr_offline.py — build-time (and boot-time) offline ASR assertion.

Competition B-board hard lesson #3: assert, at image build time, that every
required ASR weight is *present* AND that sherpa-onnx can actually *load and run*
it on this JetPack line, and that the numpy-only front-end imports cleanly. Any
defect fails the build (fail fast) rather than surfacing at robot start as a
silent empty transcript or an `exit 1`.

Usage:  PERCEPTION_SRC=/work python3 assert_asr_offline.py
Reads PHANTHY_MODELS_DIR (default /models) for the baked weights.
"""
import os
import sys

sys.path.insert(0, os.environ.get("PERCEPTION_SRC", "/work"))

root = os.environ.get("PHANTHY_MODELS_DIR", "/models")
sv = os.path.join(root, "sherpa-onnx", "sensevoice")
required = [
    os.path.join(sv, "model.int8.onnx"),
    os.path.join(sv, "tokens.txt"),
    os.path.join(root, "sherpa-onnx", "vad", "silero_vad.onnx"),
    os.path.join(root, "sherpa-onnx", "denoise", "gtcrn_simple.onnx"),
]
for path in required:
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        raise SystemExit(f"[assert] missing baked ASR weight: {path}")

import sherpa_onnx  # noqa: E402  (installed earlier in the Dockerfile)
from plugins import audio_frontend  # numpy-only; must import without ROS2

assert audio_frontend.AudioFrontend().enabled is True, "front-end disabled unexpectedly"

import numpy as np  # noqa: E402

recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=os.path.join(sv, "model.int8.onnx"),
    tokens=os.path.join(sv, "tokens.txt"),
    num_threads=2, provider="cpu", use_itn=True, language="auto",
)
stream = recognizer.create_stream()
stream.accept_waveform(16000, [0.0] * 16000)  # one silent inference proves loadability
recognizer.decode_streams([stream])

print(f"[assert] ASR offline assets present + loadable (sherpa-onnx {sherpa_onnx.__version__})")
