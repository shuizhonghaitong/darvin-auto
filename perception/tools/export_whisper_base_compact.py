#!/usr/bin/env python3
"""Build a compact int8 ONNX bundle of whisper-base (multilingual) for sherpa-onnx.

Why: the canonical csukuangfj/sherpa-onnx-whisper-base int8 export quantizes only
MatMul nodes (see sherpa-onnx/scripts/whisper/export-onnx.py), so the decoder's
final projection (a Gemm node, ~25.6M params) stays fp32: base-decoder.int8.onnx
is 130 MB. This script re-runs the identical official export (same trace, same
opset, same token file) and then quantizes with op_types_to_quantize=["MatMul","Gemm"],
producing bit-compatible graph I/O with a ~60 MB total footprint.

Provenance of the source weights: openai/whisper "base" (MIT license), as pulled
by `openai-whisper`'s load_model into ~/.cache/whisper.
"""
import importlib.util
import sys
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

EXPORT_SCRIPT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/tmp/sherpa-onnx/scripts/whisper/export-onnx.py")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/workspace/models/export-out")
MODEL_NAME = "base"

OUT_DIR.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("sherpa_export_onnx", EXPORT_SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.argv = ["export-onnx.py", "--model", MODEL_NAME]
spec.loader.exec_module(mod)
mod.main()

encoder_fp32 = OUT_DIR / f"{MODEL_NAME}-encoder.onnx"
decoder_fp32 = OUT_DIR / f"{MODEL_NAME}-decoder.onnx"
tokens = OUT_DIR / f"{MODEL_NAME}-tokens.txt"
for f in (encoder_fp32, decoder_fp32, tokens):
    assert f.exists(), f"missing export artifact: {f}"

for src in (encoder_fp32, decoder_fp32):
    dst = OUT_DIR / f"{src.stem}.int8.onnx"
    print(f"quantizing {src.name} -> {dst.name} (MatMul+Gemm, QInt8)")
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    print(f"  {dst.name}: {dst.stat().st_size/1024/1024:.1f} MB")

print("tokens file:", tokens, tokens.stat().st_size, "bytes")
