#!/usr/bin/env python3
"""Bake every ASR weight the dual route can need into the image.

This script is build-time only. It runs while the image still has network
access, verifies each file against the pins in utils.model_downloader, and
leaves the resulting tree under /models/sherpa-onnx. Runtime containers then
run with PHANTHY_OFFLINE=1 and only read/re-verify what is already on disk.

The selected route uses SenseVoice int8 for zh/en/ja/ko and the canonical
Whisper-base int8 bundle for de/es/fr/ru/th/unknown. Whisper-small int8 is also
baked so the pinned alternative remains available without a rebuild; it is not
loaded by the selected route.

Run from /work in the image:
    python3 tools/fetch_baked_asr_models.py --dest /models/sherpa-onnx
Use --verify-only to check an already-baked tree without network access.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import model_downloader as md  # noqa: E402


WHISPER_SMALL_SOURCES = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-small/resolve/main",
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-whisper-small/resolve/main",
)


def verify_only(root: Path) -> None:
    checks = {
        "sensevoice": (root / "sensevoice", md.SENSEVOICE_INT8_FILES, True),
        "whisper-base-8lang": (root / "whisper-base-8lang", None, True),
        "whisper-small": (root / "whisper-small", md.WHISPER_SMALL_INT8_FILES, True),
        "vad": (root / "vad", md.SILERO_VAD_FILES, True),
    }
    for label, (directory, files, _) in checks.items():
        if label == "whisper-base-8lang":
            ok = md._whisper_base_8lang_matches(str(directory))
        else:
            ok = md._bundle_matches(str(directory), files)
        if not ok:
            raise SystemExit(f"baked model set incomplete or corrupt: {directory}")
        print(f"[bake] verified {label}: {directory}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="/models/sherpa-onnx")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.dest)

    if args.verify_only:
        verify_only(root)
        return 0
    if md.offline_mode():
        raise SystemExit("this build-time fetcher requires network access")

    root.mkdir(parents=True, exist_ok=True)
    print("[bake] SenseVoice-small int8 ...", flush=True)
    md.ensure_sensevoice_int8(str(root / "sensevoice"))
    print("[bake] canonical Whisper-base 8-language int8 ...", flush=True)
    md.ensure_whisper_base_8lang(str(root / "whisper-base-8lang"))
    print("[bake] Whisper-small int8 (pinned alternative) ...", flush=True)
    md.ensure_verified_bundle(
        "asr_whisper_small_int8", str(root / "whisper-small"),
        WHISPER_SMALL_SOURCES, md.WHISPER_SMALL_INT8_FILES)
    print("[bake] Silero VAD ...", flush=True)
    md.ensure_verified_bundle(
        "silero_vad", str(root / "vad"), md.COS_BASE, md.SILERO_VAD_FILES)

    verify_only(root)
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    print(f"[bake] all ASR weights verified, {total / 1024 / 1024:.1f} MiB",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
