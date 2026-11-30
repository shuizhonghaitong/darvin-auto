#!/usr/bin/env python3
"""
utils/bake_asr_models.py — build-time bake of the offline ASR weights.

Competition (robot ASR, subnet 244) B-board hard lesson #1: **no runtime
download of any ASR/VAD/denoise weight.** On the Orin the start-time fetch from
the build machine's link times out and the container exits 1. So every weight
the ASR card needs is downloaded here, at `docker build` time, into a fixed
image-internal directory, and the runtime only ever loads from disk.

The artefacts and URLs are *exactly* the ones `utils/model_downloader.py` fetches
at runtime, so what is baked is byte-for-byte what the card would otherwise
download:

    sherpa-onnx/sensevoice/{model.int8.onnx,tokens.txt[,model.onnx]}
    sherpa-onnx/vad/silero_vad.onnx
    sherpa-onnx/denoise/gtcrn_simple.onnx   (optional GT-CRN, default-off)

Usage:  python3 bake_asr_models.py <cos_base_url> <models_root>
"""
import os
import sys
import urllib.request
import zipfile


def _get(url: str, dst: str) -> None:
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=300) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    print(f"[bake] fetched {dst} ({os.path.getsize(dst)} bytes)")


def main() -> None:
    cos_base, root = sys.argv[1], sys.argv[2]
    sv_dir = os.path.join(root, "sherpa-onnx", "sensevoice")
    vad_dir = os.path.join(root, "sherpa-onnx", "vad")
    dn_dir = os.path.join(root, "sherpa-onnx", "denoise")
    for d in (sv_dir, vad_dir, dn_dir):
        os.makedirs(d, exist_ok=True)

    # SenseVoice-small int8 bundle (the asr_model=sensevoice-small cpu entry).
    archive = os.path.join(root, "_sensevoice.zip")
    _get(cos_base + "/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.zip", archive)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if "__MACOSX" in name or name.endswith("/"):
                continue
            base = os.path.basename(name)
            if base in ("model.int8.onnx", "tokens.txt", "model.onnx"):
                with zf.open(name) as src, open(os.path.join(sv_dir, base), "wb") as out:
                    out.write(src.read())
                print(f"[bake] extracted {base}")
    os.remove(archive)  # keep the ~1 GB staging zip out of the image layer

    _get(cos_base + "/silero_vad.onnx", os.path.join(vad_dir, "silero_vad.onnx"))
    _get(cos_base + "/gtcrn_simple.onnx", os.path.join(dn_dir, "gtcrn_simple.onnx"))
    print(f"[bake] ASR offline assets baked into {root}")


if __name__ == "__main__":
    main()
