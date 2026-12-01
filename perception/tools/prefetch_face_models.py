#!/usr/bin/env python3
"""
tools/prefetch_face_models.py — bake the shipped face pair into the image.

Run at **image build time**, not on a robot:

    cd /work && python3 tools/prefetch_face_models.py

The B-255 face deployment ships SCRFD-2.5G-BNKPS for every frame, a
conditionally-invoked SCRFD-10G recall detector (`det_10g.onnx`) for frames
where the primary detects nothing, and InsightFace's ArcFace-R50
(`w600k_r50.onnx`, from buffalo_l) for recognition with horizontal-flip TTA.
The 10G and R50 weights are fetched from domestic mirrors (hf-mirror.com first,
then modelscope.cn), not from the upstream release ZIP. This is deliberate:
Orin machine 6 cannot reach the upstream Git host, and the build must not fail there.
Every mirror is checked against the same pinned size and SHA256 before its
bytes are installed.

Everything is pinned in `utils/model_downloader.py`; this script is deliberately
just the orchestration plus a final independent verification and cleanup. The
runtime then starts with `PHANTHY_OFFLINE=1` and never opens a socket for weights.
The destination is outside `/models`: deploy/service.yml bind-mounts that path,
which would otherwise mask the baked weights.
(`ensure_face_model` raises before `makedirs`/locking/probing when a pinned file
is absent or corrupt).

The lock file and any staging directory are removed here: they are build
artefacts, and locking is only needed while two processes race for one download.
Docker layers are immutable after the build, so leaving a stale lock would only
make the image look like a runtime download was interrupted.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path

# The script lives at /work/tools/prefetch_face_models.py in the image and at
# perception/tools/... in the repo; both have the package root one level up.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.model_downloader import (  # noqa: E402
    FACE_BAKED_MODELS_ROOT,
    FACE_SCRFD25G_W600K_R50_FILES,
    ensure_face_model,
)

BUNDLE = "scrfd25g_w600k_r50"
DEST = os.path.join(FACE_BAKED_MODELS_ROOT, BUNDLE)


def _verify(path: str, metadata: dict) -> None:
    size = os.path.getsize(path)
    if size != metadata["size"]:
        raise SystemExit(
            f"[prefetch-face] {path}: size mismatch: expected "
            f"{metadata['size']}, got {size}"
        )
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != metadata["sha256"]:
        raise SystemExit(
            f"[prefetch-face] {path}: SHA256 mismatch: expected "
            f"{metadata['sha256']}, got {actual}"
        )
    print(f"[prefetch-face] verified {path} ({size} bytes)")


def _cleanup() -> None:
    """Remove locks and staging leftovers; they have no runtime purpose."""
    if not os.path.isdir(DEST):
        return
    lock = os.path.join(DEST, f".{BUNDLE}.lock")
    try:
        os.unlink(lock)
    except FileNotFoundError:
        pass
    for name in os.listdir(DEST):
        path = os.path.join(DEST, name)
        if name.startswith(f".{BUNDLE}-") and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif name == "buffalo_l.zip" or name.endswith(".zip.part"):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


def main() -> int:
    if os.environ.get("PHANTHY_OFFLINE", "").strip().lower() in {
        "1", "true", "yes", "on",
    }:
        # The build step is the one place a fetch is allowed. Say so explicitly
        # rather than letting ensure_face_model fail with a runtime-shaped error
        # that hides the actual misconfiguration (an inherited env var).
        raise SystemExit(
            "[prefetch-face] PHANTHY_OFFLINE is set in the build environment; "
            "unset it for the build-time prefetch step. The image sets it only "
            "after this layer completes."
        )

    print(f"[prefetch-face] installing {BUNDLE} into {DEST}")
    ensure_face_model(DEST, bundle=BUNDLE)

    for filename, metadata in FACE_SCRFD25G_W600K_R50_FILES.items():
        path = os.path.join(DEST, filename)
        if not os.path.isfile(path):
            raise SystemExit(f"[prefetch-face] missing expected file: {path}")
        _verify(path, metadata)

    _cleanup()
    print(f"[prefetch-face] ready: {sorted(FACE_SCRFD25G_W600K_R50_FILES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
