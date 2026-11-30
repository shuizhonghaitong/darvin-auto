#!/usr/bin/env python3
"""
utils/bake_asr_models.py — build-time bake of the offline ASR weights.

Competition (robot ASR, subnet 244) B-board hard lesson #1: **no runtime
download of any ASR/VAD/denoise weight.** On the Orin the start-time fetch from
the build machine's link times out and the container exits 1. So every weight
the ASR card needs is downloaded here, at `docker build` time, into a fixed
image-internal directory, and the runtime only ever loads from disk.

The artefacts are byte-for-byte the weights `utils/model_downloader.py` names at
runtime; only the transport URLs differ (mainland mirrors here). R4 ships
FireRedASR2 AED int8 as the default; Paraformer-zh int8 and SenseVoice-small
int8 are kept baked as measured rollback paths:

    sherpa-onnx/firered-asr2-zh-en-int8/{encoder.int8.onnx,decoder.int8.onnx,tokens.txt}

    sherpa-onnx/paraformer-zh/{model.int8.onnx,tokens.txt}
    sherpa-onnx/sensevoice/{model.int8.onnx,tokens.txt}
    sherpa-onnx/vad/silero_vad.onnx
    sherpa-onnx/denoise/gtcrn_simple.onnx   (optional GT-CRN, default-off)

Every download and every extracted weight is pinned by byte size and SHA256. A
truncated transfer, a CDN substitution or an upstream re-release fails the
image build here instead of surfacing as an empty transcript on a robot.

The FireRedASR2 and Paraformer files use mainland-reachable mirrors, never a
GitHub release URL. Each mirror gets three attempts with exponential backoff;
an interrupted transfer resumes from its `.part` file with an HTTP Range
request.

Usage:  python3 bake_asr_models.py <cos_base_url> <models_root>
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

PARAFORMER_MIRRORS = (
    (
        "hf-mirror",
        "https://hf-mirror.com/csukuangfj/"
        "sherpa-onnx-paraformer-zh-int8-2025-10-07/resolve/main",
    ),
    (
        "modelscope",
        "https://www.modelscope.cn/models/liaowenbin/"
        "sherpa-onnx-paraformer-zh-int8/resolve/master",
    ),
    (
        "modelscope-pinned",
        "https://www.modelscope.cn/models/liaowenbin/"
        "sherpa-onnx-paraformer-zh-int8/resolve/"
        "1dabb20ce31ab545214e60a7fb9d6f1db1b726d2",
    ),
)
PARAFORMER_RETRIES = 3
PARAFORMER_RETRY_DELAY = 2.0
USER_AGENT = "phanthy-bake-asr/1.0"
DOWNLOAD_WORKERS = int(os.environ.get("BAKE_ASR_DOWNLOAD_WORKERS", "8"))
PARALLEL_THRESHOLD_BYTES = 32 << 20
PARALLEL_MIN_CHUNK_BYTES = 8 << 20
PARAFORMER_MODEL_BYTES = 238429929
PARAFORMER_MODEL_SHA256 = "53813ee1d41722cc6370a571c887e6d0b391d25b8312cf714a31af85ea603812"
PARAFORMER_TOKENS_BYTES = 75756
PARAFORMER_TOKENS_SHA256 = "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6"

FIRERED_ASR_MODEL_NAME = "sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26"
FIRERED_MIRRORS = (
    (
        "hf-mirror",
        "https://hf-mirror.com/csukuangfj2/"
        f"{FIRERED_ASR_MODEL_NAME}/resolve/main",
    ),
    (
        "hf-mirror-alt",
        "https://hf-mirror.com/ifreeking/"
        f"{FIRERED_ASR_MODEL_NAME}/resolve/main/{FIRERED_ASR_MODEL_NAME}",
    ),
)
FIRERED_ENCODER_BYTES = 817286833
FIRERED_ENCODER_SHA256 = "54048d66b6e8f3c80ea7ce95efe794587b0fd81d7271651d0decd3803852ae82"
FIRERED_DECODER_BYTES = 417291928
FIRERED_DECODER_SHA256 = "b840ce7196ae4a14d05ae84bbf56082b6b61ccec5610fda907dddbcea37354ff"
FIRERED_TOKENS_BYTES = 79172
FIRERED_TOKENS_SHA256 = "1bc613de2112d257e61a349c3e72d1b1a9cf19c33d3ca954197ad2171e5ea07b"

SENSEVOICE_ARCHIVE_BYTES = 160306218
SENSEVOICE_ARCHIVE_SHA256 = "0d3086c4fbd1dde596f874900bc3084791e24a288639670024b9d67e10867078"
SENSEVOICE_MODEL_BYTES = 239233841
SENSEVOICE_MODEL_SHA256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"
SENSEVOICE_TOKENS_BYTES = 315894
SENSEVOICE_TOKENS_SHA256 = "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"

VAD_BYTES = 643854
VAD_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"
GTCRN_BYTES = 535638
GTCRN_SHA256 = "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: str, size: int, sha256: str, label: str) -> None:
    actual_size = os.path.getsize(path)
    if actual_size != size:
        raise RuntimeError(
            f"[bake] {label}: size mismatch: expected {size}, got {actual_size}")
    actual_sha = _sha256(path)
    if actual_sha != sha256:
        raise RuntimeError(
            f"[bake] {label}: sha256 mismatch: expected {sha256}, got {actual_sha}")


def _paraformer_urls(filename: str) -> tuple[str, ...]:
    return tuple(f"{base}/{filename}" for _, base in PARAFORMER_MIRRORS)


def _firered_urls(filename: str, cos_base: str | None = None) -> tuple[str, ...]:
    urls = [f"{base}/{filename}" for _, base in FIRERED_MIRRORS]
    if cos_base:
        urls.append(f"{cos_base}/sherpa-onnx/firered-asr2-zh-en-int8/{filename}")
    return tuple(urls)


def _request(url: str, offset: int = 0, end: int | None = None):
    headers = {"User-Agent": USER_AGENT}
    if offset or end is not None:
        last = "" if end is None else str(end)
        headers["Range"] = f"bytes={offset}-{last}"
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=600)


def _append_response(resp, out, expected: int | None = None) -> None:
    written = 0
    while True:
        chunk = resp.read(1 << 20)
        if not chunk:
            break
        written += len(chunk)
        if expected is not None and written > expected:
            raise RuntimeError(
                f"range response exceeded the requested {expected} bytes")
        out.write(chunk)


def _split_ranges(offset: int, size: int) -> list[tuple[int, int]]:
    """Split [offset, size) into deterministic contiguous byte ranges."""
    remaining = size - offset
    if remaining <= 0:
        return []
    workers = max(1, DOWNLOAD_WORKERS)
    if remaining < PARALLEL_THRESHOLD_BYTES or workers == 1:
        return [(offset, size - 1)]
    chunks = min(workers, max(1, math.ceil(remaining / PARALLEL_MIN_CHUNK_BYTES)))
    chunk_size = math.ceil(remaining / chunks)
    ranges = []
    start = offset
    while start < size:
        end = min(size, start + chunk_size) - 1
        ranges.append((start, end))
        start = end + 1
    return ranges


def _range_part(tmp: str, start: int, end: int) -> str:
    return f"{tmp}.range.{start}-{end}"


def _fetch_range(url: str, start: int, end: int, path: str) -> None:
    """Fetch one closed byte range, resuming its own chunk file."""
    expected = end - start + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have > expected:
        os.unlink(path)
        have = 0
    if have == expected:
        return
    with _request(url, start + have, end) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if status != 206:
            raise RuntimeError(
                f"server ignored Range for {start + have}-{end} (status {status})")
        with open(path, "ab" if have else "wb") as out:
            _append_response(resp, out, expected - have)
    actual = os.path.getsize(path)
    if actual != expected:
        raise RuntimeError(
            f"range {start}-{end}: expected {expected} bytes, got {actual}")


def _cleanup_range_parts(tmp: str, keep: set[str] | None = None) -> None:
    keep = keep or set()
    directory = os.path.dirname(tmp) or "."
    prefix = os.path.basename(tmp) + ".range."
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if name.startswith(prefix) and path not in keep:
            os.unlink(path)


def _download_parallel(url: str, tmp: str, offset: int, size: int) -> None:
    """Fetch the missing tail with parallel HTTP Range requests.

    Each chunk is a sibling of the contiguous `.part` prefix. Completed chunks
    survive a failed attempt, so the next retry resumes whichever ranges did not
    finish. Only after every range is complete do we append them to `.part`, so
    the prefix never contains a hole and remains safe to resume sequentially.
    """
    ranges = _split_ranges(offset, size)
    expected_paths = {_range_part(tmp, start, end) for start, end in ranges}
    _cleanup_range_parts(tmp, keep=expected_paths)
    errors = []
    with ThreadPoolExecutor(max_workers=min(DOWNLOAD_WORKERS, len(ranges))) as pool:
        futures = {
            pool.submit(_fetch_range, url, start, end,
                        _range_part(tmp, start, end)): (start, end)
            for start, end in ranges
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:  # noqa: BLE001 - re-raised below
                errors.append((futures[future], error))
    if errors:
        (start, end), error = errors[0]
        raise RuntimeError(
            f"range {start}-{end} failed with {len(errors)} unfinished "
            f"range(s): {error}") from error

    assembled = tmp + ".assembled"
    try:
        with open(assembled, "wb") as out:
            if offset:
                with open(tmp, "rb") as prefix:
                    shutil.copyfileobj(prefix, out, 1 << 20)
            for start, end in ranges:
                with open(_range_part(tmp, start, end), "rb") as chunk:
                    shutil.copyfileobj(chunk, out, 1 << 20)
        actual = os.path.getsize(assembled)
        if actual != size:
            raise RuntimeError(f"assembled {actual} bytes, expected {size}")
        os.replace(assembled, tmp)
    finally:
        if os.path.exists(assembled):
            os.unlink(assembled)
    _cleanup_range_parts(tmp)


def _download_file(url: str, tmp: str, size: int) -> None:
    offset = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if offset > size:
        os.unlink(tmp)
        offset = 0
    if offset == size:
        return

    if size - offset >= PARALLEL_THRESHOLD_BYTES and DOWNLOAD_WORKERS > 1:
        _download_parallel(url, tmp, offset, size)
        return

    with _request(url, offset) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        append = bool(offset and status == 206)
        with open(tmp, "ab" if append else "wb") as out:
            _append_response(resp, out)


def _get(urls, dst: str, size: int, sha256: str, label: str) -> None:
    if isinstance(urls, str):
        urls = (urls,)
    urls = tuple(urls)
    tmp = dst + ".part"
    last_error = None
    for url in urls:
        # Keep partial progress across mirrors: every source is pinned to the
        # same bytes, and a bad prefix still fails the final size/SHA256 check.
        for attempt in range(1, PARAFORMER_RETRIES + 1):
            try:
                _download_file(url, tmp, size)
                _verify(tmp, size, sha256, label)
                os.replace(tmp, dst)
                print(f"[bake] fetched {label} -> {dst} ({os.path.getsize(dst)} bytes)")
                return
            except Exception as error:
                last_error = error
                if os.path.exists(tmp) and os.path.getsize(tmp) >= size:
                    os.unlink(tmp)
                    _cleanup_range_parts(tmp)
                print(
                    f"[bake] {label}: {url} attempt {attempt}/"
                    f"{PARAFORMER_RETRIES} failed: {error}", flush=True)
                if attempt < PARAFORMER_RETRIES:
                    delay = PARAFORMER_RETRY_DELAY * (2 ** (attempt - 1))
                    print(f"[bake] retrying {label} in {delay:.0f}s", flush=True)
                    time.sleep(delay)
    if os.path.exists(tmp):
        os.unlink(tmp)
    _cleanup_range_parts(tmp)
    raise RuntimeError(
        f"[bake] {label}: all mirrors failed: {urls}; last error: {last_error}"
    ) from last_error


def _extract_sensevoice(archive: str, sv_dir: str) -> None:
    wanted = {
        "model.int8.onnx": (SENSEVOICE_MODEL_BYTES, SENSEVOICE_MODEL_SHA256),
        "tokens.txt": (SENSEVOICE_TOKENS_BYTES, SENSEVOICE_TOKENS_SHA256),
    }
    found = set()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if "__MACOSX" in name or name.endswith("/"):
                continue
            base = os.path.basename(name)
            if base not in wanted:
                continue
            if base in found:
                raise RuntimeError(f"[bake] SenseVoice archive has duplicate {base}")
            size, sha = wanted[base]
            dst = os.path.join(sv_dir, base)
            with zf.open(name) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            _verify(dst, size, sha, f"SenseVoice {base}")
            found.add(base)
            print(f"[bake] extracted + verified SenseVoice {base}")
    missing = set(wanted) - found
    if missing:
        raise RuntimeError(
            f"[bake] SenseVoice archive missing {sorted(missing)}")


def main() -> None:
    cos_base, root = sys.argv[1], sys.argv[2]
    firered_dir = os.path.join(root, "sherpa-onnx", "firered-asr2-zh-en-int8")
    paraformer_dir = os.path.join(root, "sherpa-onnx", "paraformer-zh")
    sv_dir = os.path.join(root, "sherpa-onnx", "sensevoice")
    vad_dir = os.path.join(root, "sherpa-onnx", "vad")
    dn_dir = os.path.join(root, "sherpa-onnx", "denoise")
    for d in (firered_dir, paraformer_dir, sv_dir, vad_dir, dn_dir):
        os.makedirs(d, exist_ok=True)

    # R4 default: FireRedASR2 AED int8, the low-SNR / far-field / mixed zh-en
    # winner on the measured panel.
    _get(
        _firered_urls("encoder.int8.onnx", cos_base),
        os.path.join(firered_dir, "encoder.int8.onnx"),
        FIRERED_ENCODER_BYTES, FIRERED_ENCODER_SHA256, "FireRedASR2 encoder.int8.onnx")
    _get(
        _firered_urls("decoder.int8.onnx", cos_base),
        os.path.join(firered_dir, "decoder.int8.onnx"),
        FIRERED_DECODER_BYTES, FIRERED_DECODER_SHA256, "FireRedASR2 decoder.int8.onnx")
    _get(
        _firered_urls("tokens.txt", cos_base),
        os.path.join(firered_dir, "tokens.txt"),
        FIRERED_TOKENS_BYTES, FIRERED_TOKENS_SHA256, "FireRedASR2 tokens.txt")

    # Rollback: Mandarin Paraformer-zh int8 (sherpa-onnx official export).
    _get(
        _paraformer_urls("model.int8.onnx"),
        os.path.join(paraformer_dir, "model.int8.onnx"),
        PARAFORMER_MODEL_BYTES, PARAFORMER_MODEL_SHA256, "Paraformer model.int8.onnx")
    _get(
        _paraformer_urls("tokens.txt"),
        os.path.join(paraformer_dir, "tokens.txt"),
        PARAFORMER_TOKENS_BYTES, PARAFORMER_TOKENS_SHA256, "Paraformer tokens.txt")

    # Rollback: SenseVoice-small int8, still baked so a card can switch back
    # without a rebuild and without any runtime fetch.
    sensevoice_archive = os.path.join(root, "_sensevoice.zip")
    _get(
        cos_base + "/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.zip",
        sensevoice_archive, SENSEVOICE_ARCHIVE_BYTES,
        SENSEVOICE_ARCHIVE_SHA256, "SenseVoice-small int8 archive")
    _extract_sensevoice(sensevoice_archive, sv_dir)
    os.unlink(sensevoice_archive)

    _get(cos_base + "/silero_vad.onnx", os.path.join(vad_dir, "silero_vad.onnx"),
         VAD_BYTES, VAD_SHA256, "Silero VAD")
    _get(cos_base + "/gtcrn_simple.onnx", os.path.join(dn_dir, "gtcrn_simple.onnx"),
         GTCRN_BYTES, GTCRN_SHA256, "GT-CRN denoiser")
    print(f"[bake] ASR offline assets baked + hashed into {root}")


if __name__ == "__main__":
    main()
