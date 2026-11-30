"""Build-time ASR bake: mainland mirrors, retries and resumable transfers.

The Orin build host cannot reach github.com, so every weight must be a direct
file from domestic mirrors. These tests pin the source order, the size/SHA256
pins and the retry/resume contract without touching the network.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import bake_asr_models as bake  # noqa: E402


def test_paraformer_mirrors_are_domestic_with_hf_mirror_first():
    hosts = [base.split("/")[2] for _, base in bake.PARAFORMER_MIRRORS]

    assert hosts[:2] == ["hf-mirror.com", "www.modelscope.cn"]
    assert all("github.com" not in url for url in bake._paraformer_urls("tokens.txt"))
    assert all("github.com" not in url
               for url in bake._paraformer_urls("model.int8.onnx"))


def test_firered_mirrors_are_hf_mirror_only_and_never_github():
    hosts = [base.split("/")[2] for _, base in bake.FIRERED_MIRRORS]

    assert hosts == ["hf-mirror.com", "hf-mirror.com"]
    for filename in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"):
        urls = bake._firered_urls(filename)
        assert len(urls) == 2
        assert all("github.com" not in url for url in urls)
        assert all(url.startswith("https://hf-mirror.com/") for url in urls)


def test_firered_cos_fallback_is_appended_not_replacing_hf_mirrors():
    cos = "https://agi-phanthy-dev-1252788780.cos.ap-beijing.myqcloud.com/public"
    urls = bake._firered_urls("tokens.txt", cos)

    assert urls[:2] == bake._firered_urls("tokens.txt")
    assert urls[-1] == f"{cos}/sherpa-onnx/firered-asr2-zh-en-int8/tokens.txt"


def test_firered_pins_cover_all_three_files_with_sizes_and_sha256():
    pins = {
        "encoder.int8.onnx": (bake.FIRERED_ENCODER_BYTES, bake.FIRERED_ENCODER_SHA256),
        "decoder.int8.onnx": (bake.FIRERED_DECODER_BYTES, bake.FIRERED_DECODER_SHA256),
        "tokens.txt": (bake.FIRERED_TOKENS_BYTES, bake.FIRERED_TOKENS_SHA256),
    }
    assert set(pins) == {"encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"}
    for filename, (size, digest) in pins.items():
        assert size > 0, filename
        assert len(digest) == 64 and int(digest, 16) >= 0, filename


def test_get_retries_each_mirror_then_falls_back(tmp_path, monkeypatch):
    calls = []
    sleeps = []

    def _download(url, tmp, size):
        calls.append(url)
        if "hf-mirror.com" in url:
            pathlib.Path(tmp).write_bytes(b"partial")
            raise ConnectionResetError("RemoteDisconnected")
        pathlib.Path(tmp).write_bytes(b"weights")

    monkeypatch.setattr(bake, "_download_file", _download)
    monkeypatch.setattr(bake.time, "sleep", sleeps.append)
    destination = tmp_path / "model.int8.onnx"

    bake._get(
        ("https://hf-mirror.com/a", "https://www.modelscope.cn/b"),
        str(destination), len(b"weights"),
        hashlib.sha256(b"weights").hexdigest(), "test weights")

    assert [url.split("/")[2] for url in calls] == [
        "hf-mirror.com", "hf-mirror.com", "hf-mirror.com", "www.modelscope.cn"]
    assert sleeps == [2.0, 4.0]
    assert destination.read_bytes() == b"weights"
    assert not (tmp_path / "model.int8.onnx.part").exists()


def test_interrupted_download_resumes_with_range(tmp_path, monkeypatch):
    captured = {}

    class _Response:
        status = 206

        def __init__(self, payload):
            self.payload = payload

        def read(self, _size):
            payload, self.payload = self.payload, b""
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def _urlopen(request, timeout):
        captured["range"] = request.get_header("Range")
        return _Response(b"def")

    monkeypatch.setattr(bake.urllib.request, "urlopen", _urlopen)
    partial = tmp_path / "tokens.txt.part"
    partial.write_bytes(b"abc")

    bake._download_file("https://hf-mirror.com/tokens.txt", str(partial), 6)

    assert captured["range"] == "bytes=3-"
    assert partial.read_bytes() == b"abcdef"


def test_parallel_ranges_resume_chunks_and_assemble_contiguous_file(
        tmp_path, monkeypatch):
    payload = b"abcdefghijklmnopqrstuvwxyz"
    calls = []

    class _Response:
        status = 206

        def __init__(self, body):
            self.body = body

        def read(self, _size):
            body, self.body = self.body, b""
            return body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def _urlopen(request, timeout):
        value = request.get_header("Range")
        calls.append(value)
        start, end = (int(part) for part in value[len("bytes="):].split("-"))
        return _Response(payload[start:end + 1])

    monkeypatch.setattr(bake, "DOWNLOAD_WORKERS", 4)
    monkeypatch.setattr(bake, "PARALLEL_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(bake, "PARALLEL_MIN_CHUNK_BYTES", 4)
    monkeypatch.setattr(bake.urllib.request, "urlopen", _urlopen)
    partial = tmp_path / "weights.onnx.part"
    partial.write_bytes(payload[:6])
    # Pretend a prior attempt stalled two bytes into the second range. The
    # retry must resume that range instead of restarting it.
    stale = tmp_path / "weights.onnx.part.range.11-15"
    stale.write_bytes(payload[11:13])

    bake._download_file("https://hf-mirror.com/weights.onnx", str(partial),
                        len(payload))

    assert partial.read_bytes() == payload
    assert "bytes=6-10" in calls
    assert "bytes=13-15" in calls
    assert "bytes=16-20" in calls
    assert "bytes=21-25" in calls
    assert not list(tmp_path.glob("*.range.*"))
