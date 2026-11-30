"""Build-time ASR bake: mainland mirrors, retries and resumable transfers.

The Orin build host cannot reach github.com, so the Paraformer weights must be
direct files from domestic mirrors. These tests pin the source order and the
retry/resume contract without touching the network.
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
