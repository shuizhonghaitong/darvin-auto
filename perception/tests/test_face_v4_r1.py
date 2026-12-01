"""Regression coverage for the B-255 r1 face upgrade.

The selected pair is SCRFD-2.5G + ArcFace-R50 with flip TTA. These tests pin the
pieces that a model swap can silently break: the second, mirrored recogniser
pass, build-time ZIP extraction and offline verification, environment-first
ports, and the face-only plugin filter used on Orin.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (installs stubs, sys.path)

import main  # noqa: E402
import plugins.face_runtime as face_runtime  # noqa: E402
from plugins.face_runtime import FaceAnalyzer  # noqa: E402
from utils import model_downloader as md  # noqa: E402


# ── flip TTA ─────────────────────────────────────────────────────────────────

class _RecordingRecogniser:
    """Return a vector made from the input corners, so TTA is observable."""

    def __init__(self):
        self.blobs = []

    def run(self, _outputs, feed):
        blob = next(iter(feed.values()))
        self.blobs.append(blob.copy())
        vector = np.array(
            [blob[0, 0, 0, 0], blob[0, 1, 0, 0], blob[0, 2, 0, 0]],
            dtype=np.float32,
        )
        return [vector.reshape(1, -1)]


def _analyzer_with_recorder(*, flip_tta: bool):
    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    analyzer._rec = _RecordingRecogniser()
    analyzer._rec_input = "input"
    analyzer._flip_tta = flip_tta
    return analyzer


def _cornered_crop() -> np.ndarray:
    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[0, 0] = (10, 20, 30)       # BGR; RGB (30, 20, 10)
    crop[0, -1] = (40, 50, 60)      # BGR; RGB (60, 50, 40)
    return crop


def test_flip_tta_runs_the_mirrored_pass_and_sums_the_embeddings():
    analyzer = _analyzer_with_recorder(flip_tta=True)

    embedding = analyzer.embed(_cornered_crop())

    blobs = analyzer._rec.blobs
    assert len(blobs) == 2
    # recogniser input is RGB, scaled to [-1, 1]
    assert blobs[0][0, :, 0, 0].tolist() == pytest.approx(
        [(30 - 127.5) / 127.5, (20 - 127.5) / 127.5, (10 - 127.5) / 127.5]
    )
    assert blobs[1][0, :, 0, 0].tolist() == pytest.approx(
        [(60 - 127.5) / 127.5, (50 - 127.5) / 127.5, (40 - 127.5) / 127.5]
    )
    # Both passes use (x - 127.5) / 127.5, so add the two scaled corners
    # directly and then L2-normalise the TTA sum.
    expected = np.array(
        [30 + 60 - 255, 20 + 50 - 255, 10 + 40 - 255], dtype=np.float32
    )
    expected /= np.linalg.norm(expected)
    assert embedding.tolist() == pytest.approx(expected.tolist())
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-6)


def test_plain_mode_runs_one_pass_and_still_l2_normalises():
    analyzer = _analyzer_with_recorder(flip_tta=False)

    embedding = analyzer.embed(_cornered_crop())

    assert len(analyzer._rec.blobs) == 1
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-6)


def test_a_zero_embedding_is_an_error_not_a_zero_vector():
    class _Zero:
        def run(self, _outputs, _feed):
            return [np.zeros((1, 3), dtype=np.float32)]

    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    analyzer._rec = _Zero()
    analyzer._rec_input = "input"
    analyzer._flip_tta = False

    with pytest.raises(RuntimeError, match="zero embedding"):
        analyzer.embed(_cornered_crop())


def test_empty_and_missing_frames_are_rejected_before_inference():
    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)

    assert analyzer.detect(None) == []
    assert analyzer.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []


# ── pinned ZIP member + offline runtime ─────────────────────────────────────

def _pin(payload: bytes) -> dict:
    return {
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _fail_fetch(*_args, **_kwargs):
    raise AssertionError("offline path must not fetch")


def test_a_verified_zip_member_is_usable_offline(tmp_path, monkeypatch):
    payload = b"already-baked-r50"
    final = tmp_path / "w600k_r50.onnx"
    final.write_bytes(payload)
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    monkeypatch.setattr(md, "_fetch_pinned_file", _fail_fetch)

    result = md.ensure_verified_zip_member(
        "scrfd25g_w600k_r50", str(tmp_path), "https://example/buffalo_l.zip",
        {"size": 1, "sha256": "0" * 64}, "w600k_r50.onnx", _pin(payload),
    )

    assert result == str(final)
    assert final.read_bytes() == payload


def test_offline_missing_member_fails_before_network_or_directory_creation(
    tmp_path, monkeypatch
):
    model_dir = tmp_path / "missing"
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    monkeypatch.setattr(md, "_fetch_pinned_file", _fail_fetch)

    with pytest.raises(RuntimeError, match="PHANTHY_OFFLINE=1"):
        md.ensure_verified_zip_member(
            "scrfd25g_w600k_r50", str(model_dir), "https://example/buffalo_l.zip",
            {"size": 1, "sha256": "0" * 64}, "w600k_r50.onnx", _pin(b"expected"),
        )

    assert not model_dir.exists()


def test_offline_corrupt_member_fails_without_touching_it(tmp_path, monkeypatch):
    final = tmp_path / "w600k_r50.onnx"
    final.write_bytes(b"corrupt")
    monkeypatch.setenv("PHANTHY_OFFLINE", "1")
    monkeypatch.setattr(md, "_fetch_pinned_file", _fail_fetch)

    with pytest.raises(RuntimeError, match="missing or fails size/SHA256"):
        md.ensure_verified_zip_member(
            "scrfd25g_w600k_r50", str(tmp_path), "https://example/buffalo_l.zip",
            {"size": 1, "sha256": "0" * 64}, "w600k_r50.onnx", _pin(b"expected"),
        )

    assert final.read_bytes() == b"corrupt"


def test_zip_install_extracts_only_the_pinned_member(tmp_path, monkeypatch):
    member = "w600k_r50.onnx"
    payload = b"arcface-r50-payload"
    archive = tmp_path / "buffalo_l.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(member, payload)
        bundle.writestr("unused_detector.onnx", b"must-not-be-installed")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    monkeypatch.delenv("PHANTHY_OFFLINE", raising=False)

    def fake_fetch(_name, _url, destination, _metadata, **_kwargs):
        Path(destination).write_bytes(archive.read_bytes())

    monkeypatch.setattr(md, "_fetch_pinned_file", fake_fetch)
    result = md.ensure_verified_zip_member(
        "scrfd25g_w600k_r50", str(model_dir), "https://example/buffalo_l.zip",
        {"size": archive.stat().st_size,
         "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()},
        member, _pin(payload),
    )

    assert Path(result).read_bytes() == payload
    assert not (model_dir / "unused_detector.onnx").exists()
    assert not (model_dir / "buffalo_l.zip").exists()


def test_zip_install_refuses_a_member_it_cannot_verify(tmp_path, monkeypatch):
    expected_payload = b"expected-payload"
    archive = tmp_path / "buffalo_l.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        # Same size, different bytes: exercise the SHA256 guard rather than
        # stopping at the size check that runs first.
        bundle.writestr("w600k_r50.onnx", b"x" * len(expected_payload))
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    monkeypatch.delenv("PHANTHY_OFFLINE", raising=False)
    monkeypatch.setattr(
        md, "_fetch_pinned_file",
        lambda _n, _u, dest, _m, **_k: Path(dest).write_bytes(archive.read_bytes()),
    )

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        md.ensure_verified_zip_member(
            "scrfd25g_w600k_r50", str(model_dir), "https://example/buffalo_l.zip",
            {"size": archive.stat().st_size,
             "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()},
            "w600k_r50.onnx", _pin(b"expected-payload"),
        )

    assert not (model_dir / "w600k_r50.onnx").exists()


def test_zip_member_cannot_escape_the_model_directory(tmp_path):
    with pytest.raises(ValueError, match="Invalid model filename"):
        md.ensure_verified_zip_member(
            "scrfd25g_w600k_r50", str(tmp_path), "https://example/buffalo_l.zip",
            {"size": 1, "sha256": "0" * 64}, "../w600k_r50.onnx", _pin(b"x"),
        )


def test_selected_bundle_wires_detector_and_recogniser_together(
    tmp_path, monkeypatch
):
    calls = []
    progress = lambda *_args: None
    monkeypatch.setattr(md, "require_models_subpath", lambda path: str(path))

    def fake_bundle(name, model_dir, base, files, progress_cb=None,
                    probe_sources=True):
        calls.append({
            "name": name, "model_dir": model_dir, "base": base,
            "files": files, "progress_cb": progress_cb,
            "probe_sources": probe_sources,
        })
        return {filename: str(tmp_path / filename) for filename in files}

    monkeypatch.setattr(md, "ensure_verified_bundle", fake_bundle)

    paths = md.ensure_face_model(str(tmp_path), bundle="scrfd25g_w600k_r50",
                                 progress_cb=progress)

    assert len(calls) == 2
    detector, recogniser = calls
    assert detector["name"] == "scrfd25g_w600k_r50"
    assert detector["model_dir"] == str(tmp_path)
    assert detector["base"] == md.FACE_SCRFD25G_W600K_R50_BASE
    assert detector["files"] == {
        "scrfd_2.5g_bnkps.onnx":
            md.FACE_SCRFD25G_W600K_R50_FILES["scrfd_2.5g_bnkps.onnx"],
    }
    assert detector["progress_cb"] is progress
    assert detector["probe_sources"] is False
    assert recogniser["base"] == md.FACE_W600K_R50_SOURCES
    assert recogniser["files"] == {
        "det_10g.onnx":
            md.FACE_SCRFD25G_W600K_R50_FILES["det_10g.onnx"],
        "w600k_r50.onnx":
            md.FACE_SCRFD25G_W600K_R50_FILES["w600k_r50.onnx"],
    }
    assert recogniser["progress_cb"] is progress
    assert recogniser["probe_sources"] is False
    assert set(paths) == {
        "scrfd_2.5g_bnkps.onnx", "det_10g.onnx", "w600k_r50.onnx",
    }


def test_face_prefetch_sources_have_no_github_dependency():
    detector_sources = md.FACE_SCRFD25G_W600K_R50_BASE
    recogniser_sources = md.FACE_W600K_R50_SOURCES

    for source in [*detector_sources, *recogniser_sources]:
        assert "github.com" not in source
    assert any("myqcloud.com" in source for source in detector_sources)
    assert any("hf-mirror.com" in source for source in detector_sources)
    assert recogniser_sources[0].startswith("https://hf-mirror.com/")
    assert recogniser_sources[1].startswith("https://www.modelscope.cn/")


def test_conditional_recall_detector_is_pinned_to_domestic_mirrors():
    pin = md.FACE_SCRFD25G_W600K_R50_FILES["det_10g.onnx"]
    assert pin == {
        "size": 16923827,
        "sha256": (
            "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
        ),
    }
    assert "hf-mirror.com" in md.FACE_W600K_R50_SOURCES[0]
    assert "modelscope.cn" in md.FACE_W600K_R50_SOURCES[1]


def test_prefetch_tool_refuses_to_run_when_offline_is_inherited():
    env = dict(os.environ, PHANTHY_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, str(PERCEPTION_ROOT / "tools/prefetch_face_models.py")],
        cwd=str(PERCEPTION_ROOT), env=env, capture_output=True, text=True,
        timeout=15,
    )

    assert result.returncode != 0
    assert "PHANTHY_OFFLINE is set in the build environment" in result.stderr


# ── environment-first ports ─────────────────────────────────────────────────

@pytest.mark.parametrize(
    "resolver,env_name,config_key,default",
    [
        (main.mcp_port_from_env, "MCP_PORT", "mcp_port", main.DEFAULT_MCP_PORT),
        (main.ws_port_from_env, "WS_PORT", "ws_port", main.DEFAULT_WS_PORT),
    ],
)
def test_port_resolution_is_env_then_config_then_default(
    resolver, env_name, config_key, default, monkeypatch
):
    monkeypatch.delenv(env_name, raising=False)
    assert resolver({}) == default
    assert resolver({config_key: 18000}) == 18000
    monkeypatch.setenv(env_name, " 18001 ")
    assert resolver({config_key: 18000}) == 18001


@pytest.mark.parametrize("value", ["not-a-port", "0", "65536", "-1"])
def test_invalid_port_values_fail_with_the_source_name(value, monkeypatch):
    monkeypatch.setenv("MCP_PORT", value)
    with pytest.raises(ValueError, match="MCP_PORT"):
        main.mcp_port_from_env({"mcp_port": 15720})


def test_a_blank_port_env_var_falls_back_to_config(monkeypatch):
    monkeypatch.setenv("WS_PORT", "   ")
    assert main.ws_port_from_env({"ws_port": 18002}) == 18002


# ── face-only image filter ──────────────────────────────────────────────────

def test_face_only_filter_keeps_only_a_forced_on_face_plugin():
    cfg = {
        "mcp_port": 15720,
        "file_intake": {"enabled": True},
        "plugins": {
            "asr": {"enabled": True},
            "face_recognition": {"enabled": False, "model": "x"},
            "ocr": {"enabled": True},
        },
    }

    filtered = main.apply_face_only_filter(cfg, enabled=True)

    assert filtered is not cfg
    assert filtered["mcp_port"] == 15720
    assert filtered["file_intake"] == {"enabled": True}
    assert list(filtered["plugins"]) == ["face_recognition"]
    assert filtered["plugins"]["face_recognition"]["enabled"] is True
    assert filtered["plugins"]["face_recognition"]["model"] == "x"
    assert cfg["plugins"]["face_recognition"]["enabled"] is False


def test_face_only_filter_is_a_noop_when_disabled():
    cfg = {"plugins": {"asr": {"enabled": True}}}
    assert main.apply_face_only_filter(cfg, enabled=False) is cfg


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_face_only_environment_flag_accepts_the_documented_true_values(
    value, monkeypatch
):
    monkeypatch.setenv(main.FACE_ONLY_ENV, value)
    assert main.face_only_mode() is True


@pytest.mark.parametrize("value", ["", "0", "false", "off", "random"])
def test_face_only_environment_flag_is_opt_in(value, monkeypatch):
    monkeypatch.setenv(main.FACE_ONLY_ENV, value)
    assert main.face_only_mode() is False


def test_default_face_model_has_flip_tta_in_the_shipped_registry():
    spec = face_runtime.FACE_MODELS[face_runtime.DEFAULT_FACE_MODEL]
    assert face_runtime.DEFAULT_FACE_MODEL == "scrfd25g_w600k_r50"
    assert spec["flip_tta"] is True
    assert spec["match_threshold"] == face_runtime.DEFAULT_MATCH_THRESHOLD == 0.24


def test_shipped_weights_are_not_masked_by_the_models_bind_mount():
    spec = face_runtime.FACE_MODELS[face_runtime.DEFAULT_FACE_MODEL]
    assert spec["dir"].startswith(md.FACE_BAKED_MODELS_ROOT + "/")
    assert not spec["dir"].startswith("/models/")


def test_face_loader_admits_the_allowlisted_baked_root(tmp_path, monkeypatch):
    baked = tmp_path / "baked"
    model_dir = baked / "scrfd25g_w600k_r50"
    model_dir.mkdir(parents=True)
    monkeypatch.setattr(md, "FACE_BAKED_MODELS_ROOT", str(baked))
    monkeypatch.setattr(
        md, "ensure_verified_bundle",
        lambda name, directory, base, files, progress_cb=None,
        probe_sources=True: {
            filename: str(Path(directory) / filename) for filename in files
        },
    )

    paths = md.ensure_face_model(str(model_dir), bundle="scrfd25g_w600k_r50")

    assert set(paths) == {
        "scrfd_2.5g_bnkps.onnx", "det_10g.onnx", "w600k_r50.onnx",
    }
    assert all(Path(path).parent == model_dir for path in paths.values())


def test_face_loader_still_rejects_an_unlisted_outside_path(tmp_path):
    with pytest.raises(ValueError, match="must resolve under"):
        md.ensure_face_model(str(tmp_path / "not-a-model-root"),
                             bundle="scrfd25g_w600k_r50")
