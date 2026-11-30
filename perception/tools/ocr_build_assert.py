#!/usr/bin/env python3
"""Build-time OCR initialisation assertion (runs on the target Jetson arch).

The online 0/54 run (task 767375b83b311f2a852f72992ddfd92c, commit 0b58520)
died in a *background* loader thread on a cosmetic status-callback arity
mismatch: the container kept answering /ready 200 while no OCR ROS2
subscriber was ever created, so every benchmark case timed out and the
failure stayed invisible. Everything here runs on the exact target stack
(numpy 1.24/1.26, onnxruntime 1.15/1.18, OpenCV 4, ROS humble, py3.8/3.10),
so assert the *production* path end to end, at build time:

  1. static imports of the ocr stack (plugins.ocr pulls in rclpy);
  2. the three baked ONNX graphs + the 6623-entry key list exist;
  3. _build_ocr_adapter with a live on_status sink (the wiring that
     crashed online) builds a working OnnxOCRAdapter;
  4. ensure_onnx_models tolerates a fetch_status-style 3-argument progress
     callback (regression: wrong-arity status must never abort the load);
  5. one real recognize() + recognize_to_payload() with the full field set;
  6. OCRPlugin preloads at init and an MCP-style start() registers a
     subscription on the requested topic (the exact online symptom).

Any failure aborts the docker build with a traceback.
"""
from __future__ import annotations

import glob
import os
import sys
import time

WORKDIR = "/work"
MODEL_DIR = "/opt/ocr_onnx_models"
KEY_TIMEOUT = 600.0

# ROS 2 Humble lands Python packages in different directories on the two
# JetPack lines: focal/JP5 uses dist-packages, while JP6 can use
# site-packages. Source setup.bash before running this script, and also add
# whichever layouts exist explicitly so the assertion does not depend on the
# build shell's inherited PYTHONPATH.
_ROS_PYTHON_GLOBS = (
    "/opt/ros/humble/**/dist-packages",
    "/opt/ros/humble/**/site-packages",
    "/ros_ws/install/**/dist-packages",
    "/ros_ws/install/**/site-packages",
)


def _bootstrap_ros_python_paths(patterns=None, python_path=None):
    """Insert existing ROS Python package directories into ``sys.path``.

    Returns all discovered paths. ``python_path`` accepts a pathsep-joined
    string, matching what a sourced ROS setup file exports.
    """
    patterns = _ROS_PYTHON_GLOBS if patterns is None else patterns
    candidates = list(patterns)
    for value in (python_path, os.environ.get("PYTHONPATH")):
        if value:
            candidates.extend(value.split(os.pathsep))

    discovered = []
    for candidate in candidates:
        for path in sorted(glob.glob(candidate, recursive=True)):
            if os.path.isdir(path) and path not in discovered:
                discovered.append(path)

    additions = [path for path in discovered if path not in sys.path]
    sys.path[:0] = additions
    return tuple(discovered)


class _step:
    """Context manager: one labelled, timed build step."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        print(f"[ocr-assert] {self.name} ...", flush=True)
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.time() - self.t0
        if exc_type is None:
            print(f"[ocr-assert] ok: {self.name} ({elapsed:.1f}s)", flush=True)
        else:
            print(f"[ocr-assert] FAILED: {self.name} after {elapsed:.1f}s "
                  f"({exc_type.__name__}: {exc})", file=sys.stderr, flush=True)
        return False


def main(workdir=WORKDIR, model_dir=MODEL_DIR):
    discovered = _bootstrap_ros_python_paths()
    print(f"[ocr-assert] ROS python paths: {list(discovered)}", flush=True)
    if workdir not in sys.path:
        sys.path.insert(0, workdir)

    with _step("static imports (rclpy / plugins.ocr / ocr_onnx / ocr_runtime / qos)"):
        import rclpy  # noqa: E402
        import plugins.ocr as ocr  # noqa: E402  (imports rclpy + msg modules)
        import plugins.ocr_onnx as ocr_onnx  # noqa: E402
        import plugins.ocr_runtime as ocr_runtime  # noqa: E402
        from utils.model_progress import fetch_status  # noqa: E402
        from utils.qos import CAMERA_QOS  # noqa: F401,E402

    with _step("model files + keys present in " + model_dir):
        for name in ocr_onnx._REQUIRED_ONNX:
            path = ocr_onnx.Path(model_dir) / name
            assert path.is_file() and path.stat().st_size > 0, \
                f"missing or empty OCR model: {path}"
        keys = ocr_onnx.Path(workdir) / "plugins" / "ppocrv4_keys.txt"
        assert keys.is_file() and keys.stat().st_size > 0, \
            f"missing or empty key list: {keys}"
        characters = ocr_onnx._load_keys(keys)
        assert len(characters) >= 6000, \
            f"ppocrv4 key list looks truncated: {len(characters)} entries"

    with _step("_build_ocr_adapter (production wiring, live on_status sink)"):
        sinks = []
        adapter = ocr._build_ocr_adapter(
            {"provider": "onnx", "model_dir": model_dir}, on_status=sinks.append)
        assert sinks, "on_status sink received no status line at all"
        print(f"[ocr-assert] status lines: {sinks}", flush=True)

    with _step("ensure_onnx_models tolerates a fetch_status 3-arg callback"):
        # The literal shape of the online bug: fetch_status's progress callback
        # needs (pct, mb_done, mb_total). A text line must be absorbed, not fatal.
        download_cb, _stage = fetch_status(sinks.append, "ppocrv4-onnx-assert")
        got = ocr_onnx.ensure_onnx_models(model_dir, progress_cb=download_cb)
        assert got == ocr_onnx.Path(model_dir), got

    with _step("recognize() + recognize_to_payload() field contract"):
        import numpy as np
        import cv2
        canvas = np.full((96, 320, 3), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", canvas)
        assert ok, "cv2.imencode failed"
        data = encoded.tobytes()
        items = adapter.recognize(data, "zh")
        assert isinstance(items, list), f"recognize returned {type(items)}"
        payload = ocr_runtime.recognize_to_payload(adapter, data, "zh", 1.0)
        for field in ("text", "items", "timestamp", "language", "image_size"):
            assert field in payload, f"payload missing field {field}: {payload}"
        assert "error" not in payload, payload
        assert payload["image_size"] == [320, 96], payload["image_size"]
        adapter.close()

    with _step("OCRPlugin preload + MCP start() registers the subscription"):
        rclpy.init()
        executor = rclpy.executors.SingleThreadedExecutor()
        try:
            plugin = ocr.OCRPlugin({"provider": "onnx", "model_dir": model_dir},
                                   executor)
            deadline = time.monotonic() + KEY_TIMEOUT
            while plugin._adapter_state not in ("ready", "error") \
                    and time.monotonic() < deadline:
                time.sleep(0.2)
            assert plugin._adapter_state == "ready", \
                f"adapter preload ended in {plugin._adapter_state!r}: " \
                f"{plugin._load_error}"
            code, info = plugin.readiness()
            assert code == 200, (code, info)

            topic = "/ocr_build_assert/camera"
            result = plugin.dispatch("ocr", {"action": "start",
                                             "input_topic": topic})
            assert result.get("state") == "running", result
            node = plugin._nodes.get(topic)
            assert node is not None and node.state == "running", \
                f"plugin registry missing the started node: {result}"
            assert node._sub is not None, "subscription handle was never created"
            sub_topic = (getattr(node._sub, "topic_name", None)
                         or getattr(node._sub, "topic", None))
            assert sub_topic == topic, \
                f"subscription topic is {sub_topic!r}, expected {topic!r}"
            plugin.dispatch("ocr", {"action": "stop"})
            spin_once = getattr(executor, "spin_once", None)
            if spin_once is not None:
                spin_once(timeout_sec=0.5)
        finally:
            shutdown = getattr(executor, "shutdown", None)
            if shutdown is not None:
                shutdown()
            try:
                rclpy.shutdown()
            except Exception:
                pass

    print("[ocr-assert] ALL CHECKS PASSED — OCR stack is initialised and "
          "subscribing on this architecture", flush=True)


if __name__ == "__main__":
    main()
