#!/usr/bin/env python3
"""x86 stubs for the T4 offline service test (no GPU, no ROS, no network).

Installed by t4_offline_child.py BEFORE `import main`, so every lazy import
performed by the perception stack during a live service run resolves to the
stubs here instead of to rclpy / TensorRT / COS downloads:

  * rclpy (+ executors / node / qos) and sensor_msgs / std_msgs msg types —
    enough for the on-demand (topic-less) VOP node path; the real ROS stream
    path is deliberately NOT exercised here and stays "unverified" in
    t4_evaluation.md;
  * plugins.vision_runtime.VisionEngineSession — a counting fake whose
    engine returns two fixed detection rows;
  * plugins.vop_light_runtime.ensure_light_engine — returns a fake engine
    path without building anything;
  * plugins.vop_infer_proxy.SharedInference — subclassed to track live
    instances so the sidecar can report each process's proxy role.

The sidecar (T4_SIDECAR) is a JSON file rewritten every 0.5 s with
{t, role, sessions, maxrss_kb} — the parent reads it to assert exactly one
engine session exists box-wide and to record peak RSS.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import types

import numpy as np

SESSIONS = {"count": 0}
VOCAB: list[str] = []

# ── fake rclpy ───────────────────────────────────────────────────────────────

class _Any:
    """Permissive stand-in for ROS objects the topic-less path never uses."""

    def __call__(self, *args, **kwargs):
        return _Any()

    def __getattr__(self, item):
        return _Any()

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False

    def __int__(self):
        return 0


class QoSProfile:
    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)


class _Policy:
    BEST_EFFORT = "best_effort"
    RELIABLE = "reliable"
    KEEP_LAST = "keep_last"
    KEEP_ALL = "keep_all"
    VOLATILE = "volatile"
    TRANSIENT_LOCAL = "transient_local"


class String:
    def __init__(self, *args, **kwargs):
        self.data = b""


class CompressedImage:
    def __init__(self, *args, **kwargs):
        self.data = b""
        self.format_ = ""
        self.header = types.SimpleNamespace(
            stamp=types.SimpleNamespace(sec=0, nsec=0), frame_id="")


class _Publisher:
    def __init__(self, topic):
        self.topic = topic
        self.published = 0

    def publish(self, msg):
        self.published += 1


class _Subscription:
    def __init__(self, topic, callback):
        self.topic = topic
        self.callback = callback


class Node:
    """Permissive rclpy.node.Node double for the on-demand (no-topic) node."""

    def __init__(self, name, *args, **kwargs):
        self._name = name
        self._pubs: list[_Publisher] = []
        self._subs: list[_Subscription] = []
        self._destroyed = False

    def create_publisher(self, msg_type, topic, qos=None):
        pub = _Publisher(topic)
        self._pubs.append(pub)
        return pub

    def create_subscription(self, msg_type, topic, callback, qos=None):
        sub = _Subscription(topic, callback)
        self._subs.append(sub)
        return sub

    def destroy_node(self):
        self._destroyed = True

    def get_name(self):
        return self._name

    def get_logger(self):
        return logging.getLogger("t4fake-ros")

    def __getattr__(self, item):
        return _Any()


class _Executor:
    def __init__(self):
        self._stopped = threading.Event()
        self._nodes: list = []

    def add_node(self, node):
        self._nodes.append(node)

    def remove_node(self, node):
        if node in self._nodes:
            self._nodes.remove(node)

    def spin(self):
        self._stopped.wait()

    def shutdown(self):
        self._stopped.set()


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _install_rclpy() -> None:
    rclpy = _module("rclpy", init=lambda: None, shutdown=lambda: None,
                    ok=lambda: True)
    rclpy.executors = _module("rclpy.executors",
                              MultiThreadedExecutor=_Executor,
                              SingleThreadedExecutor=_Executor)
    rclpy.node = _module("rclpy.node", Node=Node)
    rclpy.qos = _module("rclpy.qos", QoSProfile=QoSProfile,
                        ReliabilityPolicy=_Policy, HistoryPolicy=_Policy,
                        DurabilityPolicy=_Policy)
    sensor_msgs = _module("sensor_msgs")
    sensor_msgs.msg = _module("sensor_msgs.msg", CompressedImage=CompressedImage)
    std_msgs = _module("std_msgs")
    std_msgs.msg = _module("std_msgs.msg", String=String)

# ── fake vision engine ───────────────────────────────────────────────────────

def _fake_rows() -> np.ndarray:
    """(1, 8, 38) NMS-free head rows: two detections, classes 1 and 3."""
    rows = np.zeros((1, 8, 38), dtype=np.float32)
    rows[0, 0, 0:6] = [100, 50, 300, 400, 0.91, 1]
    rows[0, 1, 0:6] = [200, 100, 500, 500, 0.55, 3]
    return rows


class _FakeEngine:
    input_dtype = np.float32

    def infer(self, blob):
        return _fake_rows()


class FakeSession:
    """Counting double for vision_runtime.VisionEngineSession."""

    def __init__(self, engine_path, **kwargs):
        SESSIONS["count"] += 1
        self._engine = _FakeEngine()

    @property
    def input_size(self):
        return (640, 640)

    def class_names(self):
        return list(VOCAB)

    def infer(self, frame):
        from plugins.vision_runtime import letterbox, to_blob
        canvas, meta = letterbox(frame, 640, 640)
        blob = to_blob(canvas, self._engine.input_dtype)
        return self._engine.infer(blob), meta

    def close(self):
        pass

# ── sidecar ──────────────────────────────────────────────────────────────────

TRACKED: list = []


def _sidecar_loop() -> None:
    import resource
    path = os.environ.get("T4_SIDECAR", "")
    if not path:
        return
    while True:
        role = "pending"
        if TRACKED:
            try:
                role = TRACKED[-1].role()
            except Exception:
                role = "error"
        info = {
            "t": round(time.time(), 2),
            "role": role,
            "sessions": SESSIONS["count"],
            "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as handle:
                json.dump(info, handle)
            os.replace(tmp, path)
        except OSError:
            pass
        time.sleep(0.5)

# ── entry ────────────────────────────────────────────────────────────────────

def install() -> None:
    global VOCAB
    vocab_path = os.environ.get("VOP_VOCAB_PATH", "").strip()
    try:
        with open(vocab_path, encoding="utf-8") as handle:
            data = json.load(handle)
        names = data.get("classes") if isinstance(data, dict) else data
        VOCAB = [str(n) for n in names]
    except (OSError, ValueError):
        VOCAB = [f"object_{i:03d}" for i in range(220)]

    _install_rclpy()

    import plugins.vision_runtime as vr
    vr.VisionEngineSession = FakeSession

    import plugins.vop_light_runtime as vlr
    vlr.ensure_light_engine = (
        lambda onnx_path, names, imgsz=640: "t4-fake-light.engine")

    import plugins.vop_infer_proxy as proxy

    _Original = proxy.SharedInference

    class TrackedSharedInference(_Original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            TRACKED.append(self)

    proxy.SharedInference = TrackedSharedInference

    threading.Thread(target=_sidecar_loop, daemon=True,
                     name="t4-sidecar").start()
