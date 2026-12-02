#!/usr/bin/env python3
"""
plugins/vop_infer_proxy.py — single-leader shared inference for the VOP subnet.

The evaluation shell starts 10 SUT instances per Jetson Orin-8G machine with
`--ipc=host --pid=host --network=host` (observed in the platform task logs), so
all instances share the host's /dev/shm but nothing else. Ten resident
TensorRT contexts plus ten ROS stacks overflow the 8 GB unified memory (the
prior run's SUT instance was OOM-killed with exit 137 within 36 s of the
stream starting).

This module keeps exactly ONE TensorRT context per box:

  * a file lock on /dev/shm elects one instance as the inference *leader*;
  * the leader deserializes the shared engine cache (built once — see
    plugins/vop_light_runtime.py) and serves raw-frame -> raw-engine-rows
    requests over a Unix domain socket, also on /dev/shm;
  * every other instance is a *follower*: it never imports tensorrt, sends its
    frame bytes to the leader and receives the raw output rows plus the
    letterbox meta, so the plugin's existing decode_detections path (with its
    own per-instance confidence threshold) runs unchanged locally.

Failure containment:
  * leader dies  -> the kernel drops its flock; the next follower that sees a
    dead socket wins the election, reuses the cached engine (no rebuild) and
    re-binds;
  * no leader within VOP_PROXY_WAIT_S -> the instance loads a local engine
    itself (correctness over the memory budget in that corner case);
  * /dev/shm too small / not writable, or VOP_PROXY=0 -> pure local mode.

Wire format: one JSON message per request, 8-byte big-endian length prefix;
frame / row payloads are base64 (JSON cannot carry raw bytes).
"""

from __future__ import annotations

import base64
import errno
import fcntl
import json
import logging
import os
import socket
import struct
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

_LEN = struct.Struct(">Q")
_REQ_TIMEOUT_S = float(os.environ.get("VOP_PROXY_REQ_TIMEOUT_S", "30"))


def proxy_enabled() -> bool:
    return os.environ.get("VOP_PROXY", "1").strip().lower() not in ("0", "false", "off")


def _shm_root() -> str | None:
    """/dev/shm when it is usable and big enough, else None (pure-local mode)."""
    root = os.environ.get("VOP_PROXY_SHM_DIR", "").strip() or "/dev/shm"
    try:
        os.makedirs(root, exist_ok=True)
        probe = os.path.join(root, f".vop-proxy-probe-{os.getpid()}")
        with open(probe, "w") as handle:
            handle.write("ok")
        os.unlink(probe)
    except OSError:
        return None
    try:
        usage = os.statvfs(root)
        free_mb = (usage.f_bavail * usage.f_frsize) / (1 << 20)
        if free_mb < 64:
            log.warning("[vop-proxy] %s has only %.0f MB free; using local engines",
                        root, free_mb)
            return None
    except OSError:
        pass
    return root


def _send_msg(sock: socket.socket, payload: dict) -> None:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(_LEN.pack(len(data)) + data)


def _recv_msg(sock: socket.socket) -> dict | None:
    head = b""
    while len(head) < 8:
        chunk = sock.recv(8 - len(head))
        if not chunk:
            return None
        head += chunk
    (length,) = _LEN.unpack(head)
    if length > (64 << 20):
        return None
    body = b""
    while len(body) < length:
        chunk = sock.recv(min(length - len(body), 1 << 20))
        if not chunk:
            return None
        body += chunk
    return json.loads(body.decode("utf-8"))


class _Election:
    """Process-lifetime flock; the holder is the box's inference leader."""

    def __init__(self, lock_path: str):
        self.path = lock_path
        self._fd = None

    def acquire_nonblocking(self) -> bool:
        try:
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except (BlockingIOError, OSError):
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            return False

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    @property
    def held(self) -> bool:
        return self._fd is not None


class _LeaderServer:
    """Serves raw-frame -> raw-rows inference from one local engine session."""

    def __init__(self, socket_path: str, session):
        self._socket_path = socket_path
        self._session = session
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._infer_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._clients = 0
        self._client_conns: set[socket.socket] = set()

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._sock.bind(self._socket_path)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                # Stale socket of a dead leader. We hold the election lock, so
                # no live leader exists — remove and rebind.
                os.unlink(self._socket_path)
                self._sock.bind(self._socket_path)
            else:
                raise
        self._sock.listen(16)
        self._sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._serve, daemon=True,
                                        name="vop-proxy-serve")
        self._thread.start()
        log.info("[vop-proxy] leader serving on %s (input %s)",
                 self._socket_path, self._session.input_size)

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True,
                             name="vop-proxy-client").start()

    def _handle(self, conn: socket.socket) -> None:
        self._clients += 1
        self._client_conns.add(conn)
        try:
            conn.settimeout(120.0)
            while True:
                msg = _recv_msg(conn)
                if msg is None:
                    break
                if msg.get("kind") == "infer":
                    reply = self._infer(msg)
                elif msg.get("kind") == "ping":
                    reply = {"ok": True, "clients": self._clients}
                else:
                    reply = {"ok": False, "error": "unknown kind"}
                _send_msg(conn, reply)
        except (OSError, ValueError, KeyError):
            pass
        finally:
            self._clients -= 1
            self._client_conns.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _infer(self, msg: dict) -> dict:
        from plugins.vision_runtime import letterbox, to_blob

        frame = np.frombuffer(base64.b64decode(msg["frame"]), dtype=np.uint8)
        frame = frame.reshape(int(msg["h"]), int(msg["w"]), int(msg["c"]))
        started = time.monotonic()
        canvas, meta = letterbox(frame, self._session.input_size[0],
                                 self._session.input_size[1])
        blob = to_blob(canvas, self._session._engine.input_dtype)
        with self._infer_lock:
            outputs = self._session._engine.infer(blob)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        arr = np.ascontiguousarray(np.asarray(outputs, dtype=np.float32))
        return {
            "ok": True,
            "rows": base64.b64encode(arr.tobytes()).decode("ascii"),
            "dtype": "float32",
            "shape": list(arr.shape),
            "meta": {"scale": float(meta.scale), "pad_x": float(meta.pad_x),
                     "pad_y": float(meta.pad_y), "orig_w": int(meta.orig_w),
                     "orig_h": int(meta.orig_h)},
            "ms": round(elapsed_ms, 1),
        }

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        # Close live client connections too: without this the per-connection
        # handler threads keep serving an in-process follower (e.g. when the
        # plugin tears a session down), so it never sees the leader as dead.
        for conn in list(self._client_conns):
            try:
                conn.close()
            except OSError:
                pass
        try:
            os.unlink(self._socket_path)
        except OSError:
            pass


def _try_connect(socket_path: str, timeout: float = 0.5) -> socket.socket | None:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(socket_path)
        sock.settimeout(None)
        return sock
    except (OSError, socket.timeout):
        try:
            sock.close()
        except OSError:
            pass
        return None


class SharedInference:
    """Duck-typed VisionEngineSession: input_size / class_names / infer / close.

    ``session_factory`` is a zero-arg callable that produces a
    plugins.vision_runtime.VisionEngineSession (for the light model it builds
    the file-locked shared-cache engine first). It is invoked ONLY in this
    process when the process becomes the leader or runs pure-local — a
    follower never calls it, so it never imports tensorrt.

    infer(frame_bgr) returns (raw engine rows, LetterboxMeta) exactly like the
    reference session, whether this process is the leader, a follower, or a
    lone local instance.
    """

    def __init__(self, session_factory, vocab: list[str], key: str = "vop220"):
        from plugins.vision_runtime import LetterboxMeta
        self._LetterboxMeta = LetterboxMeta

        self._session_factory = session_factory
        self._vocab = list(vocab)
        self._key = key
        self._local = None
        self._election: _Election | None = None
        self._server: _LeaderServer | None = None
        self._conn: socket.socket | None = None
        self._conn_lock = threading.Lock()
        self._role = "local"
        self._input_size = (640, 640)
        self._fail_count = 0
        self._lock_path = ""
        self._socket_path = ""

        if not proxy_enabled():
            log.info("[vop-proxy] disabled by env; local engine mode")
            self._init_local()
            return

        root = _shm_root()
        if root is None:
            log.info("[vop-proxy] no usable shared shm dir; local engine mode")
            self._init_local()
            return

        key = os.environ.get("VOP_PROXY_KEY", "").strip() or self._key
        self._lock_path = os.path.join(root, f"{key}.elect.lock")
        self._socket_path = os.path.join(root, f"{key}.infer.sock")

        # 1) an existing leader already serves -> join it (zero TRT here)
        conn = _try_connect(self._socket_path)
        if conn is not None:
            self._conn = conn
            self._role = "follower"
            log.info("[vop-proxy] attached to existing leader on %s", self._socket_path)
            return

        # 2) otherwise try to become the leader
        self._election = _Election(self._lock_path)
        if self._election.acquire_nonblocking():
            self._role = "leader"
            self._init_local()
            self._server = _LeaderServer(self._socket_path, self._local)
            self._server.start()
            return

        # 3) another instance is being elected -> wait for its socket; if no
        #    leader ever appears, degrade to a local engine rather than die
        wait_s = float(os.environ.get("VOP_PROXY_WAIT_S", "600"))
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            sleep_s = min(2.0, max(0.05, deadline - time.monotonic()))
            time.sleep(sleep_s)
            conn = _try_connect(self._socket_path)
            if conn is not None:
                self._conn = conn
                self._role = "follower"
                log.info("[vop-proxy] attached to leader on %s after waiting",
                         self._socket_path)
                return
        log.warning("[vop-proxy] no leader within %.0f s; loading a local engine", wait_s)
        self._election.release()
        self._role = "local"
        self._init_local()

    def _init_local(self) -> None:
        self._local = self._session_factory()
        self._input_size = self._local.input_size
        names = self._local.class_names()
        if names:
            self._vocab = names
        log.info("[vop-proxy] local engine ready (role=%s)", self._role)

    def _local_infer(self, frame: np.ndarray):
        """Leader-side (or lone-local) inference through the resident engine."""
        from plugins.vision_runtime import letterbox, to_blob
        canvas, meta = letterbox(frame, self._input_size[0], self._input_size[1])
        blob = to_blob(canvas, self._local._engine.input_dtype)
        if self._server is not None:
            with self._server._infer_lock:
                outputs = self._local._engine.infer(blob)
        else:
            outputs = self._local._engine.infer(blob)
        return np.ascontiguousarray(np.asarray(outputs, dtype=np.float32)), meta

    # ── VisionEngineSession surface ─────────────────────────────────────────

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    def class_names(self) -> list[str]:
        return list(self._vocab)

    def role(self) -> str:
        return self._role

    def infer(self, frame: np.ndarray):
        if self._role == "follower":
            try:
                return self._infer_remote(frame)
            except Exception as exc:
                self._fail_count += 1
                log.error("[vop-proxy] remote inference failed (%s): %s",
                          self._fail_count, exc)
                # If the old leader died, the kernel dropped its flock: take
                # over the box on this very frame. If a live leader still
                # holds the lock, stay a follower and retry on the next frame
                # (a second context is exactly what the budget forbids).
                self._promote_or_local()
                if self._role in ("leader", "local") and self._local is not None:
                    return self._local_infer(frame)
                raise
        return self._local_infer(frame)

    def _infer_remote(self, frame: np.ndarray):
        payload = {
            "kind": "infer",
            "h": int(frame.shape[0]),
            "w": int(frame.shape[1]),
            "c": int(frame.shape[2]) if frame.ndim == 3 else 1,
            "frame": base64.b64encode(
                np.ascontiguousarray(frame).tobytes()).decode("ascii"),
        }
        response = self._roundtrip(payload)
        rows = np.frombuffer(base64.b64decode(response["rows"]),
                             dtype=response["dtype"]).reshape(response["shape"])
        m = response["meta"]
        meta = self._LetterboxMeta(m["scale"], m["pad_x"], m["pad_y"],
                                   m["orig_w"], m["orig_h"])
        return rows, meta

    class _PromotedLocally(Exception):
        """Raised from the retry loop once this process took over; the caller
        then serves the frame from its own resident engine."""

    def _roundtrip(self, payload: dict) -> dict:
        deadline = time.monotonic() + _REQ_TIMEOUT_S
        while True:
            with self._conn_lock:
                conn = self._conn
                self._conn = None
            try:
                if conn is not None:
                    _send_msg(conn, payload)
                    response = _recv_msg(conn)
                    if response is None:
                        raise OSError("leader connection closed")
                    if not response.get("ok", False):
                        raise OSError(f"leader error: {response.get('error')}")
                    with self._conn_lock:
                        self._conn = conn
                    return response
                raise OSError("no leader connection")
            except OSError:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                if time.monotonic() > deadline:
                    raise
                # The leader may be gone: try to re-attach before sleeping so
                # recovery is as fast as the socket allows.
                conn2 = _try_connect(self._socket_path)
                if conn2 is not None:
                    with self._conn_lock:
                        self._conn = conn2
                    continue
                # No one is listening. If the election lock is free the old
                # leader is dead — take over on this very frame instead of
                # burning the whole request timeout. If the lock is still
                # held (leader alive but socket not up / mid-build), keep
                # waiting: forking a second context is what the budget
                # forbids.
                self._promote_or_local()
                if self._role in ("leader", "local"):
                    raise self._PromotedLocally()
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))

    def _promote_or_local(self) -> None:
        """A follower whose leader vanished: take the election if it is free.

        A held lock means a *live* leader exists, in which case this instance
        deliberately stays a follower: forking a second resident engine is
        precisely the memory blow-up the proxy exists to prevent. The only
        pure-local degradation is the boot-time one in __init__ (no leader
        ever appeared within VOP_PROXY_WAIT_S).
        """
        if self._role != "follower":
            return
        log.warning("[vop-proxy] leader unreachable; attempting re-election")
        self._election = _Election(self._lock_path)
        if self._election.acquire_nonblocking():
            self._role = "leader"
            self._init_local()
            self._server = _LeaderServer(self._socket_path, self._local)
            self._server.start()
            return
        self._election.release()
        log.warning("[vop-proxy] election still held by a live leader; "
                    "staying follower")

    def close(self) -> None:
        if self._server is not None:
            self._server.stop()
        if self._election is not None:
            self._election.release()
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None
        if self._local is not None:
            try:
                self._local.close()
            except Exception:
                pass
