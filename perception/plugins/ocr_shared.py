"""Host-shared OCR inference broker for multi-container Jetson deployments.

When multiple perception containers share a host IPC namespace (``--ipc=host``,
i.e. shared ``/dev/shm``), loading a separate CUDA + TensorRT context in every
container multiplies unified-memory usage by N (e.g. 6 x ~2.2 GB > 16 GB on
Jetson Orin NX).

This module elects a single leader container per adapter configuration via a
kernel-enforced ``flock`` on ``/dev/shm/phanthymotus_ocr_<sig>.lock``:

- **Leader**: builds the local TensorRT adapter once and serves ``recognize()``
  over a Unix domain socket ``/dev/shm/phanthymotus_ocr_<sig>.sock``.
- **Followers**: never import TensorRT or initialize CUDA; they return a
  lightweight client adapter immediately and forward ``recognize()`` calls to
  the leader over the Unix socket. If the leader exits, a follower
  automatically promotes itself to leader on the next request.

Single-container deployments or containers with isolated ``/dev/shm`` simply
acquire the lock and run locally with zero IPC overhead.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import socket
import socketserver
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 64 * 1024
_MAX_IMAGE_BYTES = 64 * 1024 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        chunk = conn.recv(size - received)
        if not chunk:
            raise ConnectionResetError(
                f"unexpected EOF on shared OCR socket ({received}/{size} bytes)"
            )
        end = received + len(chunk)
        view[received:end] = chunk
        received = end
    return bytes(buf)


def _send_response(conn: socket.socket, payload: dict) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn.sendall(_HEADER_STRUCT.pack(len(encoded)) + encoded)


class _OCRRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        conn: socket.socket = self.request
        conn.settimeout(120.0)
        try:
            raw_len = _recv_exact(conn, _HEADER_STRUCT.size)
            (header_len,) = _HEADER_STRUCT.unpack(raw_len)
            if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
                raise ValueError(f"invalid shared OCR header length: {header_len}")
            header = json.loads(_recv_exact(conn, header_len).decode("utf-8"))
            language = str(header.get("language", "zh"))
            image_size = int(header.get("size", 0))
            if image_size < 0 or image_size > _MAX_IMAGE_BYTES:
                raise ValueError(f"invalid shared OCR image size: {image_size}")
            image_bytes = _recv_exact(conn, image_size)
            items = self.server.adapter.recognize(image_bytes, language)
            _send_response(conn, {"ok": True, "items": items})
        except Exception as exc:  # noqa: BLE001
            log.warning("[ocr-shared] broker request failed: %s", exc)
            try:
                _send_response(conn, {"ok": False, "error": str(exc)})
            except Exception:  # noqa: BLE001
                pass


class _SharedOCRUnixServer(
    socketserver.ThreadingMixIn, socketserver.UnixStreamServer
):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, sock_path: Path, adapter: Any):
        self.adapter = adapter
        self._sock_path = sock_path
        super().__init__(str(sock_path), _OCRRequestHandler)


class _SharedOCRLeaderAdapter:
    """Wraps the local TRT adapter and owns the Unix-socket broker + flock."""

    def __init__(
        self,
        adapter: Any,
        server: _SharedOCRUnixServer,
        server_thread: threading.Thread,
        lock_fd: int,
        sock_path: Path,
    ):
        self._adapter = adapter
        self._server = server
        self._server_thread = server_thread
        self._lock_fd = lock_fd
        self._sock_path = sock_path
        self._close_lock = threading.Lock()
        self._closed = False

    def recognize(self, image_bytes: bytes, language: str = "zh") -> list:
        return self._adapter.recognize(image_bytes, language)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._server.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._server.server_close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._sock_path.exists():
                self._sock_path.unlink()
        except OSError:
            pass
        try:
            close_fn = getattr(self._adapter, "close", None)
            if callable(close_fn):
                close_fn()
        finally:
            try:
                os.close(self._lock_fd)
            except OSError:
                pass


def _try_acquire_lock(lock_path: Path) -> int | None:
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except Exception:
        os.close(fd)
        raise
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        info = f"pid={os.getpid()} mcp_port={os.getenv('MCP_PORT', '')}\n"
        os.write(fd, info.encode("utf-8"))
    except OSError:
        pass
    return fd


def _start_leader_with_fd(
    lock_fd: int, sock_path: Path, local_factory: Callable[[], Any]
) -> _SharedOCRLeaderAdapter:
    try:
        try:
            if sock_path.exists():
                sock_path.unlink()
        except OSError:
            pass
        adapter = local_factory()
        try:
            server = _SharedOCRUnixServer(sock_path, adapter)
            try:
                os.chmod(str(sock_path), 0o666)
            except OSError:
                pass
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="ocr-shared-broker",
                daemon=True,
            )
            thread.start()
        except Exception:
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001
                    pass
            raise
    except Exception:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        raise

    log.info(
        "[ocr-shared] elected leader (pid=%s, mcp_port=%s, sock=%s)",
        os.getpid(),
        os.getenv("MCP_PORT", ""),
        sock_path,
    )
    return _SharedOCRLeaderAdapter(adapter, server, thread, lock_fd, sock_path)


class _SharedOCRClientAdapter:
    """Zero-CUDA follower adapter forwarding recognize() to the host leader."""

    def __init__(
        self,
        lock_path: Path,
        sock_path: Path,
        local_factory: Callable[[], Any],
    ):
        self._lock_path = lock_path
        self._sock_path = sock_path
        self._local_factory = local_factory
        self._promote_lock = threading.Lock()
        self._promoted_leader: _SharedOCRLeaderAdapter | None = None
        self._closed = False
        log.info(
            "[ocr-shared] running as follower (pid=%s, mcp_port=%s, sock=%s)",
            os.getpid(),
            os.getenv("MCP_PORT", ""),
            sock_path,
        )

    def _call_leader(
        self, image_bytes: bytes, language: str, timeout: float
    ) -> list:
        header = json.dumps(
            {"language": language, "size": len(image_bytes)},
            ensure_ascii=False,
        ).encode("utf-8")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(self._sock_path))
            sock.sendall(_HEADER_STRUCT.pack(len(header)) + header)
            if image_bytes:
                sock.sendall(image_bytes)
            raw_len = _recv_exact(sock, _HEADER_STRUCT.size)
            (resp_len,) = _HEADER_STRUCT.unpack(raw_len)
            if resp_len <= 0 or resp_len > _MAX_RESPONSE_BYTES:
                raise RuntimeError(
                    f"invalid shared OCR response length: {resp_len}"
                )
            resp = json.loads(_recv_exact(sock, resp_len).decode("utf-8"))
            if not resp.get("ok"):
                raise RuntimeError(
                    resp.get("error") or "shared OCR leader returned failure"
                )
            return resp["items"]
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def _try_promote(self) -> _SharedOCRLeaderAdapter | None:
        with self._promote_lock:
            if self._promoted_leader is not None:
                return self._promoted_leader
            if self._closed:
                return None
            fd = _try_acquire_lock(self._lock_path)
            if fd is None:
                return None
            log.warning(
                "[ocr-shared] leader absent; promoting follower pid=%s to leader",
                os.getpid(),
            )
            self._promoted_leader = _start_leader_with_fd(
                fd, self._sock_path, self._local_factory
            )
            return self._promoted_leader

    def recognize(self, image_bytes: bytes, language: str = "zh") -> list:
        leader = self._promoted_leader
        if leader is not None:
            return leader.recognize(image_bytes, language)

        connect_timeout = float(
            os.getenv("OCR_SHARED_CONNECT_TIMEOUT", "180.0") or "180.0"
        )
        request_timeout = float(
            os.getenv("OCR_SHARED_REQUEST_TIMEOUT", "120.0") or "120.0"
        )
        deadline = time.monotonic() + connect_timeout
        last_error: Exception | None = None

        while True:
            try:
                return self._call_leader(image_bytes, language, request_timeout)
            except (
                FileNotFoundError,
                ConnectionRefusedError,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ) as exc:
                last_error = exc
                promoted = self._try_promote()
                if promoted is not None:
                    return promoted.recognize(image_bytes, language)
                if time.monotonic() >= deadline or self._closed:
                    raise RuntimeError(
                        f"timed out waiting for shared OCR leader at "
                        f"{self._sock_path}: {last_error}"
                    ) from last_error
                time.sleep(0.15)

    def close(self) -> None:
        self._closed = True
        with self._promote_lock:
            leader = self._promoted_leader
            self._promoted_leader = None
        if leader is not None:
            leader.close()


def _options_signature(options: dict) -> str:
    canonical = json.dumps(options, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def build_shared_ocr_adapter(
    options: dict, local_factory: Callable[[], Any]
) -> Any:
    """Return a host-shared leader or follower OCR adapter.

    Set ``OCR_SHARED_IPC=0`` to disable cross-container sharing and always build
    a local adapter directly.
    """
    enabled = os.getenv("OCR_SHARED_IPC", "1").strip().lower()
    if enabled in ("0", "false", "no", "off"):
        return local_factory()

    ipc_dir = Path(os.getenv("OCR_SHARED_IPC_DIR", "/dev/shm"))
    if not (ipc_dir.is_dir() and os.access(str(ipc_dir), os.W_OK | os.X_OK)):
        log.warning(
            "[ocr-shared] IPC dir %s unavailable; falling back to local adapter",
            ipc_dir,
        )
        return local_factory()

    sig = _options_signature(options)
    lock_path = ipc_dir / f"phanthymotus_ocr_{sig}.lock"
    sock_path = ipc_dir / f"phanthymotus_ocr_{sig}.sock"

    fd = _try_acquire_lock(lock_path)
    if fd is not None:
        return _start_leader_with_fd(fd, sock_path, local_factory)
    return _SharedOCRClientAdapter(lock_path, sock_path, local_factory)
