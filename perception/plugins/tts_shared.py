"""Host-shared single-leader TTS broker for multi-container Jetson deployments.

When multiple perception containers share a host IPC namespace (``--ipc=host``,
i.e. shared ``/dev/shm``), loading separate Kokoro/ONNX/CUDA contexts in every
container multiplies unified-memory usage by N (3 x ~3.0 GB > 16 GB on
Jetson Orin NX, triggering OOM kill / exit code 137).

This module elects a single leader container via a kernel-enforced ``flock`` on
``<shared_dir>/leader.lock`` (default ``/dev/shm/darvin_b273_tts_v3``):

- **Leader**: checks ``/proc/meminfo`` ``MemAvailable`` (>= 4200 MB -> ``gpu``,
  otherwise ``cpu``), instantiates ``BoardMultiTTSAdapter`` once, and serves
  stateless segment synthesis RPCs over ``<shared_dir>/broker.sock``.
- **Followers**: load zero ``sherpa_onnx``, zero ``onnxruntime``, zero CUDA
  context, and zero Janome. Each follower's ``SharedBoardMultiAdapter`` keeps
  ``_explicit_language`` and ``_speed`` local and forwards stateless
  ``synthesize`` RPCs over ``broker.sock``, yielding raw 16 kHz PCM ``bytes``.
  If the leader socket disconnects, a follower automatically promotes itself to
  leader on the next request.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import select
import socket
import socketserver
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

log = logging.getLogger(__name__)

_HEADER_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 128 * 1024
_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
_DEFAULT_SHARED_DIR = "/dev/shm/darvin_b273_tts_v6"
_MIN_GPU_MEM_MB = 3300


def get_shared_dir() -> Path:
    return Path(os.environ.get("DARVIN_TTS_SHARED_DIR") or _DEFAULT_SHARED_DIR)


def read_mem_available_mb() -> int:
    """Return MemAvailable in MB from /proc/meminfo, or -1 if unreadable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) // 1024
    except OSError:
        pass
    return -1


def select_leader_device(requested_device: str = "gpu") -> str:
    """Choose 'gpu' or 'cpu' for the leader based on /proc/meminfo MemAvailable."""
    env_dev = os.environ.get("TTS_SHARED_DEVICE", "").strip().lower()
    if env_dev in ("cpu", "gpu"):
        requested_device = env_dev
    mem_mb = read_mem_available_mb()
    if requested_device != "gpu":
        log.info(
            "[tts_shared] MemAvailable=%d MB; selected device=%s (requested=%s)",
            mem_mb,
            requested_device,
            requested_device,
        )
        return requested_device
    if mem_mb == -1:
        selected = "gpu" if env_dev == "gpu" else "cpu"
        log.info(
            "[tts_shared] MemAvailable=%d MB; selected device=%s",
            mem_mb,
            selected,
        )
        return selected
    if mem_mb >= _MIN_GPU_MEM_MB:
        log.info(
            "[tts_shared] MemAvailable=%d MB >= %d MB; selected device=gpu",
            mem_mb,
            _MIN_GPU_MEM_MB,
        )
        return "gpu"
    log.warning(
        "[tts_shared] MemAvailable=%d MB < %d MB; falling back to cpu",
        mem_mb,
        _MIN_GPU_MEM_MB,
    )
    return "cpu"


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
                f"unexpected EOF on shared TTS socket ({received}/{size} bytes)"
            )
        end = received + len(chunk)
        view[received:end] = chunk
        received = end
    return bytes(buf)


def _send_packet(conn: socket.socket, header: Dict[str, Any], payload: bytes = b"") -> None:
    encoded = json.dumps(header, ensure_ascii=False).encode("utf-8")
    conn.sendall(_HEADER_STRUCT.pack(len(encoded)) + encoded)
    if payload:
        conn.sendall(payload)


def _recv_packet(conn: socket.socket) -> Tuple[Dict[str, Any], bytes]:
    raw_len = _recv_exact(conn, _HEADER_STRUCT.size)
    (header_len,) = _HEADER_STRUCT.unpack(raw_len)
    if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"invalid shared TTS header length: {header_len}")
    header = json.loads(_recv_exact(conn, header_len).decode("utf-8"))
    payload_size = int(header.get("payload_size", 0))
    if payload_size < 0 or payload_size > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"invalid shared TTS payload size: {payload_size}")
    payload = _recv_exact(conn, payload_size) if payload_size > 0 else b""
    return header, payload


class _ThreadingUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class SharedBoardMultiBroker:
    """Single-leader Unix domain socket broker wrapping a real TTS adapter."""

    def __init__(
        self,
        adapter: Any,
        sock_path: Path,
        lock_fh: Any,
        release_every: int = 3,
    ) -> None:
        self._adapter = adapter
        self._sock_path = Path(sock_path)
        self._lock_fh = lock_fh
        self._synth_lock = threading.Lock()
        self._release_every = max(1, int(release_every))
        self._call_count = 0
        self._server: Optional[_ThreadingUnixStreamServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._sock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self._sock_path.exists():
                self._sock_path.unlink()
        except OSError:
            pass

        broker = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                while True:
                    try:
                        header, _ = _recv_packet(self.request)
                    except (ConnectionResetError, EOFError, OSError):
                        return
                    op = header.get("op")
                    if op == "ping":
                        _send_packet(self.request, {"ok": True, "payload_size": 0})
                        continue
                    if op == "synthesize":
                        try:
                            pcm = broker._handle_synthesize(
                                text=str(header.get("text", "")),
                                explicit_language=header.get("explicit_language"),
                                speed=float(header.get("speed", 1.0)),
                                client_sock=self.request,
                            )
                            _send_packet(
                                self.request,
                                {"ok": True, "payload_size": len(pcm)},
                                pcm,
                            )
                        except Exception as exc:
                            _send_packet(
                                self.request,
                                {"ok": False, "error": str(exc), "payload_size": 0},
                            )
                        continue
                    _send_packet(
                        self.request,
                        {"ok": False, "error": f"unknown op: {op!r}", "payload_size": 0},
                    )

        self._server = _ThreadingUnixStreamServer(str(self._sock_path), _Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="tts-shared-broker",
            daemon=True,
        )
        self._thread.start()
        log.info("[tts_shared] leader broker listening on %s", self._sock_path)

    @staticmethod
    def _client_disconnected(client_sock: Optional[socket.socket]) -> bool:
        if client_sock is None:
            return False
        try:
            readable, _, _ = select.select([client_sock], [], [], 0)
            if readable:
                peek = client_sock.recv(1, socket.MSG_PEEK)
                if peek == b"":
                    return True
        except OSError:
            return True
        return False

    def _handle_synthesize(
        self,
        text: str,
        explicit_language: Optional[str],
        speed: float,
        abort_check: Optional[Callable[[], bool]] = None,
        client_sock: Optional[socket.socket] = None,
    ) -> bytes:
        with self._synth_lock:
            if (abort_check is not None and abort_check()) or self._client_disconnected(client_sock):
                return b""
            prev_lang = getattr(self._adapter, "_explicit_language", "")
            kokoro = getattr(self._adapter, "_kokoro", None)
            prev_kokoro_explicit = getattr(kokoro, "_language_explicit", False) if kokoro is not None else False
            prev_speed = getattr(self._adapter, "_speed", 1.0)
            try:
                if explicit_language:
                    self._adapter.set_language(explicit_language)
                elif hasattr(self._adapter, "reset_explicit_language"):
                    self._adapter.reset_explicit_language()
                elif hasattr(self._adapter, "_explicit_language"):
                    self._adapter._explicit_language = ""
                if speed != prev_speed:
                    self._adapter.set_speed(speed)
                chunks = list(self._adapter.synthesize_stream(text))
                return b"".join(chunks)
            finally:
                try:
                    if prev_lang:
                        self._adapter.set_language(prev_lang)
                    elif hasattr(self._adapter, "reset_explicit_language"):
                        self._adapter.reset_explicit_language()
                    elif hasattr(self._adapter, "_explicit_language"):
                        self._adapter._explicit_language = ""
                    if kokoro is not None:
                        kokoro._language_explicit = prev_kokoro_explicit
                    if speed != prev_speed:
                        self._adapter.set_speed(prev_speed)
                except Exception:
                    pass
                self._call_count += 1
                if self._call_count % self._release_every == 0:
                    try:
                        from plugins.tts import _release_memory
                        _release_memory()
                    except Exception:
                        pass

    def close(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        try:
            if self._sock_path.exists():
                self._sock_path.unlink()
        except OSError:
            pass
        if self._adapter is not None:
            closer = getattr(self._adapter, "close", None)
            if closer is not None:
                try:
                    closer()
                except Exception:
                    pass
            self._adapter = None
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
                self._lock_fh.close()
            except Exception:
                pass
            self._lock_fh = None


class SharedBoardMultiAdapter:
    """TTSAdapter-compatible client/leader proxy for BoardMultiTTSAdapter."""

    dry_run_text = "ok"
    sample_rate = 16000

    supports_abort_check = True

    def __init__(
        self,
        adapter_factory: Callable[[str], Any],
        requested_device: str = "gpu",
        language: Optional[str] = None,
        speed: float = 1.0,
        shared_dir: Optional[Path] = None,
        connect_timeout_s: float = 240.0,
        chunk_bytes: int = 3200,
    ) -> None:
        self._adapter_factory = adapter_factory
        self._requested_device = requested_device
        self._explicit_language: Optional[str] = language
        self._speed: float = float(speed)
        self._shared_dir = Path(shared_dir) if shared_dir is not None else get_shared_dir()
        self._lock_path = self._shared_dir / "leader.lock"
        self._sock_path = self._shared_dir / "broker.sock"
        self._connect_timeout_s = float(connect_timeout_s)
        self._chunk_bytes = max(320, int(chunk_bytes))
        self._broker: Optional[SharedBoardMultiBroker] = None
        self._election_lock = threading.Lock()

        self._ensure_leader_or_ready()

    @property
    def is_leader(self) -> bool:
        return self._broker is not None

    def _try_become_leader(self) -> bool:
        self._shared_dir.mkdir(parents=True, exist_ok=True)
        fh = open(self._lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            return False
        except OSError:
            fh.close()
            return False

        try:
            device = select_leader_device(self._requested_device)
            adapter = self._adapter_factory(device)
            broker = SharedBoardMultiBroker(adapter, self._sock_path, fh)
            broker.start()
            self._broker = broker
            return True
        except Exception:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                fh.close()
            except Exception:
                pass
            raise

    def _wait_for_socket(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._sock_path.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                        conn.settimeout(2.0)
                        conn.connect(str(self._sock_path))
                        _send_packet(conn, {"op": "ping", "payload_size": 0})
                        hdr, _ = _recv_packet(conn)
                        if hdr.get("ok"):
                            return
                except OSError:
                    pass
            # If the leader died before creating the socket, try promoting.
            if self._try_become_leader():
                return
            time.sleep(0.1)
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for shared TTS broker at {self._sock_path}"
        )

    def _ensure_leader_or_ready(self) -> None:
        with self._election_lock:
            if self._broker is not None:
                return
            if self._try_become_leader():
                return
            self._wait_for_socket(self._connect_timeout_s)
            # Verify follower can synthesize a single "ok" probe so /ready is truthful.
            probe_pcm = self._rpc_synthesize(self.dry_run_text)
            if not probe_pcm:
                raise RuntimeError("Shared TTS follower probe returned empty audio")

    def _rpc_synthesize(
        self,
        text: str,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> bytes:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            if abort_check is not None and abort_check():
                return b""
            if self._broker is not None:
                return self._broker._handle_synthesize(
                    text=text,
                    explicit_language=self._explicit_language,
                    speed=self._speed,
                    abort_check=abort_check,
                )
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                    conn.settimeout(60.0)
                    conn.connect(str(self._sock_path))
                    _send_packet(
                        conn,
                        {
                            "op": "synthesize",
                            "text": text,
                            "explicit_language": self._explicit_language,
                            "speed": self._speed,
                            "payload_size": 0,
                        },
                    )
                    deadline = time.monotonic() + 55.0
                    while True:
                        if abort_check is not None and abort_check():
                            conn.close()
                            return b""
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Shared TTS RPC response timed out after 55.0s")
                        readable, _, _ = select.select([conn], [], [], min(0.25, remaining))
                        if readable:
                            break
                    hdr, payload = _recv_packet(conn)
                    if not hdr.get("ok"):
                        raise RuntimeError(hdr.get("error") or "shared TTS synthesize failed")
                    return payload
            except (TimeoutError, socket.timeout):
                raise
            except (ConnectionError, OSError, ValueError) as exc:
                last_exc = exc
                log.warning(
                    "[tts_shared] leader connection failed (attempt %d/3): %s",
                    attempt + 1,
                    exc,
                )
                with self._election_lock:
                    if self._broker is None and not self._try_become_leader():
                        self._wait_for_socket(min(10.0, self._connect_timeout_s))
        raise RuntimeError(f"Shared TTS RPC failed after failover attempts: {last_exc}")

    def set_language(self, language: str) -> None:
        self._explicit_language = language

    def set_speed(self, speed: float) -> None:
        self._speed = float(speed)

    def synthesize_stream(
        self,
        text: str,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[bytes]:
        pcm = self._rpc_synthesize(text, abort_check=abort_check)
        for i in range(0, len(pcm), self._chunk_bytes):
            yield pcm[i : i + self._chunk_bytes]

    def synthesize(self, text: str) -> bytes:
        return self._rpc_synthesize(text)

    def close(self) -> None:
        if self._broker is not None:
            self._broker.close()
            self._broker = None
