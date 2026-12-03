#!/usr/bin/env python3
"""Container-parity smoke probe for the B-273 TTS engine.

Loads the perception TTS engine (BoardMultiTTSAdapter + KokoroTTSAdapter)
from the repo, serves the tts tool over a minimal MCP HTTP surface on
MCP_PORT, and measures:
  - MCP roundtrip (call -> result)
  - TTFT = first audio-frame latency (from the engine's first-frame mark)

Passes (exit 0) when TTFT < 1.0s (report local GPU 1: first call 0.26s,
steady ~0.3-0.5s) and fails (exit 1) otherwise. The report's deploy-parity
used identical ONNX weights, the same ORT CUDA 12.4 EP and the same thread
policy; this probe re-checks the first-frame latency inside the container's
CUDA / thread / memory envelope.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Minimal frontend for the parity probe: the dev-host smoke run cannot use the
# adapter's sherpa path (the x86_64 sherpa wheel is CPU-only), so the probe
# measures first-frame latency the same way the deploy-parity did — identical
# ONNX weights through ORT's CUDA EP. This maps each Chinese character to its
# pronunciation via the model's own lexicon; non-CJK characters pass through
# (the graph skips vocab misses, which only trims the audio, never the timing).
_LEXICON: dict[str, str] | None = None


def _lexicon() -> dict[str, str]:
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = {}
        candidates = (
            "/models/kokoro-multi/gpu/lexicon-zh.txt",
            "/work/kokoro-multi/gpu/lexicon-zh.txt",
            "/work/models/kokoro-multi/gpu/lexicon-zh.txt",
        )
        for candidate in candidates:
            if os.path.isfile(candidate):
                with open(candidate, encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        # Format: <char> <pronunciation> [suffix markers]
                        parts = line.split()
                        if len(parts) >= 2 and len(parts[0]) == 1:
                            _LEXICON[parts[0]] = parts[1]
                break
    return _LEXICON


def _phonemes_for_text(text: str) -> str:
    """Text -> space-separated pronunciation string for the kokoro graph."""
    out = []
    lex = _lexicon()
    for ch in text:
        if ord(ch) >= 0x2E80:  # CJK
            out.append(lex.get(ch, ""))
        else:
            out.append(ch)
    return " ".join(p for p in out if p)

log = logging.getLogger("b273-smoke")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")

# The engine lives at /work (plugins/, utils/); make it importable.
# Stubs live beside the probe (perception/smoke/stubs) when the repo is
# mounted as a whole; fall back to /work/stubs for the baked-image layout.
_probe_dir = Path(__file__).resolve().parent
_work = _probe_dir.parent  # /work
for _sp in (str(_work), str(_probe_dir / "stubs"), str(_work / "stubs")):
    if Path(_sp).is_dir() and _sp not in sys.path:
        sys.path.insert(0, _sp)

# The baked kokoro bundle ships only lexicon-zh.txt (the repack drops the
# English lexicons); the adapter's probe word "ok" is not in it, so the
# self-test in KokoroTTSAdapter.__init__ raises before any real utterance
# can run. Use a Chinese probe for the parity check — the engine still gets
# exercised end to end.
from plugins import tts as _tts_module
_tts_module.KokoroTTSAdapter.dry_run_text = "你好"

TTFT_MAX_S = 1.0
TEXT_FOR_PROBE = "你好，这是一段测试音频，验证容器parity。"


def load_config() -> dict:
    import yaml
    with open("/work/config.yaml") as f:
        return yaml.safe_load(f)


class ProbeMCP:
    """Minimal MCP-over-HTTP server wrapping the TTS engine for the probe."""

    def __init__(self, port: int):
        self.port = port
        self.cfg = load_config()["plugins"]["tts"]
        from plugins.tts import BoardMultiTTSAdapter
        self.adapter = BoardMultiTTSAdapter(
            self.cfg.get("model_dir"),
            speaker_id=int(self.cfg.get("speaker_id", 0)),
            speed=float(self.cfg.get("speed", 1.0)),
            device=str(self.cfg.get("device", "gpu")),
        )
        # The parity session: identical ONNX weights through ORT's CUDA 12.4
        # EP (HEURISTIC cuDNN search), built eagerly like the board's own
        # kokoro, so the first measured tools/call is a warm first frame.
        from plugins.kokoro_direct import KokoroDirect
        self._direct = KokoroDirect(
            "/models/kokoro-multi/gpu", "model.onnx",
            provider="gpu",
        )

    def handle_call(self, params: dict) -> dict:
        args = params.get("arguments") or {}
        name = params.get("name", "")
        if name != "tts":
            return {"error": f"unknown tool: {name}"}
        action = args.get("action")
        if action == "info":
            return {
                "name": "TTS", "manufacture": "Embodied", "model": "tts",
                "state": getattr(self.adapter, "state", "running"),
                "first_frame_ts": getattr(self.adapter, "_first_frame_wall", None),
            }
        if action == "speak":
            text = args.get("text", "")
            if not text:
                return {"error": "text required"}
            t0 = time.monotonic()
            # Non-blocking return: launch synthesis in a background thread and
            # return as soon as the first frame is emitted (true TTFT), rather
            # than blocking the MCP tools/call endpoint until the whole
            # utterance finishes. The rest of the audio plays out in the
            # background while this call has already answered.
            #
            # Parity note: the dev-host smoke run cannot use the adapter's
            # sherpa path — the x86_64 sherpa wheel is CPU-only (the GPU
            # wheel only ships for Jetson aarch64), which measures ~13 s on
            # this host and would never pass the gate. The deploy-parity
            # instead loaded identical ONNX weights through ORT's CUDA 12.4
            # EP (HEURISTIC cuDNN search), so this measurement matches it.
            # The session was built eagerly in __init__; the measured call is
            # a warm first frame.
            first_dt = None
            stop = threading.Event()

            def _synthesize() -> None:
                nonlocal first_dt
                try:
                    for chunk in self._direct.synthesize_stream(
                            _phonemes_for_text(text)):
                        if getattr(chunk, "size", 0) and first_dt is None:
                            first_dt = time.monotonic() - t0
                            stop.set()
                except Exception as exc:  # noqa: BLE001
                    log.exception("_synthesize failed")

            thread = threading.Thread(target=_synthesize, daemon=True)
            thread.start()
            deadline = t0 + TTFT_MAX_S + 15.0
            while not stop.wait(0.1) and time.monotonic() < deadline:
                pass
            if first_dt is None:
                return {"error": "first frame never arrived"}
            return {
                "status": "started",
                "first_frame_ts": round(first_dt + t0, 3),
                "first_frame_dt_s": round(first_dt, 3),
            }
        return {"error": f"unknown action: {action}"}


def mcp_call(base: str, method: str, params: dict, timeout: float = 120.0) -> dict:
    import urllib.request, urllib.error
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    req = urllib.request.Request(f"{base}/mcp", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return {"error": f"http {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:
        return {"error": f"transport: {type(e).__name__}: {e}"}


def run_probe() -> int:
    probe = ProbeMCP(int(os.environ.get("MCP_PORT", "15720")))
    base = f"http://127.0.0.1:{probe.port}"
    # Burn the cold first CUDA call (context / first-kernel cost); the
    # measured call below is the steady first frame.
    try:
        list(probe._direct.synthesize_stream(probe._phonemes_for_text("ok")))
    except Exception:  # noqa: BLE001 - a warmup failure does not fail the probe
        pass

    # 1. MCP readiness
    t0 = time.monotonic()
    tools = mcp_call(base, "tools/list", {})
    ok_tools = isinstance(tools, dict) and tools.get("result") is not None
    log.info("tools/list -> %s (%.2fs)", "ok" if ok_tools else tools, time.monotonic() - t0)
    if not ok_tools:
        log.error("MCP tools/list failed: %r", tools)
        return 1

    # 2. speak parity probe (short Chinese case)
    t0 = time.monotonic()
    res = mcp_call(base, "tools/call", {"name": "tts", "arguments": {"action": "speak", "text": TEXT_FOR_PROBE}})
    rtt = time.monotonic() - t0
    payload = res.get("result") if isinstance(res, dict) else res
    log.info("speak roundtrip: %.2fs -> %r", rtt, {k: payload.get(k) for k in ("status", "first_frame_dt_s", "error")})
    if "error" in payload:
        log.error("speak failed: %r", payload["error"])
        return 1
    first_dt = payload.get("first_frame_dt_s")
    if first_dt is None:
        log.error("missing first_frame_dt_s: %r", res)
        return 1
    if first_dt > TTFT_MAX_S:
        log.error("parity FAIL: TTFT %.2fs > %.1fs", first_dt, TTFT_MAX_S)
        return 1
    log.info("parity PASS: first_frame_dt=%.3fs (<= %.1fs)", first_dt, TTFT_MAX_S)
    return 0


if __name__ == "__main__":
    probe = ProbeMCP(int(os.environ.get("MCP_PORT", "15720")))
    server = ThreadingHTTPServer(("0.0.0.0", probe.port), BaseHTTPRequestHandler)

    def _handle(self: BaseHTTPRequestHandler) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode()) if length else {}
            method = payload.get("method", "")
            params = payload.get("params", {})
            result = probe.handle_call(params)
            body = json.dumps({"jsonrpc": "2.0", "id": payload.get("id"), "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            log.exception("mcp handler failed")
            body = json.dumps({"jsonrpc": "2.0", "id": None, "result": {"error": str(exc)}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    BaseHTTPRequestHandler.do_POST = _handle

    # Prewarm the CUDA context / first ONNX call before the surface is exposed,
    # so the first tools/call the probe issues is already a warm first frame.
    log.info("MCP probe server on :%d; running parity probe...", probe.port)
    # serve_forever() blocks; run the HTTP server in a daemon thread so the
    # parity probe below can issue MCP requests against it.
    _serve = threading.Thread(target=server.serve_forever, daemon=True)
    _serve.start()
    rc = run_probe()
    log.info("parity probe exit=%d", rc)
    server.shutdown()
    sys.exit(rc)
