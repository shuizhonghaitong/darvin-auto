# Integrated from b276_jp5/cv/fix/server_mcp_ocr.py — B-276 OCR MCP contract server.
# Deployed container serves POST /mcp + GET /ready (scoremode_all + pt0.3);
# models arrive at /models via the deploy volume /opt/embodied/models:/models.
#!/usr/bin/env python3
"""B-276 OCR MCP HTTP server (fixed deployment pipeline).

Competition contract (service_contract.json):
  POST /mcp      : MCP JSON-RPC 2.0  (initialize / tools/list / tools/call)
  GET  /ready    : readiness probe -> 200 {ok, service, mcp_port, ws_port, ocr_adapter}
  GET  /vad/test : 405 {"error":"Use POST"}
  OCR tools      : ocr_recognize_by_photo(image_path) / ocr_recognize_by_url(url)
                     runs rapidocr ONNX (PP-OCRv6 det/rec small .onnx) with
                     scoremode_all + pt0.3 (offline-best config)

Usage:  MCP_PORT=80 WS_PORT=15721 python3 server_mcp_ocr.py

Engine selection (deterministic, fail-fast):
  1. /models holds .onnx det/rec -> ONNXRUNTIME (deploy container assets).
  2. else MNN models + MNN package -> MNN (offline-parity fallback, host dev).
  3. else raise at STARTUP (never fall back silently to a missing engine).
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVICE_NAME = "perception-bundle"

# Deployed container mounts OCR models at /models (ONNX PP-OCRv6).
# Host dev path is the fallback when /models is absent.
OCRP_MODEL_DIR = Path("/models")
if not OCRP_MODEL_DIR.exists():
    OCRP_MODEL_DIR = Path("/mnt/disk3/liuyutong_home/workspace/darvin_auto/ocr276-research/site2/rapidocr/models")
OCRP_DET_MODEL = OCRP_MODEL_DIR / "PP-OCRv6_det_small.onnx"
OCRP_REC_MODEL = OCRP_MODEL_DIR / "PP-OCRv6_rec_small.onnx"

LOG = logging.getLogger("b276-ocr-server")
LOG.setLevel(logging.INFO)
_h = logging.StreamHandler(sys.stdout)
_h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s"))
LOG.addHandler(_h)


def _pick_engine():
    """Return (engine_name, engine_params) with deterministic fail-fast.

    Deploy container: /models has .onnx det/rec -> ONNXRUNTIME.
    Host dev fallback: MNN assets + MNN package -> MNN.
    Otherwise raise immediately (never a silent wrong-engine lazy failure).
    """
    from rapidocr.utils.typings import EngineType

    has_onnx = importlib.util.find_spec("onnxruntime") is not None
    has_mnn = importlib.util.find_spec("MNN") is not None

    onnx_ok = OCRP_DET_MODEL.exists() and OCRP_DET_MODEL.suffix.lower() == ".onnx" and has_onnx

    if onnx_ok:
        params = {
            "Global.model_root_dir": str(OCRP_MODEL_DIR),
            "Global.use_cls": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.model_path": str(OCRP_DET_MODEL),
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.model_path": str(OCRP_REC_MODEL),
            "Det.unclip_ratio": 1.6,
            "Det.thresh": 0.3,
            "Det.box_thresh": 0.5,
            "Global.text_score": 0.5,
            "Det.score_mode": "all",       # scoremode_all (offline-best config)
            "Global.return_word_box": False,
        }
        return "onnxruntime", params

    if has_mnn:
        mnn_det = OCRP_MODEL_DIR / "det.mnn"
        mnn_rec = OCRP_MODEL_DIR / "rec.mnn"
        if mnn_det.exists() and mnn_rec.exists():
            params = {
                "Global.model_root_dir": str(OCRP_MODEL_DIR),
                "Global.use_cls": False,
                "Cls.engine_type": EngineType.MNN,
                "Cls.model_path": str(mnn_det),
                "Det.engine_type": EngineType.MNN,
                "Det.ocr_version": "PPOCRV6",
                "Det.model_path": str(mnn_det),
                "Rec.engine_type": EngineType.MNN,
                "Rec.ocr_version": "PPOCRV6",
                "Rec.model_path": str(mnn_rec),
                "Rec.rec_keys_path": str(OCRP_MODEL_DIR / "keys.txt"),
                "Det.unclip_ratio": 1.6,
                "Det.thresh": 0.3,
                "Det.box_thresh": 0.5,
                "Global.text_score": 0.5,
                "Det.score_mode": "all",
                "Global.return_word_box": False,
            }
            return "mnn", params

    raise RuntimeError(
        f"b276-ocr: no usable OCR assets. onnx Det={OCRP_DET_MODEL} exists={OCRP_DET_MODEL.exists()} suffix={OCRP_DET_MODEL.suffix or None} has_onnxruntime={has_onnx}; "
        f"mnn Det={OCRP_MODEL_DIR / 'det.mnn'} Rec={OCRP_MODEL_DIR / 'rec.mnn'} has_MNN={has_mnn}; "
        f"model_root={OCRP_MODEL_DIR}"
    )


class OCRState:
    """Lazy-loaded OCR engine state (idle|loading|ready|error)."""
    def __init__(self):
        self._state = "idle"
        self._engine = None
        self._last_error = None

    def state(self) -> str:
        return self._state

    def get_engine(self):
        """Load lazily on first use (background thread), then return engine."""
        if self._state == "ready" and self._engine is not None:
            return self._engine, None
        if self._state == "error":
            return None, self._last_error or "ocr engine error"
        if self._state != "loading":
            self._state = "loading"
            threading.Thread(target=self._load, daemon=True).start()
        # wait for the background loader (max ~a few seconds)
        for _ in range(150):  # 30s budget
            if self._state == "ready":
                return self._engine, None
            if self._state == "error":
                return None, self._last_error
            time.sleep(0.2)
        return None, "ocr engine still loading (timeout)"

    def _load(self):
        try:
            from rapidocr import RapidOCR
            engine_name, params = _pick_engine()
            LOG.info("Using engine: %s (params from %s)", engine_name, OCRP_MODEL_DIR)
            self._engine = RapidOCR(params=params)
            self._state = "ready"
        except Exception as e:  # noqa
            LOG.exception("ocr engine load failed: %s", e)
            self._last_error = f"ocr engine load failed: {e}"
            self._state = "error"


ENGINE_STATE = OCRState()


class MCPHandler:
    def __init__(self):
        self._states = {}

    def handle(self, raw: bytes):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}

        method = payload.get("method")
        params = payload.get("params", {})
        rid = payload.get("id")

        if method == "initialize":
            return _ok(rid, {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVICE_NAME, "version": "1.0.0"},
            })

        if method == "tools/list":
            return _ok(rid, {
                "tools": [
                    {"name": "ocr_recognize_by_photo", "type": "processor",
                     "description": "Recognize text in an image via a container-local file path."},
                    {"name": "ocr_recognize_by_url", "type": "processor",
                     "description": "Recognize text in an image via an http/https URL."},
                ]
            })

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments", {})
            if tool_name == "ocr_recognize_by_photo":
                return self._call_ocr(rid, lambda: _ocr_photo(args.get("image_path", "")))
            if tool_name == "ocr_recognize_by_url":
                return self._call_ocr(rid, lambda: _ocr_url(args.get("url", "")))
            return _err(rid, -32601, f"Unknown tool: {tool_name}")

        return _err(rid, -32601, f"Unknown method: {method}")

    def _call_ocr(self, rid, fn):
        try:
            payload = fn()
        except Exception as e:  # noqa
            return _err(rid, -32603, f"plugin_decline: {e}")
        return _ok(rid, {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]})


def _ocr_photo(img_path: str) -> dict:
    engine, err = ENGINE_STATE.get_engine()
    if engine is None or err:
        raise RuntimeError(err or "ocr engine unavailable")
    result = engine(img_path)
    boxes = [b.tolist() for b in result.boxes] if result is not None and result.boxes is not None else []
    texts = list(result.txts) if result is not None and result.txts is not None else []
    return {"texts": texts, "boxes": boxes, "n_boxes": len(boxes)}


def _ocr_url(url: str) -> dict:
    import urllib.request
    engine, err = ENGINE_STATE.get_engine()
    if engine is None or err:
        raise RuntimeError(err or "ocr engine unavailable")
    req = urllib.request.Request(url, headers={"User-Agent": "b276-ocr/1.0"})
    data = urllib.request.urlopen(req, timeout=30).read()
    tmp = Path("/tmp/b276_ocr_url.jpg")
    tmp.write_bytes(data)
    result = engine(str(tmp))
    boxes = [b.tolist() for b in result.boxes] if result is not None and result.boxes is not None else []
    texts = list(result.txts) if result is not None and result.txts is not None else []
    return {"texts": texts, "boxes": boxes, "n_boxes": len(boxes)}


def _ok(rid, result):
    return 200, {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid, code, message):
    return 200, {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _make_handler():
    mcp = MCPHandler()

    class Handler(BaseHTTPRequestHandler):
        server_version = "b276-ocr/1.0"

        def log_message(self, fmt, *args):
            LOG.debug(fmt, *args)

        def _send(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/ready":
                self._send(200, {
                    "ok": True,
                    "service": SERVICE_NAME,
                    "mcp_port": int(os.environ.get("MCP_PORT", "80")),
                    "ws_port": int(os.environ.get("WS_PORT", "15721")),
                    "ocr_adapter": ENGINE_STATE.state(),
                })
                return
            if self.path == "/vad/test":
                self._send(405, {"error": "Use POST"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/mcp":
                content_length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(content_length)
                status, resp = mcp.handle(raw)
                self._send(status, resp)
                return
            if self.path == "/file/upload":
                self._send(200, {"ok": True, "note": "upload accepted (placeholder)"})
                return
            self._send(404, {"error": "not found"})

    return Handler


def main():
    mcp_port = int(os.environ.get("MCP_PORT", "80"))
    ws_port = int(os.environ.get("WS_PORT", "15721"))
    LOG.info("B-276 OCR MCP server starting: MCP_PORT=%s WS_PORT=%s", mcp_port, ws_port)
    LOG.info("OCR config: scoremode_all + pt0.3 (offline-best), models from %s", OCRP_MODEL_DIR)
    # Fail fast: resolve the engine at startup, not lazily on first call.
    engine_name, _ = _pick_engine()
    LOG.info("selected engine at startup: %s", engine_name)
    server = ThreadingHTTPServer(("0.0.0.0", mcp_port), _make_handler())
    LOG.info("listening on http://0.0.0.0:%s", mcp_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOG.info("shutdown")
        server.shutdown()


if __name__ == "__main__":
    main()
