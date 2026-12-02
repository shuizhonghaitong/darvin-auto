#!/usr/bin/env python3
"""T4 offline service test: two live SUT instances, one engine box-wide.

Spawns TWO real `perception/main.py` processes (the exact entry point the
evaluation shell runs) on this x86 box with fake rclpy/engine stubs, then
drives them over MCP exactly the way the judge does:
  POST /mcp  initialize → tools/list → tools/call.

Asserts:
  * instance A becomes the proxy LEADER, instance B the FOLLOWER;
  * exactly one engine session is constructed box-wide (sidecar counts);
  * recognize_by_photo returns byte-identical 220-vocab objects on both
    instances (follower answers come from the shared leader engine);
  * info / list_recognizable_objects report the full 220-class vocabulary;
  * peak RSS per instance is recorded for the memory-budget table.

NOT exercised (recorded unverified in t4_evaluation.md): the ROS2
streaming path (no real rclpy here) and real TensorRT on Jetson.

Run:  python3 perception/tests/test_vop_offline_service.py
Exit 0 on success.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PERCEPTION = os.path.dirname(HERE)
CHILD = os.path.join(HERE, "t4_offline_child.py")

N_CLASSES = 220
PORT_A, PORT_B = 15821, 15822
WS_A, WS_B = 15921, 15922


def mcp_call(port: int, method: str, params: dict, rid: int) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method,
                       "params": params}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def mcp_tool_call(port: int, name: str, arguments: dict, rid: int) -> dict:
    response = mcp_call(port, "tools/call",
                        {"name": name, "arguments": arguments}, rid)
    if "error" in response:
        raise RuntimeError(f"tools/call {name} error: {response['error']}")
    content = response["result"]["content"]
    return json.loads(content[0]["text"])


def start_instance(mcp_port: int, ws_port: int, env_extra: dict,
                   log_path: str, sidecar_path: str):
    env = dict(os.environ)
    env.update({
        "MCP_PORT": str(mcp_port),
        "WS_PORT": str(ws_port),
        "AGENT_CORE_URL": "disabled",
        "VOP_PREWARM_STAGGER_S": "0",
        "VOP_PROXY_WAIT_S": "60",
        "T4_SIDECAR": sidecar_path,
    })
    env.update(env_extra)
    log = open(log_path, "w")
    proc = subprocess.Popen([sys.executable, CHILD], cwd=PERCEPTION,
                            stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log


def wait_ready(proc, port: int, timeout: float = 120.0) -> list[str]:
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"instance {port} exited early rc={proc.returncode}")
        try:
            mcp_call(port, "initialize", {}, 1)
            listing = mcp_call(port, "tools/list", {}, 2)
            names = [t["name"] for t in listing["result"]["tools"]]
            if "vop" in names:
                return names
        except Exception as exc:  # noqa: BLE001 — readiness polling
            last_error = exc
        time.sleep(1.0)
    raise RuntimeError(f"MCP never ready on {port}: {last_error}")


def make_image(path: str) -> None:
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(42)
    image = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    Image.fromarray(image[:, :, ::-1], "RGB").save(path)


def read_sidecar(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def stop_instance(proc, log, tag: str) -> int:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    log.close()
    return proc.returncode


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="t4-vop-service-")
    onnx_path = os.path.join(tmp, "fake-vop220.onnx")
    with open(onnx_path, "wb") as handle:
        handle.write(os.urandom(1 << 20))  # content irrelevant: engine is faked
    vocab_path = os.path.join(tmp, "vocab220.json")
    names = [f"object_{i:03d}" for i in range(N_CLASSES)]
    with open(vocab_path, "w", encoding="utf-8") as handle:
        json.dump({"classes": names}, handle)
    image_path = os.path.join(tmp, "frame.png")
    make_image(image_path)
    env_extra = {
        "VOP_ONNX_PATH": onnx_path,
        "VOP_VOCAB_PATH": vocab_path,
        "VOP_PROXY_SHM_DIR": os.path.join(tmp, "proxy"),
        "VOP_MODEL_DIR": os.path.join(tmp, "models"),
    }
    os.makedirs(env_extra["VOP_PROXY_SHM_DIR"], exist_ok=True)

    sidecar_a = os.path.join(tmp, "sidecar_a.json")
    sidecar_b = os.path.join(tmp, "sidecar_b.json")
    log_a = os.path.join(tmp, "instance_a.log")
    log_b = os.path.join(tmp, "instance_b.log")

    print(f"[t4] tmp dir: {tmp}")
    proc_a, logh_a = start_instance(PORT_A, WS_A, env_extra, log_a, sidecar_a)
    tools_a = wait_ready(proc_a, PORT_A)
    print(f"[t4] instance A (mcp {PORT_A}) ready; tools={tools_a}")
    time.sleep(2.0)  # let A's prewarm finish its election before B joins
    proc_b, logh_b = start_instance(PORT_B, WS_B, env_extra, log_b, sidecar_b)
    tools_b = wait_ready(proc_b, PORT_B)
    print(f"[t4] instance B (mcp {PORT_B}) ready; tools={tools_b}")

    results = {"tools_a": tools_a, "tools_b": tools_b}
    try:
        # one-shot recognition on both instances — the judged surface
        result_a = mcp_tool_call(PORT_A, "vop",
                                 {"action": "recognize_by_photo",
                                  "image_path": image_path}, 3)
        result_b = mcp_tool_call(PORT_B, "vop",
                                 {"action": "recognize_by_photo",
                                  "image_path": image_path}, 3)
        objs_a = result_a.get("objects", [])
        objs_b = result_b.get("objects", [])
        print(f"[t4] A objects: {json.dumps(objs_a)}")
        print(f"[t4] B objects: {json.dumps(objs_b)}")
        assert objs_a, f"instance A returned no objects: {result_a}"
        assert objs_a == objs_b, "leader and follower objects differ"
        assert len(objs_a) == 2, f"expected 2 fake detections, got {len(objs_a)}"
        assert [o["name"] for o in objs_a] == [names[1], names[3]], objs_a
        assert [o["confidence"] for o in objs_a] == [0.91, 0.55], objs_a
        for obj in objs_a:
            px, py = obj["position"]
            assert -1.0 <= px <= 1.0 and -1.0 <= py <= 1.0, obj
            assert len(obj["bbox"]) == 4, obj
            assert isinstance(obj.get("color"), dict), obj
        results["objects"] = objs_a
        results["objects_identical_across_roles"] = True

        # extra follower frames for stability
        for rid in (4, 5, 6):
            extra = mcp_tool_call(PORT_B, "vop",
                                  {"action": "recognize_by_photo",
                                   "image_path": image_path,
                                   "confidence": 0.3}, rid)
            assert extra.get("objects") == objs_a, extra
        results["follower_repeat_frames"] = 3

        # vocabulary surface
        for port in (PORT_A, PORT_B):
            listing = mcp_tool_call(port, "vop",
                                    {"action": "list_recognizable_objects"}, 7)
            flat = listing.get("objects") or listing.get("classes") or []
            assert len(flat) == N_CLASSES, (port, len(flat))
        info_a = mcp_tool_call(PORT_A, "vop", {"action": "info"}, 8)
        info_b = mcp_tool_call(PORT_B, "vop", {"action": "info"}, 8)
        results["info_a_state"] = info_a.get("state")
        results["info_b_state"] = info_b.get("state")
        print(f"[t4] info A state={info_a.get('state')}, "
              f"B state={info_b.get('state')}")
        assert str(info_a.get("state")) in ("running", "ready", "idle", "ok")
        assert str(info_b.get("state")) in ("running", "ready", "idle", "ok")

        time.sleep(1.0)  # let the sidecars settle
        side_a = read_sidecar(sidecar_a)
        side_b = read_sidecar(sidecar_b)
        results["sidecar_a"] = side_a
        results["sidecar_b"] = side_b
        print(f"[t4] sidecar A: {side_a}")
        print(f"[t4] sidecar B: {side_b}")
        assert side_a.get("role") == "leader", side_a
        assert side_b.get("role") == "follower", side_b
        assert side_a.get("sessions") == 1, side_a
        assert side_b.get("sessions") == 0, side_b
        results["one_engine_boxwide"] = True

        rc_a = stop_instance(proc_a, logh_a, "A")
        rc_b = stop_instance(proc_b, logh_b, "B")
        results["exit_codes"] = {"a": rc_a, "b": rc_b}
        results["logs"] = {"a": log_a, "b": log_b}
        results["status"] = "PASS"
        print("[t4] T4 OFFLINE SERVICE TEST PASSED")
    except Exception as exc:  # noqa: BLE001 — report and still stop children
        results["status"] = "FAIL"
        results["failure"] = repr(exc)
        print(f"[t4] T4 OFFLINE SERVICE TEST FAILED: {exc!r}")
        stop_instance(proc_b, logh_b, "B")
        stop_instance(proc_a, logh_a, "A")

    with open(os.path.join(tmp, "t4_result.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    results["result_file"] = os.path.join(tmp, "t4_result.json")
    print(f"[t4] result file: {results['result_file']}")
    return 0 if results["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
