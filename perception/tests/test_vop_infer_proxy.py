#!/usr/bin/env python3
"""x86 test for plugins/vop_infer_proxy.py with a fake engine (no GPU/TRT).

Run:  python3 perception/tests/test_vop_infer_proxy.py
Exit 0 on success. Exercises, in one process: leader election, follower
attach, byte-identical raw rows across roles, decode_detections compatibility,
leader-death re-election, and VOP_PROXY=0 local mode; then in two real
processes that exactly one session is constructed box-wide.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

VOCAB = [f"class{i}" for i in range(220)]
SESSIONS = {"count": 0}


def _fake_rows():
    rows = np.zeros((1, 8, 38), dtype=np.float32)
    rows[0, 0, 0:6] = [100, 50, 300, 400, 0.91, 1]
    rows[0, 1, 0:6] = [200, 100, 500, 500, 0.55, 3]
    return rows


class FakeEngine:
    input_dtype = np.float32

    def infer(self, blob):
        return _fake_rows()


class FakeSession:
    def __init__(self, engine_path, **kwargs):
        SESSIONS["count"] += 1
        self._engine = FakeEngine()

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


def install_fake():
    import plugins.vision_runtime as vr
    vr.VisionEngineSession = FakeSession
    return vr


def make_frame():
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


def main():
    import plugins.vision_runtime as vr
    install_fake()
    from plugins.vision_runtime import decode_detections, LetterboxMeta
    from plugins.vop_infer_proxy import SharedInference

    tmp = tempfile.mkdtemp(prefix="vop-proxy-test-")
    os.environ["VOP_PROXY_SHM_DIR"] = tmp
    os.environ["VOP_PROXY_WAIT_S"] = "8"

    factory = lambda: FakeSession("fake.engine")  # noqa: E731
    frame = make_frame()

    # 1) first instance becomes leader, second attaches as follower
    leader = SharedInference(factory, VOCAB, key="testkey")
    follower = SharedInference(factory, VOCAB, key="testkey")
    assert leader.role() == "leader", leader.role()
    assert follower.role() == "follower", follower.role()
    assert SESSIONS["count"] == 1, SESSIONS["count"]

    rows_l, meta_l = leader.infer(frame)
    rows_f, meta_f = follower.infer(frame)
    assert np.array_equal(rows_l, rows_f), "rows differ across roles"
    assert (meta_l.scale == meta_f.scale and meta_l.pad_x == meta_f.pad_x
            and meta_l.pad_y == meta_f.pad_y
            and (meta_l.orig_w, meta_l.orig_h) == (meta_f.orig_w, meta_f.orig_h))

    boxes_l, scores_l, cls_l = decode_detections([rows_l], meta_l, 0.3)
    boxes_f, scores_f, cls_f = decode_detections([rows_f], meta_f, 0.3)
    assert np.allclose(boxes_l, boxes_f) and np.allclose(scores_l, scores_f)
    assert (cls_l == cls_f).all()
    assert len(boxes_l) == 2, f"expected 2 decoded boxes, got {len(boxes_l)}"

    # 2) follower decodes its own frame geometry (meta from the response)
    big = np.repeat(frame, 2, axis=0)
    rows_big, meta_big = follower.infer(big)
    assert meta_big.orig_h == 960 and meta_big.orig_w == 640

    # 3) leader dies: follower must re-elect itself on the next frame
    leader.close()
    rows_after, meta_after = follower.infer(frame)
    assert follower.role() == "leader", follower.role()
    assert SESSIONS["count"] == 2
    assert np.array_equal(rows_after, rows_l)

    # 4) a new instance now attaches to the re-elected leader
    third = SharedInference(factory, VOCAB, key="testkey")
    assert third.role() == "follower", third.role()
    assert SESSIONS["count"] == 2
    third.close()

    # 5) VOP_PROXY=0 -> pure local, no sockets
    os.environ["VOP_PROXY"] = "0"
    lone = SharedInference(factory, VOCAB, key="testkey2")
    assert lone.role() == "local" and lone._local is not None
    rows_lone, _ = lone.infer(frame)
    assert np.array_equal(rows_lone, rows_l)
    lone.close()
    os.environ["VOP_PROXY"] = "1"
    follower.close()


def _child(index, ready_pipe, result_queue):
    os.environ["VOP_PROXY_WAIT_S"] = "20"
    install_fake()
    from plugins.vop_infer_proxy import SharedInference
    session = SharedInference(lambda: FakeSession("fake.engine"), VOCAB, key="mpkey")
    frame = make_frame()
    rows, meta = session.infer(frame)
    result_queue.put({
        "index": index,
        "role": session.role(),
        "rows_sum": float(np.sum(rows)),
        "meta": (meta.scale, meta.pad_x, meta.pad_y, meta.orig_w, meta.orig_h),
        "sessions": SESSIONS["count"],
    })
    ready_pipe.send("done")
    import time
    time.sleep(5)  # keep the process alive so the other child sees a live box
    session.close()


if __name__ == "__main__":
    import multiprocessing as mp
    main()
    print("single-process phase OK")

    ctx = mp.get_context("spawn")
    tmp = tempfile.mkdtemp(prefix="vop-proxy-mp-")
    os.environ["VOP_PROXY_SHM_DIR"] = tmp
    result_queue = ctx.Queue()
    a_ready, a_pipe = ctx.Pipe()
    b_ready, b_pipe = ctx.Pipe()
    proc_a = ctx.Process(target=_child, args=(0, a_pipe, result_queue))
    proc_a.start()
    proc_b = ctx.Process(target=_child, args=(1, b_pipe, result_queue))
    proc_b.start()
    ra = result_queue.get(timeout=120)
    rb = result_queue.get(timeout=120)
    a_ready.recv(); b_ready.recv()
    proc_a.terminate(); proc_b.terminate()
    roles = {ra["role"], rb["role"]}
    assert roles == {"leader", "follower"}, roles
    assert ra["rows_sum"] == rb["rows_sum"]
    assert ra["meta"] == rb["meta"]
    leader_side = ra if ra["role"] == "leader" else rb
    follower_side = rb if ra["role"] == "leader" else ra
    assert leader_side["sessions"] == 1
    assert follower_side["sessions"] == 0, "follower must not construct a session"
    print("two-process phase OK: exactly one engine box-wide")
    print("ALL PROXY TESTS PASSED")
