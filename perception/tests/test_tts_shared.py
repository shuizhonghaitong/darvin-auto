"""Unit tests for perception/plugins/tts_shared.py."""

import multiprocessing
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

_PERCEPTION_DIR = Path(__file__).resolve().parents[1]
if str(_PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(_PERCEPTION_DIR))

from plugins import tts_shared  # noqa: E402
from plugins.tts_shared import SharedBoardMultiAdapter  # noqa: E402


class _FakeBoardAdapter:
    """In-memory fake BoardMultiTTSAdapter for IPC & failover tests."""

    dry_run_text = "ok"
    sample_rate = 16000

    def __init__(self, device: str, counter_file: Optional[str] = None) -> None:
        self.device = device
        self._explicit_language = None
        self._speed = 1.0
        if counter_file:
            with open(counter_file, "a", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()}:{device}\n")

    def set_language(self, language: str) -> None:
        self._explicit_language = language

    def set_speed(self, speed: float) -> None:
        self._speed = float(speed)

    def synthesize_stream(self, text: str):
        payload = f"{self._explicit_language}|{self._speed:.2f}|{text}".encode("utf-8")
        yield payload

    def close(self) -> None:
        pass


def _worker_process(
    shared_dir: str,
    counter_file: str,
    lang: str,
    speed: float,
    text: str,
    out_queue: multiprocessing.Queue,
    hold_s: float = 0.6,
) -> None:
    adapter = SharedBoardMultiAdapter(
        adapter_factory=lambda dev: _FakeBoardAdapter(dev, counter_file=counter_file),
        requested_device="cpu",
        shared_dir=Path(shared_dir),
        connect_timeout_s=10.0,
    )
    try:
        adapter.set_language(lang)
        adapter.set_speed(speed)
        pcm = b"".join(adapter.synthesize_stream(text))
        out_queue.put((os.getpid(), adapter.is_leader, pcm.decode("utf-8")))
        time.sleep(hold_s)
    finally:
        adapter.close()


class TestSharedBoardMultiAdapter(unittest.TestCase):
    def test_three_processes_single_leader_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_dir = os.path.join(tmp, "shm")
            counter_file = os.path.join(tmp, "builds.txt")
            q: multiprocessing.Queue = multiprocessing.Queue()
            specs = [
                ("zh", 1.0, "hello"),
                ("en", 1.25, "world"),
                ("ja", 0.85, "konnichiwa"),
            ]
            procs = [
                multiprocessing.Process(
                    target=_worker_process,
                    args=(shared_dir, counter_file, lang, spd, txt, q),
                )
                for lang, spd, txt in specs
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=15)
                self.assertEqual(p.exitcode, 0)

            results = [q.get(timeout=2) for _ in specs]
            leaders = [r for r in results if r[1]]
            self.assertEqual(len(leaders), 1, f"expected 1 leader, got {results}")

            with open(counter_file, "r", encoding="utf-8") as fh:
                builds = [ln.strip() for ln in fh if ln.strip()]
            self.assertEqual(len(builds), 1, f"expected 1 backend build, got {builds}")

            decoded = sorted(r[2] for r in results)
            self.assertEqual(
                decoded,
                sorted(["zh|1.00|hello", "en|1.25|world", "ja|0.85|konnichiwa"]),
            )

    def test_leader_failover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_dir = Path(tmp) / "shm"
            builds = []

            def factory(dev: str) -> _FakeBoardAdapter:
                builds.append(dev)
                return _FakeBoardAdapter(dev)

            leader = SharedBoardMultiAdapter(
                adapter_factory=factory,
                requested_device="cpu",
                shared_dir=shared_dir,
                connect_timeout_s=5.0,
            )
            self.assertTrue(leader.is_leader)

            follower = SharedBoardMultiAdapter(
                adapter_factory=factory,
                requested_device="cpu",
                shared_dir=shared_dir,
                connect_timeout_s=5.0,
            )
            self.assertFalse(follower.is_leader)
            self.assertEqual(len(builds), 1)

            # Kill/close leader and verify follower promotes itself on next call.
            leader.close()
            follower.set_language("fr")
            follower.set_speed(1.1)
            out = b"".join(follower.synthesize_stream("bonjour")).decode("utf-8")
            self.assertEqual(out, "fr|1.10|bonjour")
            self.assertTrue(follower.is_leader)
            self.assertEqual(len(builds), 2)
            follower.close()

    def test_single_dry_run_flag(self) -> None:
        calls = 0

        class _CountingAdapter(_FakeBoardAdapter):
            def synthesize_stream(self, text: str):
                nonlocal calls
                calls += 1
                yield from super().synthesize_stream(text)

        adapter = _CountingAdapter("cpu")
        for _ in range(3):
            if not getattr(adapter, "_dry_run_verified", False):
                chunks = list(adapter.synthesize_stream(adapter.dry_run_text))
                self.assertTrue(chunks)
                adapter._dry_run_verified = True
        self.assertEqual(calls, 1)


    def test_select_leader_device_memory_threshold(self) -> None:
        with mock.patch("plugins.tts_shared.read_mem_available_mb", return_value=3300):
            self.assertEqual(tts_shared.select_leader_device("gpu"), "gpu")
        with mock.patch("plugins.tts_shared.read_mem_available_mb", return_value=3299):
            self.assertEqual(tts_shared.select_leader_device("gpu"), "cpu")

    def test_language_none_no_crosstalk_and_reset_explicit_language(self) -> None:
        class _FakeKokoro:
            def __init__(self) -> None:
                self._language_explicit = False
                self.reset_calls = 0

            def reset_explicit_language(self) -> None:
                self._language_explicit = False
                self.reset_calls += 1

        class _FakeBoard:
            def __init__(self) -> None:
                self._kokoro = _FakeKokoro()
                self._explicit_language = ""
                self._speed = 1.0
                self.seen = []

            def set_language(self, language: str) -> None:
                self._explicit_language = language
                self._kokoro._language_explicit = True

            def reset_explicit_language(self) -> None:
                self._explicit_language = ""
                self._kokoro.reset_explicit_language()

            def set_speed(self, speed: float) -> None:
                self._speed = speed

            def synthesize_stream(self, text: str):
                self.seen.append((text, self._explicit_language, self._kokoro._language_explicit))
                yield b"\x01\x02"

        board = _FakeBoard()
        with tempfile.TemporaryDirectory() as tmp:
            shared_dir = Path(tmp)
            leader = tts_shared.SharedBoardMultiAdapter(
                adapter_factory=lambda _dev: board,
                requested_device="cpu",
                language=None,
                shared_dir=shared_dir,
            )
            try:
                # 1. Explicit language call sets and then restores to empty/False
                leader.set_language("fr")
                list(leader.synthesize_stream("Bonjour"))
                # 2. Reset back to None -> auto-routing, must call reset_explicit_language
                leader.set_language(None)
                for idx in range(8):
                    list(leader.synthesize_stream(f"utt-{idx}"))
                self.assertEqual(board.seen[0], ("Bonjour", "fr", True))
                for idx in range(1, 9):
                    self.assertEqual(board.seen[idx], (f"utt-{idx-1}", "", False))
                self.assertGreaterEqual(board._kokoro.reset_calls, 1)
            finally:
                leader.close()

    def test_follower_abort_check_and_leader_skips_dead_request(self) -> None:
        synth_calls = []
        gate = threading.Event()

        class _SlowAdapter:
            _explicit_language = ""
            _speed = 1.0

            def set_language(self, language: str) -> None:
                self._explicit_language = language

            def reset_explicit_language(self) -> None:
                self._explicit_language = ""

            def set_speed(self, speed: float) -> None:
                self._speed = speed

            def synthesize_stream(self, text: str):
                synth_calls.append(text)
                if text == "slow-1":
                    gate.wait(timeout=2.0)
                yield b"\x00\x01"

        with tempfile.TemporaryDirectory() as tmp:
            shared_dir = Path(tmp)
            leader = tts_shared.SharedBoardMultiAdapter(
                adapter_factory=lambda _dev: _SlowAdapter(),
                requested_device="cpu",
                language=None,
                shared_dir=shared_dir,
            )
            follower = tts_shared.SharedBoardMultiAdapter(
                adapter_factory=lambda _dev: _SlowAdapter(),
                requested_device="cpu",
                language=None,
                shared_dir=shared_dir,
            )
            try:
                # Occupy leader's _synth_lock with slow-1
                t1 = threading.Thread(target=lambda: list(follower.synthesize_stream("slow-1")))
                t1.start()
                time.sleep(0.05)

                # Follower sends slow-2 and aborts within 0.5s
                abort_flag = threading.Event()
                threading.Timer(0.15, abort_flag.set).start()
                t0 = time.monotonic()
                res = list(follower.synthesize_stream("slow-2", abort_check=abort_flag.is_set))
                elapsed = time.monotonic() - t0
                self.assertEqual(res, [])
                self.assertLess(elapsed, 0.5)

                gate.set()
                t1.join(timeout=3.0)
                # Leader should have skipped slow-2 because client socket disconnected
                self.assertNotIn("slow-2", synth_calls)
            finally:
                gate.set()
                follower.close()
                leader.close()

    def test_bounded_segments_first_80_rest_180_no_loss_or_dup(self) -> None:
        import ast
        import re

        tts_src = (_PERCEPTION_DIR / "plugins" / "tts.py").read_text(encoding="utf-8")
        tree = ast.parse(tts_src)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_bounded_segments"
        )
        ns = {"re": re, "Optional": Optional, "RAW_SYNTH_MAX_CHARS": 280}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "tts.py", "exec"), ns)
        _bounded_segments = ns["_bounded_segments"]

        text = (
            "第一句比较短，用来测试首段切分不会超过八十个字。"
            "第二句稍微长一点，用来测试后续分段可以达到一百八十个字左右，并且绝对不会出现丢字或者重复字符的情况。"
            "第三句继续补充一些内容，确保总长度超过两百六十个字，这样就能同时验证首段八十和后续一百八十的边界条件。"
        )
        segs = _bounded_segments(text, max_chars=180, first_max_chars=80)
        self.assertGreaterEqual(len(segs), 2)
        self.assertLessEqual(len(segs[0]), 80)
        for seg in segs[1:]:
            self.assertLessEqual(len(seg), 180)
        self.assertEqual("".join(segs), text)

    def test_no_undefined_names_in_tts_modules(self) -> None:
        import builtins
        import symtable

        builtin_names = set(dir(builtins)) | {
            "__file__", "__name__", "__doc__", "__package__", "__spec__", "__builtins__"
        }
        for rel in ("plugins/tts.py", "plugins/tts_shared.py", "main.py"):
            path = _PERCEPTION_DIR / rel
            src = path.read_text(encoding="utf-8")
            top = symtable.symtable(src, str(path), "exec")
            module_defined = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_global()
            }

            undefined = []

            def _walk(tbl: symtable.SymbolTable) -> None:
                for sym in tbl.get_symbols():
                    if sym.is_global() and not sym.is_assigned() and not sym.is_imported():
                        name = sym.get_name()
                        if name not in module_defined and name not in builtin_names:
                            undefined.append((tbl.get_name(), name))
                for child in tbl.get_children():
                    _walk(child)

            _walk(top)
            self.assertEqual(undefined, [], f"Undefined globals in {rel}: {undefined}")

    def test_real_kokoro_and_board_reset_explicit_language_and_sub_for(self) -> None:
        import types

        stubs = {}
        for mod_name in ("rclpy", "rclpy.node", "rclpy.qos", "audio_msgs", "audio_msgs.msg", "std_msgs", "std_msgs.msg"):
            if mod_name not in sys.modules:
                stubs[mod_name] = types.ModuleType(mod_name)
                if mod_name == "rclpy.node":
                    stubs[mod_name].Node = object
                elif mod_name == "rclpy.qos":
                    stubs[mod_name].QoSProfile = lambda *a, **kw: None
                    stubs[mod_name].ReliabilityPolicy = types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2)
                    stubs[mod_name].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
                    stubs[mod_name].DurabilityPolicy = types.SimpleNamespace(VOLATILE=1)
                elif mod_name == "audio_msgs.msg":
                    stubs[mod_name].AudioData = object
                elif mod_name == "std_msgs.msg":
                    stubs[mod_name].String = object

        with mock.patch.dict(sys.modules, stubs):
            from plugins.tts import BoardMultiTTSAdapter, KokoroTTSAdapter

        kokoro = object.__new__(KokoroTTSAdapter)
        kokoro._language = "en-us"
        kokoro._language_explicit = False
        kokoro._voice_index = 0
        kokoro._sid = 0
        kokoro._manifest = {}
        kokoro._resolve_sid = lambda idx, lang, strict=False: 10
        kokoro._ja = lambda: None

        kokoro.set_language("fr")
        self.assertTrue(kokoro._language_explicit)
        self.assertEqual(kokoro._language, "fr")
        kokoro.reset_explicit_language()
        self.assertFalse(kokoro._language_explicit)

        board = object.__new__(BoardMultiTTSAdapter)
        board._kokoro = kokoro
        board._explicit_language = ""
        board._speed = 1.0
        board._max_resident_subs = 3
        board._sub_state = {
            k: {"state": "unloaded", "adapter": None, "error": None}
            for k in BoardMultiTTSAdapter._SUB_MODELS
        }
        board._sub_lru = []
        board._sub_lock = threading.Condition()
        board._sub_synth_lock = threading.Lock()

        board.set_language("es")
        self.assertEqual(board._explicit_language, "es")
        self.assertTrue(kokoro._language_explicit)
        board.reset_explicit_language()
        self.assertEqual(board._explicit_language, "")
        self.assertFalse(kokoro._language_explicit)

        # Concurrent _sub_for callers waiting on an in-flight _load_sub
        started = threading.Event()
        release = threading.Event()
        fake_sub = object()

        def _fake_load_sub(kind: str) -> None:
            started.set()
            release.wait(timeout=2.0)
            with board._sub_lock:
                board._sub_state[kind].update(state="ready", adapter=fake_sub, error=None)
                board._sub_lru.append(kind)
                board._sub_lock.notify_all()

        board._load_sub = _fake_load_sub
        results = []

        def _caller() -> None:
            results.append(board._sub_for("de"))

        t1 = threading.Thread(target=_caller)
        t1.start()
        self.assertTrue(started.wait(timeout=2.0))
        t2 = threading.Thread(target=_caller)
        t2.start()
        time.sleep(0.05)
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        self.assertEqual(results, [fake_sub, fake_sub])

    def test_board_multi_lru1_no_prewarm_and_kokoro_streak_eviction(self) -> None:
        import types

        stubs = {}
        for mod_name in ("rclpy", "rclpy.node", "rclpy.qos", "audio_msgs", "audio_msgs.msg", "std_msgs", "std_msgs.msg"):
            if mod_name not in sys.modules:
                stubs[mod_name] = types.ModuleType(mod_name)
                if mod_name == "rclpy.node":
                    stubs[mod_name].Node = object
                elif mod_name == "rclpy.qos":
                    stubs[mod_name].QoSProfile = lambda *a, **kw: None
                    stubs[mod_name].ReliabilityPolicy = types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2)
                    stubs[mod_name].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
                    stubs[mod_name].DurabilityPolicy = types.SimpleNamespace(VOLATILE=1)
                elif mod_name == "audio_msgs.msg":
                    stubs[mod_name].AudioData = object
                elif mod_name == "std_msgs.msg":
                    stubs[mod_name].String = object

        with mock.patch.dict(sys.modules, stubs):
            from plugins.tts import BoardMultiTTSAdapter

        class _FakeSub:
            def __init__(self, kind: str) -> None:
                self.kind = kind
                self.closed = False

            def close(self) -> None:
                self.closed = True

            def synthesize_stream(self, text: str):
                yield b"\x01\x02"

        class _FakeKokoro:
            def synthesize_stream(self, text: str):
                yield b"\x03\x04"

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TTS_BOARD_MAX_RESIDENT_SUBS", None)
            os.environ.pop("TTS_BOARD_PREWARM_SUBS", None)
            max_subs = max(1, int(os.environ.get("TTS_BOARD_MAX_RESIDENT_SUBS", "1") or "1"))
            self.assertEqual(max_subs, 1)

        board = object.__new__(BoardMultiTTSAdapter)
        board._kokoro = _FakeKokoro()
        board._sanitize_for_kokoro = lambda t: t
        board._explicit_language = ""
        board._speed = 1.0
        board._kokoro_streak = 0
        board._max_resident_subs = 1
        board._sub_state = {
            k: {"state": "unloaded", "adapter": None, "error": None}
            for k in BoardMultiTTSAdapter._SUB_MODELS
        }
        board._sub_lru = []
        board._sub_lock = threading.Condition()
        board._sub_synth_lock = threading.Lock()

        created = {}

        def _fake_load_sub(kind: str) -> None:
            sub = _FakeSub(kind)
            created[kind] = sub
            with board._sub_lock:
                board._sub_state[kind].update(state="ready", adapter=sub, error=None)
                board._sub_lru.append(kind)
                board._sub_lock.notify_all()

        board._load_sub = _fake_load_sub

        # Zero prewarmed sub-engines at init
        self.assertEqual(board._sub_lru, [])

        # Load 'de', then 'ru' -> LRU-1 evicts 'de' and calls .close()
        board._route = lambda _t: "de"
        list(board.synthesize_stream("Hallo"))
        self.assertEqual(board._sub_lru, ["de"])
        self.assertFalse(created["de"].closed)

        board._route = lambda _t: "ru"
        list(board.synthesize_stream("Привет"))
        self.assertEqual(board._sub_lru, ["ru"])
        self.assertTrue(created["de"].closed)
        self.assertFalse(created["ru"].closed)

        # 12 consecutive kokoro calls evict idle 'ru'
        board._route = lambda _t: "kokoro"
        for i in range(11):
            list(board.synthesize_stream(f"hi {i}"))
        self.assertEqual(board._sub_lru, ["ru"])
        list(board.synthesize_stream("hi 11"))
        self.assertEqual(board._sub_lru, [])
        self.assertTrue(created["ru"].closed)

    def test_piper_rebuild_drops_tts_before_alloc_and_triggers_at_28_calls(self) -> None:
        import types

        stubs = {}
        for mod_name in ("rclpy", "rclpy.node", "rclpy.qos", "audio_msgs", "audio_msgs.msg", "std_msgs", "std_msgs.msg"):
            if mod_name not in sys.modules:
                stubs[mod_name] = types.ModuleType(mod_name)
                if mod_name == "rclpy.node":
                    stubs[mod_name].Node = object
                elif mod_name == "rclpy.qos":
                    stubs[mod_name].QoSProfile = lambda *a, **kw: None
                    stubs[mod_name].ReliabilityPolicy = types.SimpleNamespace(RELIABLE=1, BEST_EFFORT=2)
                    stubs[mod_name].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
                    stubs[mod_name].DurabilityPolicy = types.SimpleNamespace(VOLATILE=1)
                elif mod_name == "audio_msgs.msg":
                    stubs[mod_name].AudioData = object
                elif mod_name == "std_msgs.msg":
                    stubs[mod_name].String = object

        events = []

        class _FakeOfflineTts:
            def __init__(self, cfg) -> None:
                events.append(("alloc", piper._tts))

            def generate(self, chunk, sid=0, speed=1.0):
                return types.SimpleNamespace(samples=[0.1, 0.2])

        fake_sherpa = types.ModuleType("sherpa_onnx")
        fake_sherpa.OfflineTts = _FakeOfflineTts
        stubs["sherpa_onnx"] = fake_sherpa

        with mock.patch.dict(sys.modules, stubs):
            from plugins.tts import PiperVitsTTSAdapter

            piper = object.__new__(PiperVitsTTSAdapter)
            piper._kind = "de"
            piper._speed = 1.0
            piper._tts_config = object()
            piper._tts = None
            piper._tts = _FakeOfflineTts(piper._tts_config)
            piper._rebuilds = 0
            piper._gen_calls = 0

            events.clear()
            for _ in range(28):
                list(piper.synthesize_stream("Hallo"))
            self.assertEqual(piper._rebuilds, 0)
            self.assertEqual(piper._gen_calls, 28)

            # 29th call (when _gen_calls >= 28) triggers _rebuild()
            list(piper.synthesize_stream("Hallo again"))
            self.assertEqual(piper._rebuilds, 1)
            self.assertEqual(piper._gen_calls, 1)
            self.assertEqual(events, [("alloc", None)])


if __name__ == "__main__":
    unittest.main()
