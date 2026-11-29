"""Unit tests for perception/plugins/tts_shared.py."""

import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional

_PERCEPTION_DIR = Path(__file__).resolve().parents[1]
if str(_PERCEPTION_DIR) not in sys.path:
    sys.path.insert(0, str(_PERCEPTION_DIR))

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


if __name__ == "__main__":
    unittest.main()
