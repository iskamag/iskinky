#!/usr/bin/env python3
"""`tools.mi.gpuq`: the lock record's lifecycle, staleness, and exit-code passthrough."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import gpuq  # noqa: E402


class GpuqTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.lock = self.dir / "lock"
        self.lock.write_text("")
        os.environ["GPUQ_STATE"] = str(self.dir / "q")

    def tearDown(self):
        os.environ.pop("GPUQ_STATE", None)

    def test_exit_code_passes_and_the_record_is_removed(self):
        rc = gpuq.run([sys.executable, "-c", "import sys; sys.exit(7)"], eta=60, note="unit",
                      lock=str(self.lock))
        self.assertEqual(rc, 7)
        self.assertEqual(gpuq.records(), [])

    def test_a_read_only_lock_file_still_flocks(self):
        import stat
        self.lock.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)   # root-owned 0444, like /w
        rc = gpuq.run([sys.executable, "-c", "pass"], eta=10, note="ro", lock=str(self.lock))
        self.assertEqual(rc, 0)

    def test_a_dead_pid_record_is_pruned(self):
        gpuq.publish(999_999, owner="ghost", cmd="x", eta=1, note="", state="running")
        self.assertEqual(gpuq.records(), [])
        self.assertEqual(list((self.dir / "q").glob("*.json")), [])

    def test_jobs_serialize_on_the_same_flock(self):
        env = {**os.environ, "GPUQ_STATE": str(self.dir / "q")}
        argv = [sys.executable, "-m", "tools.mi.gpuq", "run", "--lock", str(self.lock), "--eta", "5",
                "--", sys.executable, "-c", "import time; time.sleep(0.3)"]
        import time
        t0 = time.time()
        procs = [subprocess.Popen(argv, env=env, cwd=str(REPO)) for _ in range(2)]
        self.assertEqual([p.wait() for p in procs], [0, 0])
        self.assertGreater(time.time() - t0, 0.55)     # 2 x 0.3s cannot overlap

    def test_status_names_the_running_job(self):
        env = {**os.environ, "GPUQ_STATE": str(self.dir / "q")}
        p = subprocess.Popen([sys.executable, "-m", "tools.mi.gpuq", "run", "--lock", str(self.lock),
                              "--eta", "5", "--note", "unit-job", "--",
                              sys.executable, "-c", "import time; time.sleep(0.6)"],
                             env=env, cwd=str(REPO))
        try:
            import time
            for _ in range(40):                        # wait until it holds the lock
                if any("unit-job" in str(r) for r in gpuq.records()):
                    break
                time.sleep(0.05)
            self.assertTrue(any(r.get("note") == "unit-job" for r in gpuq.records()))
        finally:
            p.wait()


if __name__ == "__main__":
    unittest.main()


class DeadlockTest(unittest.TestCase):
    def test_a_tool_that_locks_itself_is_deferred(self):
        self.assertTrue(gpuq.takes_lock(["python3", "-m", "tools.mi.arm", "run"]))
        self.assertTrue(gpuq.takes_lock(["/w/erisinky/target/release/inkling", "probe"]))
        self.assertFalse(gpuq.takes_lock(["python3", "-m", "tools.mi.sauce", "--out", "x.md"]))

    def test_deferred_run_does_not_hold_the_lock(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "lock"
            lock.write_text("")
            # a deferred job runs while another process holds the lock
            import fcntl
            with open(lock, "r") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                rc = gpuq.run([sys.executable, "-c", "pass"], eta=1, note="defer",
                              lock=str(lock), hold=False)
                self.assertEqual(rc, 0)


class NestedLockTest(unittest.TestCase):
    def test_a_held_job_tells_the_inner_tool_not_to_lock_again(self):
        """Otherwise `arm` (which runs `docker exec flock`) deadlocks against the wrapper."""
        import os
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "lock"
            lock.write_text("")
            os.environ["GPUQ_STATE"] = str(Path(d) / "q")
            seen: dict = {}

            def fake_call(argv, env=None, **kw):
                seen["env"] = env
                return 0

            import subprocess
            real = subprocess.call
            subprocess.call = fake_call
            try:
                gpuq.run([sys.executable, "-c", "pass"], eta=1, note="n", lock=str(lock))
            finally:
                subprocess.call = real
                os.environ.pop("GPUQ_STATE", None)
            self.assertEqual(seen["env"]["MI_LOCK_HELD"], "1")

    def test_the_serve_harness_drops_its_own_flock_when_one_is_held(self):
        from tools.mi.eval_harness import LocalServe
        import os
        srv = LocalServe()
        self.assertIn("flock", srv._exec_prefix())
        os.environ["MI_LOCK_HELD"] = "1"
        try:
            self.assertNotIn("flock", srv._exec_prefix())
        finally:
            os.environ.pop("MI_LOCK_HELD", None)
