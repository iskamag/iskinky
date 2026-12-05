#!/usr/bin/env python3
"""`tools.mi.gpuq`: the queue (it holds the lock for any command and tells the tools inside), the
lock record's lifecycle, staleness, and exit-code passthrough."""
from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import tempfile
import time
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
            for _ in range(40):                        # wait until it holds the lock
                if any("unit-job" in str(r) for r in gpuq.records()):
                    break
                time.sleep(0.05)
            rec = next(r for r in gpuq.records() if r.get("note") == "unit-job")
            self.assertTrue(rec["holds_lock"], "the running record says the job holds the lock")
        finally:
            p.wait()


class QueueTest(unittest.TestCase):
    """`run` is the queue: it holds the lock for any command, and tells the command so.

    The command's name must not matter. `run` used to guess whether a tool locks the GPU from
    its command line and publish only for those; a wrapper script (`bash -c`, a `.sh`, make) hid
    the tool's name, `run` held the lock, and the tool's own `flock` waited on it forever."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.lock = self.dir / "lock"
        self.lock.write_text("")
        os.environ["GPUQ_STATE"] = str(self.dir / "q")

    def tearDown(self):
        os.environ.pop("GPUQ_STATE", None)
        os.environ.pop("MI_LOCK_HELD", None)

    def test_any_command_runs_under_the_held_lock_with_the_variable_set(self):
        code = ("import fcntl, os, sys\n"
                "f = open(sys.argv[1], 'r')\n"
                "try:\n"
                "    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "except BlockingIOError:\n"
                "    held = True\n"
                "else:\n"
                "    fcntl.flock(f, fcntl.LOCK_UN)\n"
                "    held = False\n"
                "sys.exit(0 if held and os.environ.get('MI_LOCK_HELD') == '1' else 3)\n")
        rc = gpuq.run([sys.executable, "-c", code, str(self.lock)], eta=1, note="inkdev.sh in a script",
                      lock=str(self.lock))
        self.assertEqual(rc, 0, "the lock must be held and MI_LOCK_HELD set for the command")

    def test_a_tool_that_locks_itself_does_not_wait_on_its_wrapper(self):
        # what tools/inkdev.sh and tools/mi/{kls,circuits,eval_harness} do: take the lock unless a
        # wrapper holds it for them
        tool = self.dir / "tool.py"
        tool.write_text(
            "import fcntl, os, sys\n"
            "if not os.environ.get('MI_LOCK_HELD'):\n"
            "    fcntl.flock(open(sys.argv[1], 'r'), fcntl.LOCK_EX)\n")
        rc = gpuq.run([sys.executable, str(tool), str(self.lock)], eta=1, note="wrapped",
                      lock=str(self.lock), hold=None)
        self.assertEqual(rc, 0)

    def test_a_deferred_run_publishes_only(self):
        with open(self.lock, "r") as f:
            fcntl.flock(f, fcntl.LOCK_EX)          # someone else holds it
            rc = gpuq.run([sys.executable, "-c", "pass"], eta=1, note="defer",
                          lock=str(self.lock), hold=False)
            self.assertEqual(rc, 0, "a deferred run must not wait for the lock")

    def test_a_bare_flock_waiting_on_the_wrapper_is_named(self):
        lines = ["  holder 10 00:03 flock /w/.inkling-gpu.lock cargo test",
                 "  work 12 00:03 /w/erisinky/target/release/inkling bench",
                 "  waiter 20 00:07 flock /w/.inkling-gpu.lock inkling run"]
        real = gpuq._lock_openers
        gpuq._lock_openers = lambda: lines
        try:
            self.assertEqual(gpuq._waiter_on_container_lock(),
                             "flock /w/.inkling-gpu.lock inkling run")
        finally:
            gpuq._lock_openers = real


class NestedLockTest(unittest.TestCase):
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

    def test_the_run_driver_takes_no_lock_of_its_own_under_a_wrapper(self):
        import os
        from tools.mi import circuits
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "lock"
            lock.write_text("")
            with open(lock, "r") as f:
                fcntl.flock(f, fcntl.LOCK_EX)          # the wrapper holds it
                os.environ["MI_LOCK_HELD"] = "1"
                try:
                    with circuits.gpu_lock(lock):       # must not block on the wrapper
                        pass
                finally:
                    os.environ.pop("MI_LOCK_HELD", None)


if __name__ == "__main__":
    unittest.main()
