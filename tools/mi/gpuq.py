#!/usr/bin/env python3
"""The GPU lock, with a sign on the door: a queue with one line of protocol.

`flock /w/.inkling-gpu.lock` is exclusive but silent: a waiter cannot tell whether the holder
finishes in twenty seconds or twenty minutes, and because `flock` hands the lock to whoever asks
next (not the longest waiter), short jobs from two agents can starve each other. This wrapper
takes the *same* lock -- so it stays compatible with every tool that calls `flock` directly --
for the whole command, and publishes a one-line record while it holds it:

    owner, command, started, eta, note

`status` shows who has the lock open inside the container (holders, and a bare `flock` that is
still waiting) plus the published records, so waiting becomes a decision instead of a poll.

The command runs with `MI_LOCK_HELD=1`, and every tool in this repository that would take the
lock itself honours it: `tools/inkdev.sh`, `tools/mi/{kls,circuits,eval_harness}` skip their own
`flock`. So a job can be wrapped any way you like (`bash -c`, a shell script, make) and the tool
inside never waits on the wrapper that holds the lock for it. That is how `run` must work: it
used to guess from the command line whether the tool locks, and a wrapper script hid the tool's
name, so the wrapper held the lock and the tool waited on it forever.

A command that locks through a raw `flock` of its own, or one that must run beside the holder
(the client of a server the holder started), takes `--defer-lock`: `run` then publishes the
record only. If `run` holds the lock and a bare `flock` sits waiting on it, it says so after a
while: that is a self-deadlock, not a queue.

Records live in `.gpuq/` at the workspace root (outside the repo, shared by every worktree), and
a stale record whose pid is gone is ignored.

    python3 -m tools.mi.gpuq run --eta 600 --note "kv suites" -- tools/inkdev.sh test kv_native --paged
    python3 -m tools.mi.gpuq run --eta 600 --note "row16 ladder 3/5" -- python3 -m tools.mi.arm ...
    python3 -m tools.mi.gpuq status
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
STATE = REPO.parent / ".gpuq"          # workspace root: shared by every checkout and worktree
LOCK_CONTAINER = "/w/.inkling-gpu.lock"


def _state_dir() -> Path:
    d = Path(os.environ.get("GPUQ_STATE", STATE))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _record_path(pid: int) -> Path:
    return _state_dir() / f"{pid}.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def publish(pid: int, **fields) -> None:
    fields.update({"pid": pid, "host": socket.gethostname(), "ts": round(time.time(), 1)})
    path = _record_path(pid)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(fields) + "\n")
    tmp.replace(path)


def records() -> list[dict]:
    out = []
    for p in sorted(_state_dir().glob("*.json")):
        try:
            rec = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not _alive(int(rec.get("pid", 0))):
            p.unlink(missing_ok=True)      # a job that died without cleaning up
            continue
        out.append(rec)
    return out


# every process inside the container that has the lock file open, with what it is: a holder has
# work running under it (or is not a `flock` at all), a waiter is a bare `flock` without a child
_OPENERS = r"""for p in /proc/[0-9]*; do
  if ls -l $p/fd 2>/dev/null | grep -q 'inkling-gpu.lock'; then
    pid=${p#/proc/}
    cmd=$(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-150)
    kids=$(ps -o pid= --ppid "$pid" 2>/dev/null | wc -l)
    et=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
    state=holder
    case "$cmd" in flock*) [ "$kids" -eq 0 ] && state=waiter ;; esac
    echo "  $state $pid $et $cmd"
  fi
done"""


def _lock_openers() -> list[str]:
    """`state pid etime cmd` lines for the container processes with the lock file open."""
    import subprocess
    try:
        out = subprocess.run(["docker", "exec", "ink", "bash", "-c", _OPENERS],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [l for l in out.splitlines() if l.strip()]


def _holder() -> str:
    """Who holds the lock inside the container, who waits for it, and what runs under the holder."""
    import subprocess
    lines = _lock_openers()
    try:
        ps = subprocess.run(["docker", "exec", "ink", "ps", "-eo", "pid,etime,args"],
                            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"(cannot read the container process table: {e})"
    lines += ["  work " + l[:150] for l in ps.splitlines()
              if ("inkling " in l or "/cargo " in l or "gemmtest/" in l) and "defunct" not in l]
    return "\n".join(lines) or "  (nothing has the lock open: it is free)"


def status() -> int:
    print("lock (container):")
    print(_holder())
    recs = records()
    if not recs:
        print("published records: none")
        return 0
    print("published records:")
    now = time.time()
    for r in recs:
        age = now - float(r.get("ts", now))
        left = float(r.get("eta", 0)) - age if r.get("eta") else None
        print(f"  pid {r['pid']}  owner {r.get('owner','?')}  {age:6.0f}s in"
              + (f", ~{left:.0f}s left" if left is not None else "")
              + f"  {r.get('note','')}")
        print(f"    cmd: {r.get('cmd','')[:150]}")
    return 0


# the container's lock: a bare `flock` on it with nothing running under it is a waiter
_WAITER_AFTER_S = 20.0
_WAITER_EVERY_S = 10.0


def _waiter_on_container_lock() -> str:
    """The command line of a bare `flock /w/.inkling-gpu.lock` inside the container that has no child
    (so it is still waiting), or ''. Only the container's own lock is looked at: a `--lock` path
    of the caller's (tests, another box) has no container to ask."""
    for line in _lock_openers():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "waiter":
            return " ".join(parts[3:])
    return ""


def run(argv: Sequence[str], *, eta: float | None, note: str, lock: str | None = None,
        hold: bool | None = None) -> int:
    """Hold the lock for `argv` (unless `hold` is False), publish the record, run it with
    `MI_LOCK_HELD=1`, and return its exit code."""
    import subprocess
    pid = os.getpid()
    owner = os.environ.get("GPUQ_OWNER") or os.environ.get("USER") or "?"
    cmd = " ".join(argv)
    started = time.time()
    hold = True if hold is None else hold
    path = Path(lock) if lock else Path(REPO.parent) / LOCK_CONTAINER.removeprefix("/w/").lstrip("/")
    publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="waiting", started=started,
            holds_lock=hold)
    if not hold:
        publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="running", started=started,
                holds_lock=False)
        try:
            return subprocess.call(list(argv))
        finally:
            _record_path(pid).unlink(missing_ok=True)
    with open(path, "r") as f:                       # read-only is enough to flock, and the file is root's
        fcntl.flock(f, fcntl.LOCK_EX)
        publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="running", started=time.time(),
                holds_lock=True)
        env = dict(os.environ, MI_LOCK_HELD="1")   # the tools inside must not re-take it
        child = subprocess.Popen(list(argv), env=env)
        warned = False
        while child.poll() is None:
            time.sleep(1.0)
            waited = time.time() - started
            if lock is None and not warned and waited >= _WAITER_AFTER_S \
                    and int(waited) % int(_WAITER_EVERY_S) == 0:
                waiter = _waiter_on_container_lock()
                if waiter:
                    print(f"[gpuq] a `flock` has been waiting on the lock this job holds: {waiter}\n"
                          f"[gpuq]   the command is deadlocking against its wrapper. Give it --defer-lock "
                          f"if it must take the lock itself, or make it honour MI_LOCK_HELD.",
                          file=sys.stderr, flush=True)
                    warned = True
        try:
            _record_path(pid).unlink()
        except OSError:
            pass
        fcntl.flock(f, fcntl.LOCK_UN)
        return child.returncode


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.gpuq", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="take the GPU lock, publishing who/eta, then run a command")
    r.add_argument("--eta", type=float, help="expected seconds, so a waiter can decide to return later")
    r.add_argument("--note", default="", help="what the job is, one line")
    r.add_argument("--lock", help="lock path (default: the workspace's .inkling-gpu.lock)")
    r.add_argument("--hold-lock", dest="hold", action="store_true", default=None,
                   help="hold the lock for the whole command (the default)")
    r.add_argument("--defer-lock", dest="hold", action="store_false",
                   help="publish only: the command takes the lock itself through a raw `flock`, "
                        "or runs beside the holder")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    sub.add_parser("status", help="who holds the lock and what is queued")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        return status()
    cmd = list(a.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]                     # the run's own separator; nested `--` belong to the command
    if not cmd:
        ap.error("run needs a command after --")
    return run(cmd, eta=a.eta, note=a.note, lock=a.lock, hold=a.hold)


if __name__ == "__main__":
    sys.exit(_cli())
