#!/usr/bin/env python3
"""The GPU lock, with a sign on the door.

`flock /w/.inkling-gpu.lock` is exclusive but silent: a waiter cannot tell whether the holder
finishes in twenty seconds or twenty minutes, and because `flock` hands the lock to whoever asks
next (not the longest waiter), short jobs from two agents can starve each other. This wrapper
takes the *same* lock -- so it stays compatible with every tool that calls `flock` directly --
and publishes a one-line record while it holds it:

    owner, command, started, eta, note, progress

`status` shows the holder (from the lock's own file plus the container's process table) and any
published records, so waiting becomes a decision instead of a poll.

The wrapped command may take the lock itself (`tools.mi.arm` and friends run `docker exec ink
flock <lock> ...`). Holding it here as well deadlocks the job against itself, which is why
`run` *defers* -- publishes the record but takes nothing -- whenever the command is one of those
tools, and holds the lock itself otherwise. Records live in
`.gpuq/` at the workspace root (outside the repo, shared by every worktree), and a stale record
whose pid is gone is ignored.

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


def _holder() -> str:
    """Who holds the lock inside the container, and for how long (from the process table)."""
    import subprocess
    try:
        ps = subprocess.run(["docker", "exec", "ink", "ps", "-eo", "pid,etime,args"],
                            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"(cannot read the container process table: {e})"
    lines = [l for l in ps.splitlines() if "inkling " in l and "defunct" not in l]
    return "\n".join("  " + l[:160] for l in lines) or "  (no inkling process; the lock is free or held by a waiter)"


def status() -> int:
    print("lock holder (container):")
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


LOCKING_TOOLS = ("tools.mi.arm", "tools.mi.kls", "tools.mi.eval_harness", "tools.mi.circuits",
                 "tools.mi.influence", "tools.mi.diversity", "tools.mi.heads", "inkdev.sh",
                 "inkling")


def takes_lock(argv: Sequence[str]) -> bool:
    """True when the command locks the GPU itself: holding it here would deadlock it."""
    line = " ".join(argv)
    return any(tool in line for tool in LOCKING_TOOLS)


def run(argv: Sequence[str], *, eta: float | None, note: str, lock: str | None = None,
        hold: bool | None = None) -> int:
    import subprocess
    pid = os.getpid()
    owner = os.environ.get("GPUQ_OWNER") or os.environ.get("USER") or "?"
    cmd = " ".join(argv)
    started = time.time()
    hold = (not takes_lock(argv)) if hold is None else hold
    publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="waiting", started=started,
            holds_lock=hold)
    if not hold:
        publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="running", started=started,
                holds_lock=False)
        try:
            return subprocess.call(list(argv))
        finally:
            _record_path(pid).unlink(missing_ok=True)
    path = Path(lock) if lock else Path(REPO.parent) / LOCK_CONTAINER.removeprefix("/w/").lstrip("/")
    with open(path, "r") as f:                       # read-only is enough to flock, and the file is root's
        fcntl.flock(f, fcntl.LOCK_EX)
        publish(pid, owner=owner, cmd=cmd, eta=eta, note=note, state="running", started=time.time())
        env = dict(os.environ, MI_LOCK_HELD="1")   # the inner `docker flock` must not re-take it
        try:
            return subprocess.call(list(argv), env=env)
        finally:
            try:
                _record_path(pid).unlink()
            except OSError:
                pass
            fcntl.flock(f, fcntl.LOCK_UN)


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.gpuq", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="take the GPU lock, publishing who/eta, then run a command")
    r.add_argument("--eta", type=float, help="expected seconds, so a waiter can decide to return later")
    r.add_argument("--note", default="", help="what the job is, one line")
    r.add_argument("--lock", help="lock path (default: the workspace's .inkling-gpu.lock)")
    r.add_argument("--hold-lock", dest="hold", action="store_true", default=None,
                   help="hold the lock even for a tool that locks itself (deadlocks; do not)")
    r.add_argument("--defer-lock", dest="hold", action="store_false",
                   help="publish only, let the command take the lock")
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
