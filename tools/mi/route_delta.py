#!/usr/bin/env python3
"""Which experts does a lever recruit? The top-8 selection frequency under base vs an arm.

`route_check.py` answers "do the named neuralese experts show up more". This answers the open
question: per execution, which of the 128 experts change selection frequency most, in both
directions. No GPU: it reads the `sel` captures that `route_check.py` already wrote.

    python3 target/mi/route_delta.py --base target/mi/infl/route/base --arm target/mi/infl/route/bold
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.mi.probe_io import ProbeDump  # noqa: E402


def freq(dump: ProbeDump) -> list[list[float]]:
    """`[execs][128]` selection frequency over all captured rows."""
    sel = dump.tap("sel")
    n = sel.shape[0]
    out = []
    for i in range(sel.shape[1]):
        ids = sel[:, i, :8].astype(int)
        counts = [0] * 128
        for row in ids:
            for e in row:
                if 0 <= e < 128:
                    counts[e] += 1
        out.append([c / n for c in counts])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="target/mi/infl/route/base")
    ap.add_argument("--arm", default="target/mi/infl/route/bold")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args(argv)
    b = ProbeDump.load(a.base, taps=["sel"])
    r = ProbeDump.load(a.arm, taps=["sel"])
    if b.tokens != r.tokens:
        sys.exit("captures are not the same rows")
    fb, fr = freq(b), freq(r)
    print(f"{'exec':>4s}  {'up (expert: delta)':44s}  down")
    for i, e in enumerate(b.execs):
        d = [(fr[i][k] - fb[i][k], k) for k in range(128)]
        up = sorted(d, reverse=True)[:a.top]
        down = sorted(d)[:a.top]
        ups = " ".join(f"E{k}:{v:+.2f}" for v, k in up if v > 0.005) or "-"
        dns = " ".join(f"E{k}:{v:+.2f}" for v, k in down if v < -0.005) or "-"
        if ups != "-" or dns != "-":
            print(f"{e:4d}  {ups:44s}  {dns}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
