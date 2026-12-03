#!/usr/bin/env python3
"""What a lever actually says: the same prompts under several arms, side by side.

The batteries answer "how much"; they do not answer "does this sound like a person". This renders
the stored `arm.py` records into one markdown block per prompt, so the visible reply (and the
thinking, collapsed) can be read and judged. Nothing here is a metric.

    python3 -m tools.mi.sauce --arms base=ref/mi/arms/base_hi2.json \\
        bold=ref/mi/arms/l15_f006_hi.json neur=ref/mi/arms/l8_raw_a0175_hi.json \\
        --out ref/mi/sauce/psych-round1.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def rows_of(path: str | Path, section: str = "psych") -> dict[str, dict]:
    """`{prompt: row}` for one battery of an arm record (sample 0); `psych` rows sit under `rows`."""
    rec = json.loads(Path(path).read_text())
    ev = rec.get("eval") or {}
    rows = ev.get("rows") if section == "psych" else ev.get(section)
    return {r["prompt"]: r for r in (rows or []) if r.get("sample", 0) == 0}


def render(arms: Sequence[tuple[str, Path]], *, thinking: bool = False,
           only: Sequence[str] = (), section: str = "psych") -> str:
    tables = [(name, rows_of(path, section)) for name, path in arms]
    prompts = list(tables[0][1]) if tables else []
    prompts = [p for p in prompts if not only or any(o in p for o in only)]
    out = ["# sauce: the same prompts under each arm", "",
           "Left to right: " + ", ".join(f"**{n}**" for n, _ in tables) + ".", ""]
    for p in prompts:
        out.append(f"## `{p}`")
        out.append("")
        for name, rows in tables:
            r = rows.get(p) or {}
            reply = (r.get("reply") or "").strip().replace("\r", "")
            out.append(f"**{name}** — {len(reply.split())} words")
            out.append("")
            out.append("> " + (reply.replace("\n", "\n> ") if reply else "_(empty)_"))
            out.append("")
            if thinking and r.get("thinking"):
                th = r["thinking"].strip().replace("\n", " ")
                out.append(f"<sub>thinking ({len(th.split())} words): {th[:600]}</sub>")
                out.append("")
    return "\n".join(out) + "\n"


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.sauce", description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="+", required=True, metavar="NAME=RECORD.json")
    ap.add_argument("--section", default="psych", choices=("psych", "slop"))
    ap.add_argument("--thinking", action="store_true", help="include the thinking trace (truncated)")
    ap.add_argument("--only", nargs="*", default=[], help="substrings of prompts to keep")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    arms = []
    for item in a.arms:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--arms wants NAME=RECORD.json, got {item}")
        arms.append((name, Path(path)))
    text = render(arms, thinking=a.thinking, only=a.only, section=a.section)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({len(text):,} B, {text.count('## `')} prompts)")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
