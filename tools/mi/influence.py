#!/usr/bin/env python3
"""Where a cartridge moves the residual, teacher-forced: one `inkling probe` load per arm.

The same `--prompts` lines are prefilled raw (special tokens in a line are honoured) with
`res_post_ffn` captured at all 48 executions, and every arm is compared with the base over the
same rows, per execution:

  rel     rms(arm - base) / rms(base)
  cos     cosine of the mean change with `dirs[exec]`
  proj    mean of `dirs[exec] . h` under base and arm (the signed amount of that direction)

`--reply` keeps only the rows after the last `<|message_model|><|content_text|>` of each line, so
a teacher-forced reply is what is measured, not the prompt (`paths.gguf_host()` reads the token ids
out of the checkpoint). One GPU-lock hold for the whole run; `profile.json` is rewritten
after every arm, so a killed run resumes.

    python3 -m tools.mi.influence run --prompts replies.txt --reply \\
        --dirs ref/mechinterp-weightspace/style_vectors.npz:u_aislop \\
        --arms hub=target/mi/levers/l16_e20_off.q2 hub49=target/mi/levers/l16_slop49_flip.q2 \\
        --out target/mi/influence/hub
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import circuits as C  # noqa: E402
from tools.mi import paths  # noqa: E402
from tools.mi.probe_io import ProbeDump  # noqa: E402


def _np():
    import numpy as np
    return np


def load_directions(spec: str) -> "object":
    """`bank.npz:key` or `bank.npy` -> `[48, E]` (or `[E]`, broadcast over the executions)."""
    np = _np()
    path, _, key = spec.partition(":")
    if path.endswith(".npz"):
        z = np.load(path)
        return z[key] if key else z[z.files[0]]
    return np.load(path)


def reply_mask(dump: ProbeDump, model_tok: int, content_tok: int) -> "object":
    """Boolean row mask: the rows after the last `<|message_model|><|content_text|>` per sample."""
    np = _np()
    toks = dump.tokens
    mask = np.zeros(len(toks), dtype=bool)
    for a, n in dump.samples:
        span = toks[a:a + n]
        starts = [i for i, t in enumerate(span) if t == model_tok and i + 1 < n and span[i + 1] == content_tok]
        first = starts[-1] + 2 if starts else 0
        mask[a + first:a + n] = True
    return mask


def profile(base: ProbeDump, arm: ProbeDump, directions, rows=None) -> dict:
    """Per execution `rel`, `cos` and the two projections; `rows` selects the teacher-forced rows."""
    np = _np()
    if base.tokens != arm.tokens or base.samples != arm.samples or base.execs != arm.execs:
        raise ValueError("base and arm captures are not the same teacher-forced rows/execs")
    out = {}
    for i, e in enumerate(base.execs):
        b_all = base.tap(C.INFLUENCE_TAP)[:, i, :].astype("float64")
        a_all = arm.tap(C.INFLUENCE_TAP)[:, i, :].astype("float64")
        b, a = (b_all[rows], a_all[rows]) if rows is not None else (b_all, a_all)
        delta = a - b
        d = np.asarray(directions[e], "float64")
        mean = delta.mean(axis=0)
        out[int(e)] = {"rel": float(np.sqrt((delta ** 2).mean()) / max(np.sqrt((b ** 2).mean()), 1e-12)),
                       "cos": float(mean @ d / max(float(np.linalg.norm(mean)) * np.linalg.norm(d), 1e-12)),
                       "proj_base": float((b @ d).mean()), "proj_arm": float((a @ d).mean()),
                       "n_rows": int(b.shape[0])}
    return out


REGIONS = (("prelude", 0, 6), ("loop0", 6, 18), ("loop1", 18, 30), ("loop2", 30, 42), ("coda", 42, 48))


def region_summary(prof: dict) -> dict:
    """Per region: the largest `rel` and the mean signed projection under base and arm."""
    out = {}
    for name, lo, hi in REGIONS:
        es = [e for e in range(lo, hi) if e in prof]
        if not es:
            continue
        out[name] = {"rel_max": max(prof[e]["rel"] for e in es),
                     "proj_base": sum(prof[e]["proj_base"] for e in es) / len(es),
                     "proj_arm": sum(prof[e]["proj_arm"] for e in es) / len(es)}
    return out


def run(out: Path, arms: Sequence[tuple[str, Path | None]], prompts: Path, directions, *,
        reply: bool = False, **kw) -> dict:
    """Base + one capture per arm under one lock hold; the profile of every arm against base."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cap").mkdir(exist_ok=True)
    record = {"prompts": str(prompts), "reply_rows": reply, "arms": {}}
    mask = None
    if reply:
        from tools.mi.vocab import Vocab
        v = Vocab.from_gguf(paths.gguf_host())
        model_tok, content_tok = v.id("<|message_model|>"), v.id("<|content_text|>")
    with C.gpu_lock(kw.pop("lock", None)):
        caps = {}
        for name, qualia in [("base", None)] + list(arms):
            if qualia is not None:
                qualia = Path(qualia)
            meta = C.probe_run(out / "cap" / name, prompts=prompts, spec=C.INFLUENCE_TAP_SPEC,
                               qualia=qualia, n=0, raw=True, log=out / "cap" / f"{name}.log",
                               flock=False, **kw)
            caps[name] = meta
            print(f"[influence] {name}: {meta['n_tokens']} rows in {meta['seconds']}s", file=sys.stderr)
        base_dump = ProbeDump.load(out / "cap" / "base", taps=[C.INFLUENCE_TAP])
        if reply:
            mask = reply_mask(base_dump, model_tok, content_tok)
            record["reply_rows_kept"] = int(mask.sum())
        for name, _ in arms:
            prof = profile(base_dump, ProbeDump.load(out / "cap" / name, taps=[C.INFLUENCE_TAP]),
                           directions, mask)
            record["arms"][name] = {"qualia_fp": caps[name]["qualia_fp"], "profile": prof,
                                    "regions": region_summary(prof)}
            (out / "profile.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.influence", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="base + arms, one probe load each")
    r.add_argument("--prompts", required=True, type=Path)
    r.add_argument("--dirs", required=True, help="bank.npz:key or bank.npy ([48, E])")
    r.add_argument("--arms", nargs="+", required=True, metavar="NAME=Q2")
    r.add_argument("--reply", action="store_true", help="measure the teacher-forced reply rows only")
    r.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    arms = []
    for item in a.arms:
        name, _, q = item.partition("=")
        if not q:
            ap.error(f"--arms wants NAME=Q2, got {item}")
        arms.append((name, Path(q)))
    rec = run(a.out, arms, a.prompts, load_directions(a.dirs), reply=a.reply)
    for name, arm in rec["arms"].items():
        print(f"{name}: " + "  ".join(f"{r}: rel<={v['rel_max']:.3f} proj {v['proj_base']:+.3f}"
                                      f"->{v['proj_arm']:+.3f}" for r, v in arm["regions"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
