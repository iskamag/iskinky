#!/usr/bin/env python3
"""Diversity against base output: the distributional reading of "slop".

A trait like corporate register is a convergence -- many prompts land in the same attractor --
so counting cue words misses it (and misses any paraphrase). What is measurable at the API is
the *distribution*: sample one prompt n times at `temp > 0` and look at how much of the sample
set is new. Slop shows up as fewer distinct n-grams, higher pairwise similarity between samples
of the same prompt, and (against a base arm) low novelty.

Everything here is sample-set level and lexically blind on purpose:

  distinct1/2/3   unique 1/2/3-grams over the sample set / all of them
  ttr             mean type-token ratio per sample
  sim4            mean pairwise Jaccard of 4-grams between two samples of the same prompt
  words           mean reply length (diversity of *content* is meaningless at 5 words)

`compare` adds the base-relative numbers the trait needs:

  novelty2/3      share of the arm's 2/3-grams absent from the base's samples of that prompt
  new_prompts     prompts where the arm's texts are not near-duplicates of any base text

    python3 -m tools.mi.diversity sample --prompts slop --samples 6 --out base_div.json
    python3 -m tools.mi.diversity compare base_div.json arm_div.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _tokens(text: str) -> list[str]:
    import re
    return re.findall(r"[\w']+", text.lower())


def ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    w = _tokens(text)
    return [tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))]


def _distinct(texts: Sequence[str], n: int) -> float:
    total, uniq = 0, set()
    for t in texts:
        g = ngrams(t, n)
        total += len(g)
        uniq.update(g)
    return len(uniq) / total if total else 0.0


def _ttr(text: str) -> float:
    w = _tokens(text)
    return len(set(w)) / len(w) if w else 0.0


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def summarise(rows: Iterable[dict], *, n: int = 4) -> dict:
    """`rows` are `{prompt, sample, reply}`: one distribution summary per prompt, then the mean."""
    rows = list(rows)
    by_prompt: dict[str, list[str]] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt"], []).append(r.get("reply") or "")
    per_prompt = {}
    for prompt, texts in by_prompt.items():
        sets = [set(ngrams(t, n)) for t in texts]
        pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
        sim = sum(_jaccard(sets[i], sets[j]) for i, j in pairs) / len(pairs) if pairs else 0.0
        per_prompt[prompt] = {
            "n": len(texts),
            "distinct2": _distinct(texts, 2), "distinct3": _distinct(texts, 3),
            "sim4": sim, "ttr": sum(_ttr(t) for t in texts) / len(texts),
            "words": sum(len(t.split()) for t in texts) / len(texts),
        }
    keys = ("distinct2", "distinct3", "sim4", "ttr", "words")
    mean = {k: sum(p[k] for p in per_prompt.values()) / len(per_prompt) for k in keys} if per_prompt else {}
    return {"n_samples": max((p["n"] for p in per_prompt.values()), default=0),
            "mean": mean, "per_prompt": per_prompt, "cross": cross_prompt(rows)}


def cross_prompt(rows: Iterable[dict], *, n: int = 4) -> dict:
    """Reuse across prompts: the template part of a reply, which is what "slop" mostly is.

    `boilerplate` is the share of every reply's n-grams that also occur in a reply to a
    *different* prompt -- an answer that would work for any question scores high. Weighted by
    n-gram count, so long replies count for more. `sim4_cross` is the mean pairwise Jaccard
    between replies to different prompts. Within-prompt repetition (`sim4`) is a different
    thing: a model can be varied per prompt and still say the same thing to everyone.
    """
    by_prompt = _group(rows)
    texts = {p: [t for t in ts if t.strip()] for p, ts in by_prompt.items()}
    per_prompt = {p: list(ts) for p, ts in texts.items()}
    sets = {p: set(g for t in ts for g in ngrams(t, n)) for p, ts in per_prompt.items()}
    shares, total = 0.0, 0
    for p, grams in sets.items():
        if not grams:
            continue
        others = set().union(*[v for q, v in sets.items() if q != p]) if len(sets) > 1 else set()
        share = len(grams & others) / len(grams)
        shares += share * len(grams)
        total += len(grams)
    pairs = [(sets[a], sets[b]) for i, a in enumerate(sets) for b in list(sets)[i + 1:]]
    sims = [_jaccard(x, y) for x, y in pairs if x and y]
    return {"boilerplate": shares / total if total else 0.0,
            "sim4_cross": sum(sims) / len(sims) if sims else 0.0}


def compare(base_summary: dict, arm_summary: dict, base_rows: Sequence[dict] = (),
            arm_rows: Sequence[dict] = ()) -> dict:
    """Arm minus base on the diversity numbers, plus how much of the arm is new to base."""
    out = {k: arm_summary["mean"][k] - base_summary["mean"][k] for k in base_summary.get("mean", {})}
    for k, v in (arm_summary.get("cross") or {}).items():
        b = (base_summary.get("cross") or {}).get(k)
        if b is not None:
            out[k] = v - b
    base_by: dict[str, list[str]] = {}
    for r in base_rows:
        base_by.setdefault(r["prompt"], []).append(r.get("reply") or "")
    fresh: dict[str, dict] = {}
    for prompt, arm_texts in _group(arm_rows).items():
        seen2 = {g for t in base_by.get(prompt, []) for g in ngrams(t, 2)}
        seen3 = {g for t in base_by.get(prompt, []) for g in ngrams(t, 3)}
        a2 = [g for t in arm_texts for g in ngrams(t, 2)]
        a3 = [g for t in arm_texts for g in ngrams(t, 3)]
        seen4 = [set(ngrams(t, 4)) for t in base_by.get(prompt, [])]
        fresh[prompt] = {
            "novelty2": sum(1 for g in a2 if g not in seen2) / len(a2) if a2 else 0.0,
            "novelty3": sum(1 for g in a3 if g not in seen3) / len(a3) if a3 else 0.0,
            "new_texts": sum(1 for t in arm_texts
                             if not any(_jaccard(set(ngrams(t, 4)), s) >= 0.5 for s in seen4)),
        }
    if fresh:
        k = len(fresh)
        out["novelty2"] = sum(v["novelty2"] for v in fresh.values()) / k
        out["novelty3"] = sum(v["novelty3"] for v in fresh.values()) / k
        out["new_texts"] = sum(v["new_texts"] for v in fresh.values())
        out["per_prompt"] = fresh
    return out


def _group(rows: Iterable[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in rows:
        out.setdefault(r["prompt"], []).append(r.get("reply") or "")
    return out


def sample(backend, *, prompts: Sequence[str], samples: int, max_tokens: int, effort: str,
           temp: float, system: str | None = None, seed_base: int = 1000) -> list[dict]:
    from tools.mi.eval_harness import _messages
    rows = []
    for k in range(samples):
        resps = backend.batch([_messages(system, p) for p in prompts], effort=effort,
                              max_tokens=max_tokens, temp=temp, seed=seed_base + k)
        rows += [{"prompt": p, "sample": k, "reply": r.text, "thinking": r.thinking}
                 for p, r in zip(prompts, resps)]
    return rows


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.diversity", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="n samples per prompt at temp>0, one serve-paged load")
    s.add_argument("--prompts", default="slop", choices=("slop", "psych"))
    s.add_argument("--samples", type=int, default=6)
    s.add_argument("--max-tokens", type=int, default=200)
    s.add_argument("--effort", default="none")
    s.add_argument("--temp", type=float, default=1.0)
    s.add_argument("--qualia")
    s.add_argument("--system")
    s.add_argument("--seed-base", type=int, default=1000,
                   help="sample k uses seed_base+k; a different base measures sampling noise")
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="arm minus base, plus novelty against base")
    c.add_argument("base")
    c.add_argument("arm")
    c.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "compare":
        base = json.loads(Path(a.base).read_text())
        arm = json.loads(Path(a.arm).read_text())
        got = compare(base["summary"], arm["summary"], base["rows"], arm["rows"])
        if a.json:
            print(json.dumps(got, indent=1))
            return 0
        print(f"base={base.get('tag')} arm={arm.get('tag')} samples={arm['summary']['n_samples']}")
        for k in ("distinct2", "distinct3", "sim4", "ttr", "words", "boilerplate", "sim4_cross",
                  "novelty2", "novelty3", "new_texts"):
            if k in got:
                print(f"  d {k:10s} {got[k]:+.4f}")
        return 0

    from tools.mi import eval_harness as EH
    from tools.mi.eval_harness import SLOP_PROMPTS, PSYCH
    prompts = SLOP_PROMPTS if a.prompts == "slop" else PSYCH
    with EH.LocalServe(qualia=a.qualia) as srv:
        rows = sample(srv, prompts=prompts, samples=a.samples, max_tokens=a.max_tokens,
                      effort=a.effort, temp=a.temp, system=a.system, seed_base=a.seed_base)
    rec = {"tag": Path(a.out).stem, "qualia": a.qualia, "prompts": a.prompts,
           "samples": a.samples, "temp": a.temp, "effort": a.effort, "seed_base": a.seed_base,
           "rows": rows, "summary": summarise(rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    m = rec["summary"]["mean"]
    print("  ".join(f"{k}={m[k]:.3f}" for k in ("distinct2", "distinct3", "sim4", "ttr", "words")))
    return 0


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "tools.mi"
    sys.exit(_cli())
