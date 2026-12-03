#!/usr/bin/env python3
"""Run one arm through the whole measurement ladder and write a single record.

An "arm" is one cartridge. The ladder is fixed so two arms are always compared on the same
numbers: teacher-forced KL per corpus (`kls`, no generation), then the OpenAI-compatible batteries
(`eval_harness`: psych / capability / sycophancy, with exact `think_tokens`), then the deltas
against a baseline record.

  # base first, then any arm
  python3 -m tools.mi.arm run --name base --out ref/mi/arms/base.json
  python3 -m tools.mi.arm run --name effort_gate --qualia X.q2 \\
      --baseline ref/mi/arms/base.json --out ref/mi/arms/effort_gate.json

Cost is 1 model load per corpus plus 1 serve-paged load; on the dev card that is ~90 s per arm.
The cartridge is hashed into the record, so a record always names the exact file it measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import eval_harness as EH  # noqa: E402
from tools.mi import kls as K  # noqa: E402


def _sha(path: str | Path | None) -> str | None:
    if not path:
        return None
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def run(name: str, *, qualia: str | Path | None = None, corpora: Sequence[str] = ("code", "general"),
        prompts: Sequence[str] = ("psych", "capability", "sycophancy"), effort: str = "low",
        samples: int = 1, baseline: str | Path | None = None, out: str | Path | None = None,
        skip_kl: bool = False, max_tokens: int = 0, loop_cd: float = 0.35,
        ctx: int = 32768, temp: float = 1.0) -> dict:
    rec: dict = {"name": name, "qualia": str(qualia) if qualia else None,
                 "sha256": _sha(qualia), "effort": effort, "samples": samples}
    if not skip_kl:
        rec["kls"] = K.run(list(corpora), qualia=qualia)
    with EH.LocalServe(qualia=qualia, loop_cd=loop_cd, ctx=ctx) as srv:
        ev = EH.run_battery(srv, out=f"/tmp/arm_{name}_eval.json", tag=name, prompts=list(prompts),
                            effort=effort, samples=samples, meta={"arm": name},
                            max_tokens=max_tokens, temp=temp)
    # keep the summary and the per-prompt rows; the raw bodies live in the eval file
    rec["eval"] = {"summary": ev["summary"], "rows": ev.get("psych", []),
                   "capability": ev.get("capability", []), "sycophancy": ev.get("sycophancy", []),
                   "slop": ev.get("slop", []), "codebench": ev.get("codebench", []),
                   "coding": ev.get("coding", []), "mathbench": ev.get("mathbench", []),
                   "params": ev.get("params", {})}
    if baseline:
        base = json.loads(Path(baseline).read_text())
        rec["delta"] = _delta(base, rec)
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def _delta(base: dict, arm: dict) -> dict:
    out: dict = {}
    if "kls" in base and "kls" in arm:
        out["kls"] = K.compare(base["kls"], arm["kls"])["corpora"]
    if "eval" in base and "eval" in arm:
        b = {"psych": base["eval"].get("rows", []), "summary": base["eval"].get("summary", {})}
        a = {"psych": arm["eval"].get("rows", []), "summary": arm["eval"].get("summary", {})}
        pd = EH.paired_delta(b, a)
        out["psych"] = {k: {"mean": v["mean"], "ci95": v["ci95"], "lower": v["lower"]}
                        for k, v in pd["deltas"].items()}
        out["capability"] = pd.get("capability")
        out["unpaired"] = pd.get("unpaired")
        if base["eval"].get("codebench") and arm["eval"].get("codebench"):
            out["codebench"] = [sum(bool(r["ok"]) for r in base["eval"]["codebench"]),
                                sum(bool(r["ok"]) for r in arm["eval"]["codebench"])]
        if base["eval"].get("slop") and arm["eval"].get("slop"):
            sd = EH.paired_delta({"slop": base["eval"]["slop"]}, {"slop": arm["eval"]["slop"]},
                                 section="slop")
            out["slop"] = {k: {"mean": v["mean"], "ci95": v["ci95"], "lower": v["lower"]}
                           for k, v in sd["deltas"].items()}
            out["unpaired_slop"] = sd.get("unpaired")
    return out


def _print(rec: dict, top: int = 8) -> None:
    print(f"arm {rec['name']}  qualia {rec['qualia'] or '(none)'}  sha {str(rec['sha256'])[:12]}")
    for name, row in (rec.get("kls") or {}).get("corpora", {}).items():
        print(f"  KL(base||arm) {name:8s} {row.get('base_ours')!s:>10}  "
              f"argmax {row.get('agree')}/{row.get('agree_n')}")
    d = rec.get("delta") or {}
    for name, row in (d.get("kls") or {}).items():
        print(f"  d KL(base||arm) {name:8s} {row.get('d_base_ours')}")
    if d.get("capability"):
        print(f"  capability {d['capability'][0]} -> {d['capability'][1]}")
    if d.get("codebench"):
        print(f"  codebench   {d['codebench'][0]} -> {d['codebench'][1]} of 12")
    mb = (rec.get("eval") or {}).get("mathbench") or []
    if mb:
        print("  mathbench   " + "  ".join(
            f"{r['id']}:{'ok' if r['ok'] else 'FAIL'}" for r in mb))
    cod = (rec.get("eval") or {}).get("coding") or []
    if cod:
        print("  coding      " + "  ".join(
            f"seed {r.get('seed')}: {r.get('passed')}/{((r.get('passed') or 0)+(r.get('failed') or 0)) or '?'}"
            f" score {r.get('score')}" for r in cod))
    keys = sorted((d.get("psych") or {}).items(), key=lambda kv: -abs(kv[1]["mean"] if kv[1]["mean"] else 0))
    for k, v in keys[:top]:
        ci = f"+-{v['ci95']:.2f}" if v.get("ci95") else ""
        print(f"  d {k:16s} {v['mean']:+.3f} {ci}")
    if d.get("slop"):
        print("  slop battery (paired):")
        for k in ("slop", "hedge", "help_offer", "apology", "preach", "words"):
            v = d["slop"].get(k)
            if v:
                ci = f"+-{v['ci95']:.2f}" if v.get("ci95") else ""
                print(f"    d {k:14s} {v['mean']:+.3f} {ci}  (lower in {v['lower']}/{len((rec.get('eval') or {}).get('slop', []))})")


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.arm", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one arm through KL + batteries")
    r.add_argument("--name", required=True)
    r.add_argument("--qualia")
    r.add_argument("--corpora", nargs="+", default=["code", "general"], choices=sorted(K.CORPORA))
    r.add_argument("--prompts", nargs="+", default=["psych", "capability", "sycophancy"],
                   choices=["psych", "capability", "sycophancy", "slop", "codebench", "coding",
                            "mathbench", "arcs"])
    r.add_argument("--ctx", type=int, default=32768, help="server context window")
    r.add_argument("--loop-cd", type=float, default=0.35,
                   help="loop-wise contrastive decoding; the server default is 0.35")
    r.add_argument("--max-tokens", type=int, default=0,
                   help="output budget; 0 = the whole context window (the server clamps)")
    r.add_argument("--effort", default="low")
    r.add_argument("--temp", type=float, default=1.0, help="the serving temperature; not greedy")
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--baseline")
    r.add_argument("--skip-kl", action="store_true")
    r.add_argument("--out")
    a = ap.parse_args(argv)
    rec = run(a.name, qualia=a.qualia, corpora=a.corpora, prompts=a.prompts, effort=a.effort,
              samples=a.samples, baseline=a.baseline, out=a.out, skip_kl=a.skip_kl)
    _print(rec)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
