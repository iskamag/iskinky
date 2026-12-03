#!/usr/bin/env python3
"""Stand-alone cartridges for the catalogue's measured-but-never-built levers (`ref/mi/catalogue.md`).

One builder per row, each a `.q2` that can be measured alone on the engine for the first time:

  slop_hub         row 16 -- L5/E20, the slop / hedge / cden / timid hub. Whole expert off, or its
                   slop-list neurons zeroed (`--op zero`, default) or flipped. `--other` takes the
                   same number of slop neurons from the rest of the list: the control that says
                   whether E20 is special or any 49 slop neurons will do.
  verbose_experts  row 9  -- the 20 verbose-prose experts (L14-17, found on pass 2), each off.
  neuralese        row 8  -- `-alpha * d_prose_pair[exec]` at exec 18..41; `--calibrated` scales
                   it to `alpha` of the residual norm instead of raw, `--think-only` restores the
                   shipped gate (off here on purpose: this is the ungated test).
  loop_bold        row 15 -- `+f * res_norm[exec] * u_outgoing[exec]` at exec 18..41 (loop
                   passes 1+2), the steering the shipped L14 static bias was chosen over.

Rows 9 and 8 have a second, positive form the archive never tried: it always *subtracted*
(`down_proj` zeros, residual steering), but it also named the experts that carry each register,
so the router can be pushed instead -- `route` below, with `neuralese` (toward the symbolic
experts) and `verbose` (away from the prose experts) presets.

Every record here is static (ternary) or a constant bias; nothing needs a new record type.
Whole-expert kills are `MOE_UP` zeros on all 1,152 neurons: `up_n = 0` makes the neuron write
nothing, which is the engine's exact form of zeroing a `down_proj` column.

    python3 -m tools.mi.levers slop_hub --op flip --out target/mi/l16_flip.q2
    python3 -m tools.mi.levers neuralese --alpha 0.35 --out target/mi/l8_a035.q2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402
from tools.mi.qualia_io import D_FF, QualiaFile, TernaryEdit, TernaryOp, TernaryTarget  # noqa: E402

SLOP_HUB = (5, 20)   # layer, expert
# `ref/mechinterp-neuralese/REPORT.md` 3.2: top verbose-prose experts, layers 14-17 (found on pass 2)
VERBOSE_EXPERTS = {
    17: (87, 71, 27, 32, 119, 1, 48, 113, 96, 60),
    16: (118, 87, 77, 93, 85, 32, 27),
    15: (87, 121),
    14: (26,),
}


def _meta(name: str, recipe: dict) -> str:
    return json.dumps({"name": name, "format": "QUALIA02", "lever": recipe},
                      separators=(",", ":"))


def _expert_off(layer: int, expert: int, op: TernaryOp) -> list[TernaryEdit]:
    return [TernaryEdit(layer, TernaryTarget.MOE_UP, expert, n, op) for n in range(D_FF)]


def aislop_neurons(art: W.Artifacts) -> list[tuple[int, int, int, float]]:
    """`aislop_neurons_2000.json` in rank order: `(layer, expert, neuron, score)`."""
    rows = json.loads((art.root / "aislop_neurons_2000.json").read_text())
    return [(int(r[0]), int(r[1]), int(r[2]), float(r[3])) for r in rows]


def slop_hub(art: W.Artifacts, *, op: TernaryOp = TernaryOp.ZERO, k: int | None = None,
             whole_expert: bool = False, other: bool = False) -> QualiaFile:
    """Row 16: edit the L5/E20 hub expert, its slop-list neurons, or the control set."""
    ranked = aislop_neurons(art)
    inside = [(l, e, n) for l, e, n, _ in ranked if (l, e) == SLOP_HUB]
    if whole_expert:
        edits = _expert_off(*SLOP_HUB, op)
        recipe = {"row": 16, "op": op.name, "whole_expert": True, "n": len(edits)}
    elif other:
        k = k or len(inside)
        picked = [(l, e, n) for l, e, n, _ in ranked if (l, e) != SLOP_HUB][:k]
        edits = [TernaryEdit(l, TernaryTarget.MOE_UP, e, n, op) for l, e, n in picked]
        recipe = {"row": 16, "op": op.name, "control": "outside E20", "k": len(picked)}
    else:
        picked = inside[:k] if k else inside
        edits = [TernaryEdit(l, TernaryTarget.MOE_UP, e, n, op) for l, e, n in picked]
        recipe = {"row": 16, "op": op.name, "k": len(picked), "of": len(inside)}
    name = f"slop_hub_{recipe['op'].lower()}_{recipe['n'] if whole_expert else recipe['k']}"
    if other:
        name += "_other"
    return QualiaFile(ternary=edits, meta=_meta(name, recipe))


def verbose_experts(art: W.Artifacts | None = None, *, op: TernaryOp = TernaryOp.ZERO,
                    experts: dict[int, Sequence[int]] | None = None) -> QualiaFile:
    """Row 9: every verbose-prose expert contributes nothing (static, so on every pass)."""
    table = experts or VERBOSE_EXPERTS
    edits = [t for layer, exps in sorted(table.items()) for e in exps for t in _expert_off(layer, e, op)]
    n_experts = sum(len(v) for v in table.values())
    recipe = {"row": 9, "op": op.name, "experts": n_experts, "layers": sorted(table)}
    return QualiaFile(ternary=edits, meta=_meta(f"verbose_experts_{op.name.lower()}", recipe))


def neuralese(art: W.Artifacts, *, alpha: float = 0.35, think_only: bool = False,
              calibrated: bool = False, rare: bool = False) -> QualiaFile:
    """Row 8: the prose-pair direction subtracted at every loop execution of passes 1+2.

    Raw (`calibrated=False`) is the archive's PyTorch hook: `-alpha * d_prose_pair[exec]`, the
    vector not unit, so `alpha` is the hook's alpha. Calibrated scales a unit vector to `alpha`
    of the residual norm (the shipped cartridges' unit).
    """
    d = art.prose_pair()
    if calibrated:
        routers = art.routers() if rare else None
        biases = W.neuralese_biases(d, art.res_norm_ref(), alpha=alpha, think_only=think_only,
                                    routers=routers, rare=rare)
        unit = "res_norm"
    else:
        biases = W.neuralese_biases(d, None, absolute_scale=-alpha, think_only=think_only)
        unit = "raw"
    recipe = {"row": 8, "alpha": alpha, "unit": unit, "think_only": think_only, "rare": rare,
              "execs": [18, 41]}
    name = f"neuralese_{unit}_a{alpha:.3f}".replace(".", "") + ("_think" if think_only else "")
    return QualiaFile(biases=biases, meta=_meta(name, recipe))


# `ref/mechinterp-neuralese/REPORT.md` 3.2: experts with higher routing frequency on neuralese
NEURALESE_EXPERTS = {(18, 0): (122,), (16, 0): (41,), (16, 1): (41,), (16, 2): (41,),
                     (5, 0): (68,), (17, 2): (80,), (15, 2): (29,), (19, 0): (19,)}
# the verbose-prose experts were all found on pass 2 of layers 14-17
VERBOSE_PASSES = (2,)


def route(art: W.Artifacts | None = None, *, delta: float, execs: dict | None = None,
          passes: Sequence[int] = VERBOSE_PASSES, verbose: bool = True) -> QualiaFile:
    """Push the router toward (neuralese) or away from (verbose) the register's experts.

    `delta` is in native router-logit units, added before top-k (`sigmoid(logit) + exp_bias`),
    so it reorders selection only near the boundary -- the same mechanism as the archive's
    router-bias arm, aimed at a measured expert set instead of a mean direction.
    """
    import numpy as np
    table = execs if execs is not None else (
        {(l, p): exps for l, exps in VERBOSE_EXPERTS.items() for p in passes} if verbose
        else NEURALESE_EXPERTS)
    sign = -1.0 if verbose else 1.0
    biases = []
    for (layer, pass_idx), experts in sorted(table.items()):
        v = np.zeros(128, "float32")
        v[list(experts)] = sign * delta
        biases.append(W.router_logit_bias(W.exec_of(layer, pass_idx), v))
    kind = "verbose" if verbose else "neuralese"
    n = sum(len(e) for e in table.values())
    recipe = {"row": 9 if verbose else 8, "kind": kind, "delta": delta,
              "experts": n, "execs": sorted({W.exec_of(l, p) for l, p in table})}
    return QualiaFile(biases=biases, meta=_meta(f"route_{kind}_d{delta:+.2f}".replace("+", "p")
                                               .replace("-", "m").replace(".", ""), recipe))


def loop_bold(art: W.Artifacts, *, f: float = 0.06, execs: Sequence[int] = range(18, 42)) -> QualiaFile:
    """Row 15: `+f * res_norm[exec] * u_outgoing[exec]` after each exec of loop passes 1+2."""
    u = art.personality()["u_outgoing"]
    res_norm = art.res_norm_ref()
    biases = [W.calibrated_bias(ex, u[ex], 100.0 * f, res_norm, sign=1.0,
                                target=W.BiasTarget.POST_FFN) for ex in execs]
    recipe = {"row": 15, "f": f, "execs": [min(execs), max(execs)]}
    return QualiaFile(biases=biases, meta=_meta(f"loop_bold_f{f:.2f}".replace(".", ""), recipe))


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.levers", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_out(p):
        p.add_argument("--out", required=True)
        p.add_argument("--artifacts", help="path to ref/mechinterp-weightspace")
        return p

    p_s = with_out(sub.add_parser("slop_hub", help="row 16: the L5/E20 slop hub"))
    p_s.add_argument("--op", default="zero", choices=("zero", "flip"))
    p_s.add_argument("--k", type=int, help="only the top-k slop neurons of E20")
    p_s.add_argument("--whole-expert", action="store_true", help="all 1,152 neurons of E20")
    p_s.add_argument("--other", action="store_true", help="control: same count outside E20")

    p_v = with_out(sub.add_parser("verbose_experts", help="row 9: 20 verbose-prose experts off"))
    p_v.add_argument("--op", default="zero", choices=("zero", "flip"))

    p_n = with_out(sub.add_parser("neuralese", help="row 8: prose-pair steering, ungated"))
    p_n.add_argument("--alpha", type=float, default=0.35)
    p_n.add_argument("--calibrated", action="store_true", help="alpha as a share of res_norm")
    p_n.add_argument("--think-only", action="store_true")
    p_n.add_argument("--rare", action="store_true", help="calibrated only: router-row space removed")

    p_r = with_out(sub.add_parser("route", help="rows 8/9: router push toward/away from experts"))
    p_r.add_argument("--kind", default="neuralese", choices=("neuralese", "verbose"))
    p_r.add_argument("--delta", type=float, default=0.75)

    p_b = with_out(sub.add_parser("loop_bold", help="row 15: outgoing steering on loop passes"))
    p_b.add_argument("--f", type=float, default=0.06)
    p_b.add_argument("--passes", default="1,2",
                     help="loop passes to steer (18-41 is 1,2); e.g. '2' or '1' for one pass")

    args = ap.parse_args(argv)
    art = W.Artifacts(args.artifacts)
    op = TernaryOp[args.op.upper()] if hasattr(args, "op") else None
    if args.cmd == "slop_hub":
        q = slop_hub(art, op=op, k=args.k, whole_expert=args.whole_expert, other=args.other)
    elif args.cmd == "verbose_experts":
        q = verbose_experts(art, op=op)
    elif args.cmd == "neuralese":
        q = neuralese(art, alpha=args.alpha, think_only=args.think_only,
                      calibrated=args.calibrated, rare=args.rare)
    elif args.cmd == "route":
        if args.kind == "verbose":
            q = route(art, delta=args.delta, verbose=True)
        else:
            q = route(art, delta=args.delta, verbose=False)
    else:
        ex = [e for p in args.passes.split(",") for e in
              range(18 + 12 * (int(p) - 1), 30 + 12 * (int(p) - 1))]
        q = loop_bold(art, f=args.f, execs=sorted(ex))
    q.validate(strict=True)
    W.save_cartridge(q, args.out)
    print(f"wrote {args.out} ({len(q.to_bytes()):,} B): {len(q.ternary)} ternary, "
          f"{len(q.biases)} bias  {q.meta}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
