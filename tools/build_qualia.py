#!/usr/bin/env python3
"""Build the `inkling-full-sauce` QUALIA02 cartridge from the weight-space artifacts.

Thin CLI over `tools/mi/weightspace.py:full_sauce` (the v1 QUALIA01 writer this replaces
produced a file the engine cannot load). For anything else -- calibrated/RARE variants,
gate fitting, other neuron budgets -- use the library or its `champions` command.

Usage:
  MI_ARTIFACTS=<archive> python3 tools/build_qualia.py \
      --out ref/champions/inkling-full-sauce.qualia
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", help="ref/mechinterp-weightspace (or set MI_ARTIFACTS)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent
                                         / "ref/champions/inkling-full-sauce.qualia"))
    ap.add_argument("--cden", type=int, default=250)
    ap.add_argument("--refusal", type=int, default=500)
    ap.add_argument("--hedge", type=int, default=1500)
    ap.add_argument("--outgoing-scale", type=float, default=4.0)
    ap.add_argument("--antislop-scale", type=float, default=2.0)
    ap.add_argument("--neuralese-alpha", type=float, default=0.3)
    ap.add_argument("--bias-layer", type=int, default=14,
                    help="only L14 is a verified voice target")
    ap.add_argument("--bias-pass-mask", type=int, default=0x07)
    ap.add_argument("--neuralese-src", help="ignored: d_prose_pair comes from the archive")
    args = ap.parse_args()

    if args.bias_layer != 14:
        ap.error("--bias-layer 14 is the only measured voice target; "
                 "use tools.mi.weightspace to explore another layer")
    art = W.Artifacts(args.src)
    q = W.full_sauce(art, cden=args.cden, refusal=args.refusal, hedge=args.hedge,
                     outgoing_scale=args.outgoing_scale, antislop_scale=args.antislop_scale,
                     neuralese_alpha=args.neuralese_alpha, bias_pass_mask=args.bias_pass_mask)
    q.validate(strict=True)
    q.save(args.out)
    flips = sum(1 for t in q.ternary if t.op.name == "FLIP")
    print(f"wrote {args.out} ({len(q.to_bytes()):,} B): {len(q.ternary)} ternary "
          f"({flips} flip / {len(q.ternary) - flips} zero), {len(q.biases)} biases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
