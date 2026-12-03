#!/usr/bin/env python3
"""Head-level attention interventions through the per-head output gate.

The ledger's backlog called this "a head-level `TernaryTarget` edit path (attn_o row
blocks)". It is not needed: the engine multiplies every attention output element by
`sigmoid(gate_pre)`, where the gate pre-activation is a 3072-wide projection
(`attn_gate.weight` is `[2304, 3072]`, one logit per `(head, head_dim)`), and
`QualiaBiases::build` expands a 24-dim `ATTN_GATE_PRE` bias head-major. So one 24-float
one-hot bias with a large negative `scale` switches exactly one head off, before `o_proj`.

Why the gate and not `ATTN_O`: `attn_output.weight` is `[3072, 2304]`, so its rows are
*output* dimensions and a row edit there is not head-addressed. Row-addressed head paths
are `ATTN_Q`/`ATTN_GATE` (`head * 128 + d`), `ATTN_K`/`ATTN_V` (`kv_head * 128 + d`, 8 KV
heads, 3 query heads each), `ATTN_SINK` (24 rows, one logit per head) and `ATTN_REL`
(24 * 16 rows).

The NoPE induction heads are protected: zeroing the top eight costs coding 11/12 -> 10/12
(`docs/mi-ledger.md`), so every cartridge built here, and every cartridge saved through
`weightspace.save_cartridge`, is checked against them.

CLI:
  python3 -m tools.mi.heads suppress --head 9:2:17 --out target/mi/l9h17.q2
  python3 -m tools.mi.heads protected
  python3 -m tools.mi.heads check PATH
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence

try:
    from tools.mi.qualia_io import (
        N_EXEC, NO_GATE, BiasEdit, BiasTarget, GainEdit, QualiaFile, TernaryEdit,
        TernaryTarget, exec_of, exec_to_layer_pass,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.mi.qualia_io import (
        N_EXEC, NO_GATE, BiasEdit, BiasTarget, GainEdit, QualiaFile, TernaryEdit,
        TernaryTarget, exec_of, exec_to_layer_pass,
    )

N_HEADS = 24
HEAD_DIM = 128
N_KV_HEADS = 8
Q_PER_KV = N_HEADS // N_KV_HEADS
REL_FEATS = 16

# Top-8 induction/copy heads, unique physical heads in rank order from
# `ref/mechinterp-weightspace/exp1_anatomy.json:functional_scan.top_induction_heads`
# (the first six are the NoPE ones named in the ledger). `(layer, pass, head)`. The guard stands on
# the coding measurement, not on necessity for copying: `docs/mi-ledger.md` "Head-level circuits"
# shows no single one of them is needed for the greedy copy, nor the whole of L17 pass 2.
INDUCTION_HEADS: tuple[tuple[int, int, int], ...] = (
    (23, 0, 4), (23, 0, 1), (23, 0, 20), (23, 0, 13),
    (17, 2, 10), (17, 2, 21),
    (22, 0, 17), (19, 0, 8),
)

# sigmoid(-60 + gate_pre) <= 1e-24 for |gate_pre| <= 34: the head is off to f32
# precision. The gate logits are the model's own, so the bias only has to dominate them.
SUPPRESS = -60.0


class ProtectedHeadError(ValueError):
    """An edit would touch a NoPE induction head."""


def _check_head(head: int) -> int:
    if not 0 <= int(head) < N_HEADS:
        raise ValueError(f"head {head} out of 0..{N_HEADS - 1}")
    return int(head)


def head_gate_bias(exec_idx: int, head: int, strength: float = SUPPRESS) -> BiasEdit:
    """One-hot `ATTN_GATE_PRE` bias: `sigmoid(gate_pre + strength)` on `head` only.

    `exec_idx` is a logical execution (0..47); the record carries the physical layer and
    the matching pass bit, so an edit on a shared loop layer stays on its pass.
    """
    head = _check_head(head)
    if not 0 <= int(exec_idx) < N_EXEC:
        raise ValueError(f"exec {exec_idx} out of 0..{N_EXEC - 1}")
    layer, pass_idx = exec_to_layer_pass(int(exec_idx))
    data = [0.0] * N_HEADS
    data[head] = 1.0
    return BiasEdit(layer, 1 << pass_idx, BiasTarget.ATTN_GATE_PRE, 0, NO_GATE,
                    float(strength), data)


def suppress_heads(specs: Iterable[tuple[int, int, int]], *, strength: float = SUPPRESS,
                   meta_name: str | None = None) -> QualiaFile:
    """Cartridge that switches off each `(layer, pass, head)` in `specs`.

    Raises `ProtectedHeadError` if any of them is an induction head.
    """
    q = QualiaFile()
    for layer, pass_idx, head in specs:
        q.biases.append(head_gate_bias(exec_of(int(layer), int(pass_idx)), head, strength))
    if meta_name:
        q.meta = json.dumps({"name": meta_name, "format": "QUALIA02"}, separators=(",", ":"))
    q.validate(strict=True)
    guard_induction_heads(q)
    return q


def expand_gate_pre(bias: BiasEdit) -> list[float]:
    """Mirror `QualiaBiases::build`: 24 values -> 3072, each held over one head's 128 dims."""
    if bias.target != BiasTarget.ATTN_GATE_PRE:
        raise ValueError(f"not an ATTN_GATE_PRE bias: {bias.target.name}")
    if len(bias.data) == N_HEADS * HEAD_DIM:
        return [bias.scale * v for v in bias.data]
    return [bias.scale * bias.data[h] for h in range(N_HEADS) for _ in range(HEAD_DIM)]


def gate_multipliers(bias: BiasEdit, gate_pre: float = 0.0) -> list[float]:
    """Per-head `sigmoid(gate_pre + bias)` for a uniform `gate_pre` (analysis/testing)."""
    vec = expand_gate_pre(bias)
    return [1.0 / (1.0 + math.exp(-(gate_pre + vec[h * HEAD_DIM]))) for h in range(N_HEADS)]


def _passes_of(layer: int, pass_mask: int) -> tuple[int, ...]:
    if layer < 6 or layer >= 18:      # prelude and coda exist only on pass 0
        return (0,)
    return tuple(p for p in range(3) if pass_mask == 0xFF or pass_mask & (1 << p))


def _kv_to_q_heads(kv_head: int) -> range:
    return range(kv_head * Q_PER_KV, (kv_head + 1) * Q_PER_KV)


def _head_rows(target: TernaryTarget, index: int) -> range | None:
    """Query-head range a row edit addresses, or None when the rows are not heads."""
    if target in (TernaryTarget.ATTN_Q, TernaryTarget.ATTN_GATE):
        return range(index // HEAD_DIM, index // HEAD_DIM + 1)
    if target in (TernaryTarget.ATTN_K, TernaryTarget.ATTN_V):
        return _kv_to_q_heads(index // HEAD_DIM)
    if target == TernaryTarget.ATTN_SINK:
        return range(index, index + 1)
    if target == TernaryTarget.ATTN_REL:
        return range(index // REL_FEATS, index // REL_FEATS + 1)
    return None                       # ATTN_O rows are output dims, MoE rows are neurons


def touched_heads(q: QualiaFile) -> set[tuple[int, int, int]]:
    """Every `(layer, pass, query head)` an edit of `q` writes to, suppression or not."""
    out: set[tuple[int, int, int]] = set()
    for bias in q.biases:
        if bias.target != BiasTarget.ATTN_GATE_PRE:
            continue
        vec = expand_gate_pre(bias)
        heads = [h for h in range(N_HEADS) if vec[h * HEAD_DIM] != 0.0]
        out.update((bias.layer, p, h) for p in _passes_of(bias.layer, bias.pass_mask)
                   for h in heads)
    for rec in list(q.ternary) + list(q.gains):
        heads = _head_rows(rec.target, rec.index)
        if heads is None:
            continue
        out.update((rec.layer, p, h) for p in _passes_of(rec.layer, 0xFF) for h in heads)
    return out


def guard_induction_heads(q: QualiaFile,
                          protected: Sequence[tuple[int, int, int]] = INDUCTION_HEADS) -> None:
    """Raise `ProtectedHeadError` if any edit touches a protected `(layer, pass, head)`."""
    hit = sorted(set(protected) & touched_heads(q))
    if hit:
        named = ", ".join(f"L{l}/P{p}/H{h}" for l, p, h in hit)
        raise ProtectedHeadError(f"edit touches NoPE induction head(s) {named}")


def _parse_head_specs(values: Sequence[str]) -> list[tuple[int, int, int]]:
    specs = []
    for v in values:
        try:
            layer, pass_idx, head = (int(x) for x in v.split(":"))
        except ValueError:
            raise SystemExit(f"--head expects LAYER:PASS:HEAD (e.g. 9:2:17), got {v!r}") from None
        loop = 6 <= layer < 18
        if not (0 <= layer < N_HEADS) or pass_idx not in (0, 1, 2) or (not loop and pass_idx):
            raise SystemExit(f"--head {v}: layer must be 0..23; prelude/coda take pass 0, "
                             f"loop layers 6..17 take pass 0/1/2")
        specs.append((layer, pass_idx, _check_head(head)))
    return specs


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="heads", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("suppress", help="build a cartridge that switches heads off")
    p_s.add_argument("--head", action="append", required=True, metavar="L:P:H",
                     help="physical layer:pass:query head, repeatable (e.g. --head 9:2:17)")
    p_s.add_argument("--strength", type=float, default=SUPPRESS,
                     help=f"gate pre-activation bias (default {SUPPRESS:g})")
    p_s.add_argument("--name", help="META name")
    p_s.add_argument("--out", required=True)

    sub.add_parser("protected", help="print the protected induction heads")

    p_c = sub.add_parser("check", help="verify a cartridge leaves the induction heads alone")
    p_c.add_argument("path")
    p_c.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "suppress":
        q = suppress_heads(_parse_head_specs(args.head), strength=args.strength,
                           meta_name=args.name)
        q.save(args.out)
        heads = ", ".join(f"L{l}/P{p}/H{h}" for l, p, h in sorted(touched_heads(q)))
        print(f"wrote {args.out} ({len(q.to_bytes()):,} B): {len(q.biases)} "
              f"ATTN_GATE_PRE bias(es) on {heads}")
        return 0
    if args.cmd == "protected":
        for layer, pass_idx, head in INDUCTION_HEADS:
            print(f"L{layer}/P{pass_idx}/H{head}  exec {exec_of(layer, pass_idx)}")
        return 0
    if args.cmd == "check":
        q = QualiaFile.load(args.path)
        try:
            guard_induction_heads(q)
        except ProtectedHeadError as exc:
            print(f"{args.path}: BLOCKED: {exc}", file=sys.stderr)
            return 1
        hit = sorted(touched_heads(q))
        if args.json:
            print(json.dumps({"ok": True, "touched": hit}, indent=1))
        else:
            print(f"{args.path}: OK ({len(hit)} head(s) touched, none protected)")
        return 0
    return 2


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "tools.mi"
    sys.exit(_cli())
