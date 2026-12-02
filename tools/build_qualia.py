#!/usr/bin/env python3
"""Build a `.qualia` (`QUALIA01`) ternary weight-edit + static residual-bias cartridge
from the MechInterp weight-space artifacts in `ref/mechinterp-weightspace/`.

Usage:
  python3 tools/build_qualia.py --out ref/mechinterp-weightspace/inkling-full-sauce.qualia
"""
import argparse
import json
import struct
from pathlib import Path
import numpy as np

MAGIC = b"QUALIA01"
VERSION = 1

# TernaryTarget enum (matches src/qualia.rs)
T_MOE_UP = 0
T_MOE_GATE = 1
T_MOE_DOWN = 2
T_ATTN_Q = 3
T_ATTN_O = 4
T_ATTN_GATE = 5

# BiasTarget enum (matches src/qualia.rs)
B_POST_ATTN = 0
B_POST_FFN = 1
B_FLAG_THINK_ONLY = 0x01


def gram_schmidt_perp(v: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    u = v.astype(np.float64).copy()
    # Orthonormalize basis first
    ortho = []
    for b in basis:
        w = b.astype(np.float64).copy()
        for q in ortho:
            w -= np.dot(w, q) * q
        n = np.linalg.norm(w)
        if n > 1e-12:
            ortho.append(w / n)
    for q in ortho:
        u -= np.dot(u, q) * q
    n = np.linalg.norm(u)
    return (u / max(n, 1e-12)).astype(np.float32)


def pack_qualia(ternary: list[tuple[int, int, int, int, int]],
                biases: list[tuple[int, int, int, int, float, np.ndarray]],
                meta: dict) -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    buf = bytearray()
    buf += struct.pack("<8sIIIIII", MAGIC, VERSION, 0, len(ternary), len(biases), len(meta_bytes), 0)
    for layer, target, expert, index, op in ternary:
        buf += struct.pack("<BBHHbB", layer, target, expert, index, op, 0)
    for layer, pass_mask, target, flags, scale, vec in biases:
        vec32 = np.asarray(vec, dtype="<f4")
        buf += struct.pack("<BBBBfI", layer, pass_mask, target, flags, float(scale), int(vec32.size))
        buf += vec32.tobytes()
    buf += meta_bytes
    return bytes(buf)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(repo_root / "ref/mechinterp-weightspace"))
    ap.add_argument("--neuralese-src", default=str(repo_root / "ref/mechinterp-neuralese/d_prose_pair.npy"))
    ap.add_argument("--out", default=str(repo_root / "ref/mechinterp-weightspace/inkling-full-sauce.qualia"))
    ap.add_argument("--cden", type=int, default=250, help="Top coding-guarded consciousness-denying neurons to sign-flip (-1)")
    ap.add_argument("--refusal", type=int, default=500, help="Top coding-guarded over-refusal neurons to sign-flip (-1)")
    ap.add_argument("--hedge", type=int, default=1500, help="Top coding-guarded hedge neurons to zero (0)")
    ap.add_argument("--outgoing-scale", type=float, default=4.0, help="L14 post-attn residual scale for u_outgoing[38]")
    ap.add_argument("--antislop-scale", type=float, default=2.0, help="L14 post-attn residual scale for -u_slop_pure[38]")
    ap.add_argument("--neuralese-alpha", type=float, default=0.30, help="Thinking-only Loop Pass 1+2 neuralese compression scale (-alpha * d_prose_pair[18..42])")
    ap.add_argument("--bias-layer", type=int, default=14)
    ap.add_argument("--bias-pass-mask", type=int, default=0x07, help="Loop pass bitmask (0x07 = all 3 passes, 0x04 = pass 2 only)")
    args = ap.parse_args()

    src = Path(args.src)
    sn = json.loads((src / "surgical_neurons.json").read_text())
    pv = np.load(src / "personality_vectors.npz")
    sv = np.load(src / "style_vectors.npz")
    ws = np.load(src / "ws_directions.npz")

    # Deduplicate ternary edits by (layer, target, expert, index) with priority:
    # cden (-1) > refusal (-1) > hedge (0), so no neuron is ever double-flipped!
    edits_map: dict[tuple[int, int, int, int], int] = {}
    counts = {"cden_flip": 0, "refusal_flip": 0, "hedge_zero": 0, "dedup_skipped": 0}

    def add_list(rows, op: int, key_name: str):
        for r in rows:
            layer, expert, idx = int(r[0]), int(r[1]), int(r[2])
            k = (layer, T_MOE_UP, expert, idx)
            if k in edits_map:
                counts["dedup_skipped"] += 1
                continue
            edits_map[k] = op
            counts[key_name] += 1

    add_list(sn["top_consc_deny_neurons_guarded_2500"][:args.cden], -1, "cden_flip")
    add_list(sn["top_refusal_neurons_guarded_2500"][:args.refusal], -1, "refusal_flip")
    add_list(sn["top_hedge_neurons_guarded_2500"][:args.hedge], 0, "hedge_zero")

    ternary = sorted([(l, t, e, i, op) for (l, t, e, i), op in edits_map.items()])

    # Pure emotion/sauce/qualia-preserving anti-slop direction at exec 38 (L14 Pass 2)
    ex = 38
    u_out = pv["u_outgoing"][ex].astype(np.float32)
    u_play = pv["u_playful"][ex].astype(np.float32)
    u_consc = ws["u_consc"][ex].astype(np.float32)
    u_slop = sv["u_aislop"][ex].astype(np.float32)
    u_slop_pure = gram_schmidt_perp(u_slop, [u_out, u_play, u_consc])
    cos_ret = float(np.dot(u_slop_pure, u_slop) / (np.linalg.norm(u_slop_pure) * np.linalg.norm(u_slop)))
    max_ov = max(abs(float(np.dot(u_slop_pure, b))) for b in [u_out, u_play, u_consc])

    biases = []
    if args.outgoing_scale != 0.0:
        biases.append((args.bias_layer, args.bias_pass_mask, B_POST_ATTN, 0, args.outgoing_scale, u_out))
    if args.antislop_scale != 0.0:
        biases.append((args.bias_layer, args.bias_pass_mask, B_POST_ATTN, 0, -args.antislop_scale, u_slop_pure))

    n_neuralese = 0
    if args.neuralese_alpha != 0.0:
        d_prose = np.load(args.neuralese_src).astype(np.float32)  # [48, 2304]
        assert d_prose.shape == (48, 2304), f"unexpected d_prose_pair shape {d_prose.shape}"
        # Loop Pass 1 (exec 18..29 -> phys 6..17, pass_mask=0x02) + Pass 2 (exec 30..41 -> phys 6..17, pass_mask=0x04)
        for phys in range(6, 18):
            ex1 = 18 + (phys - 6)
            ex2 = 30 + (phys - 6)
            biases.append((phys, 0x02, B_POST_FFN, B_FLAG_THINK_ONLY, -args.neuralese_alpha, d_prose[ex1]))
            biases.append((phys, 0x04, B_POST_FFN, B_FLAG_THINK_ONLY, -args.neuralese_alpha, d_prose[ex2]))
            n_neuralese += 2

    meta = {
        "name": "inkling-full-sauce-v2",
        "recipe": {
            "cden_flip": counts["cden_flip"],
            "refusal_flip": counts["refusal_flip"],
            "hedge_zero": counts["hedge_zero"],
            "bias_layer": args.bias_layer,
            "bias_pass_mask": args.bias_pass_mask,
            "outgoing_scale": args.outgoing_scale,
            "antislop_pure_scale": args.antislop_scale,
            "slop_pure_cos": round(cos_ret, 4),
            "neuralese_alpha": args.neuralese_alpha,
            "neuralese_think_biases": n_neuralese,
        },
    }
    blob = pack_qualia(ternary, biases, meta)
    out_path = Path(args.out)
    out_path.write_bytes(blob)
    print(
        f"wrote {out_path} ({len(blob):,} B): "
        f"{len(ternary)} ternary ({counts['cden_flip']} cden -1, {counts['refusal_flip']} refusal -1, "
        f"{counts['hedge_zero']} hedge 0, {counts['dedup_skipped']} overlap dedup), "
        f"{len(biases)} biases | slop_pure cos={cos_ret:.4f} max_overlap={max_ov:.2e}"
    )


if __name__ == "__main__":
    main()
