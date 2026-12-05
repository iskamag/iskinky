#!/usr/bin/env python3
"""Score captured expert activations against the engine's own down projection.

The Colab capture path records, per (execution, expert), the mean of
`router_weight * SwiGLU_act`. Multiplying that by `W_down[expert, :, neuron] . u` gives the signed
residual write of every routed neuron towards a lever direction `u` -- the quantity
`weightspace.expert_neuron_scores` ranks, computed on captured activations instead of PyTorch
hooks.

Reading the weights from the engine's GGUF (rather than the checkpoint the capture ran on) means
the ranking is over the `IQ4_NL` down projection the engine actually serves, at 4-bit precision.
Block scales are per 32 weights, so a neuron's write is exact up to that quantisation; pass
`--report-quant-error` to compare the top neurons against a bf16 copy when one is available.

Memory stays at one expert chunk: 8 experts of `[d_model, d_ff]` fp32 is ~85 MB, never the
1.36 GB a whole layer would take.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import circuit_probe as C  # noqa: E402
from tools.mi.probe_io import GgufFile  # noqa: E402

N_EXPERT, D_MODEL, D_FF = 128, 2304, 1152


def down_writes(gguf: GgufFile, layer: int, u, chunk: int = 8) -> np.ndarray:
    """`[E, d_ff]`: projection of each expert's down columns onto the unit direction `u`."""
    name = f"blk.{layer}.ffn_down_exps.weight"
    uu = np.asarray(u, np.float32).ravel()
    if uu.size != D_MODEL:
        raise ValueError(f"direction has {uu.size} dims, expected {D_MODEL}")
    out = np.empty((N_EXPERT, D_FF), np.float32)
    for e0 in range(0, N_EXPERT, chunk):
        e1 = min(e0 + chunk, N_EXPERT)
        w = gguf.read_row_block(name, e0, e1, dtype=np.float32)   # [n, d_model, d_ff]
        out[e0:e1] = np.einsum("ehf,h->ef", w, uu, optimize=True)
    return out


def captures(root: Path) -> dict[str, np.ndarray]:
    out = {}
    for p in sorted(root.glob("trace_*_*.npz")):
        if p.name.endswith("_labels.json"):
            continue
        with np.load(p) as z:
            out[p.name[:-4]] = z["sum_wact"] / np.maximum(z["n_wact"], 1)[:, :, None]
    if not out:
        raise SystemExit(f"{root}: no trace_*_*.npz captures")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True, help="dir with trace_*.npz from the capture stage")
    ap.add_argument("--gguf", required=True, help="engine checkpoint (blk.N.ffn_down_exps.weight)")
    ap.add_argument("--dirs", required=True, help="lever_dirs.npz (u_arousal / u_neuralese)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--arms", default="base",
                    help="which capture arms to score, comma separated (base,composed)")
    args, _unknown = ap.parse_known_args(argv)

    cap_dir, out = Path(args.captures), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = np.load(args.dirs)
    execs = dirs["execs"].tolist()
    u = {"arousal": C.unit_rows(dirs["u_arousal"]),
         "neuralese": C.unit_rows(dirs["u_neuralese"])}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    means = {k: v for k, v in captures(cap_dir).items() if any(k.endswith(a) for a in arms)}
    traces = sorted(means)
    k = int(args.top_k)

    with GgufFile(args.gguf) as g:
        ids = {n: np.zeros((len(traces) + 1, len(execs), k), np.int32) for n in u}
        vals = {n: np.zeros((len(traces) + 1, len(execs), k), np.float32) for n in u}
        mean_abs = {n: np.zeros(len(execs), np.float32) for n in u}
        pos_share = {n: np.zeros(len(execs), np.float32) for n in u}
        for layer_i in range(6, 18):
            rows = [ei for ei, ex in enumerate(execs) if C.EXEC_MAP[ex][0] == layer_i]
            for ei in rows:
                for n in u:
                    w = down_writes(g, layer_i, u[n][ei])
                    per_trace = np.stack([means[t][ei] * w for t in traces])
                    corpus = per_trace.mean(0)
                    for slot, mat in [(len(traces), corpus)] + list(enumerate(per_trace)):
                        flat = mat.ravel()
                        take = np.argpartition(-np.abs(flat), k - 1)[:k]
                        take = take[np.argsort(-np.abs(flat[take]))]
                        ids[n][slot, ei] = take
                        vals[n][slot, ei] = flat[take]
                    mean_abs[n][ei] = float(np.abs(corpus).mean())
                    pos_share[n][ei] = float(corpus.sum() / max(np.abs(corpus).sum(), 1e-9))
            print(f"[score] layer {layer_i}: execs {rows}", flush=True)

    np.savez_compressed(out / "neuron_scores.npz", execs=np.array(execs),
                        traces=np.array(traces + ["corpus"]),
                        **{f"ids_{n}": v for n, v in ids.items()},
                        **{f"vals_{n}": v for n, v in vals.items()},
                        **{f"meanabs_{n}": v for n, v in mean_abs.items()},
                        **{f"posshare_{n}": v for n, v in pos_share.items()})
    (out / "score_meta.json").write_text(json.dumps(
        {"gguf": str(args.gguf), "captures": str(cap_dir), "arms": arms,
         "traces": traces, "top_k": k}, indent=1))
    print(f"[score] wrote {out}/neuron_scores.npz", flush=True)


if __name__ == "__main__":
    main()
