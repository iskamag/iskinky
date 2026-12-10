#!/usr/bin/env python3
"""QK_CLIP saturation in a fold-oracle dump.

The attention kernels cap both vectors at QK_CLIP: keys at write (k = k_pre * clamp(QK_CLIP/|k_pre|))
and queries at read (q = q_in * qclip * clamp(QK_CLIP/|q_in|) * tau / sqrt(HD)). Stored keys are
therefore post-clip; this script reports how often the key cap binds and how wide the sub-clip tail is,
plus the query-side cap.

    uv run --with numpy python3 tools/qk_clip_norms.py target/mi/fold_oracle_prod ...
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fold_oracle as fo  # noqa: E402


def report(d: pathlib.Path):
    a, cfg = fo.load(d)
    clip = fo.QK_CLIP
    kv = a["kv"]                                   # [pages, n_full, 2, NKV, 32, HD]
    k = kv[:, :, 0].astype(np.float64)
    n = np.sqrt((k * k).sum(-1))                   # [pages, n_full, NKV, 32]
    q = a["q"].reshape(cfg["T"], fo.NH, fo.HD).astype(np.float64) * a["qclip"].reshape(1, fo.NH, fo.HD)
    qn = np.sqrt((q * q).sum(-1))                  # [T, NH], post-qclip, pre-cap
    pct = (0, 0.1, 1, 5, 10, 25, 50, 75, 95, 99, 99.9, 100)
    print(f"\n=== {d}  layer {cfg['ip']} slot {a['slot']}  QK_CLIP={clip:.6f} ===")
    print(f"keys: {n.size} = {n.shape[1]} slots x {n.shape[2]} groups x {n.shape[0] * 32} positions")
    print("  ||k|| percentiles: " + " ".join(f"p{p}={np.percentile(n, p):.4f}" for p in pct))
    print("  frac ||k|| >= 0.98/0.99/0.999/1.0 x CLIP: "
          + "/".join(f"{np.mean(n >= t * clip - 1e-3):.4f}" for t in (0.98, 0.99, 0.999, 1.0)))
    print("  per-group sat(>=.999 clip): "
          + " ".join(f"g{g}={np.mean(n[:, :, g] >= 0.999 * clip):.3f}" for g in range(fo.NKV)))
    print("  per-slot  sat(>=.999 clip): "
          + " ".join(f"s{s}={np.mean(n[:, s] >= 0.999 * clip):.3f}" for s in range(n.shape[1])))
    print(f"queries: {qn.size} (row, head) pairs, post-qclip, pre-cap")
    print("  ||q|| percentiles: " + " ".join(f"p{p}={np.percentile(qn, p):.3f}" for p in pct))
    print(f"  frac ||q|| > CLIP (cap active): {np.mean(qn > clip):.4f}"
          f"   frac ||q|| < 0.5*CLIP: {np.mean(qn < 0.5 * clip):.4f}"
          f"   mean cap factor: {np.mean(np.minimum(1.0, clip / qn)):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=pathlib.Path)
    for d in ap.parse_args().dirs:
        report(d)


if __name__ == "__main__":
    sys.exit(main())
