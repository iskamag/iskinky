#!/usr/bin/env python3
"""Does a rank-r PCA key reconstruction reproduce exact dense attention?

Reads one or more `fold_oracle` dumps (tests/paged_core/fold_oracle.rs) and, per (slot, g),
fits the top-r PCA basis of the stored keys on the prefix rows, then evaluates held-out chunk
queries with the engine's exact score (qclip/tau/sink/rel-bias):

    q.k  vs  q.mu + (U^T q).(U^T (k - mu))

and reports the softmax KL over the full causal prefix, plus the attention-output relative
error. q.mu is constant across keys, so it cancels in the softmax; the approximation is exactly
the projection of every key onto the top-r key subspace.

Run (host, OpenBLAS wheel):
    uv run --with numpy python3 tools/pca_key_kl.py target/mi/fold_oracle_prod \
        target/mi/fold_oracle_L5 target/mi/fold_oracle_L11 target/mi/fold_oracle_L17
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fold_oracle as fo  # noqa: E402


def fit_basis(kv, slot: int, fit_rows: int):
    """Per KV group: (mu, Vt) of the top-128 key covariance on rows `[:fit_rows]`."""
    out = []
    for g in range(fo.NKV):
        k = kv[:, slot, 0, g].reshape(-1, fo.HD).astype(np.float64)[:fit_rows]
        mu = k.mean(0)
        _, _, vt = np.linalg.svd(k - mu, full_matrices=False)
        out.append((mu, vt))
    return out


def spectrum(kv, slot: int, fit_rows: int):
    """Mean-over-groups cumulative variance and eigenvalue spectrum."""
    cum, evs = [], []
    for g in range(fo.NKV):
        k = kv[:, slot, 0, g].reshape(-1, fo.HD).astype(np.float64)[:fit_rows]
        ev = np.linalg.svd(k - k.mean(0), compute_uv=False) ** 2
        ev = ev / ev.sum()
        cum.append(np.cumsum(ev))
        evs.append(ev)
    return np.mean(cum, 0), np.mean(evs, 0)


def evaluate(a, cfg, basis, rank: int, rows: np.ndarray):
    kls, rels = [], []
    p = cfg["P"]
    for row in rows:
        pos = p + row
        q = fo.q_scaled(a, row)
        r = fo.r_scaled(a, row)
        o_exact = np.zeros((fo.NH, fo.HD))
        o_pca = np.zeros((fo.NH, fo.HD))
        for g in range(fo.NKV):
            let, k, v = fo.kv_rows(a, g, 0, pos + 1)
            mu, vt = basis[g]
            u = vt[:rank].T
            k_hat = mu + ((k - mu) @ u) @ u.T
            se = fo.scores(a, row, g, pos, let, k, q, r)
            sp = fo.scores(a, row, g, pos, let, k_hat, q, r)
            m = se.max(0)
            pe = np.exp(se - m)
            pe /= pe.sum(0)[None, :]
            mp = sp.max(0)
            pp = np.exp(sp - mp)
            pp /= pp.sum(0)[None, :]
            pe = np.clip(pe, 1e-300, None)
            pp = np.clip(pp, 1e-300, None)
            kls.extend((pe * (np.log(pe) - np.log(pp))).sum(0).tolist())
            o_exact[g * 3:g * 3 + 3] = pe.T @ v
            o_pca[g * 3:g * 3 + 3] = pp.T @ v
        rels.append(float(np.linalg.norm(o_pca - o_exact) / (np.linalg.norm(o_exact) + 1e-30)))
    return np.asarray(kls), np.asarray(rels)


def run_dir(d: pathlib.Path, ranks, stride: int, fit: str, max_rows: int):
    a, cfg = fo.load(d)
    p, t = cfg["P"], cfg["T"]
    slot = int(a["slot"])
    n_pos = a["kv"].shape[0] * fo.KV_PAGE
    fit_rows = p if fit == "prefix" else n_pos
    basis = fit_basis(a["kv"], slot, fit_rows)
    cum, ev = spectrum(a["kv"], slot, fit_rows)
    rows = np.arange(0, t, stride)[:max_rows]
    print(f"\n=== {d}  layer {cfg['ip']} slot {slot}  P={p} T={t} rows={len(rows)} fit={fit} ===")
    print("var captured: " + "  ".join(f"r={r} {cum[r - 1]:.4f}" for r in ranks if r <= fo.HD))
    print("  eig[36:44] (slot/g mean): " + " ".join(f"{x:.2e}" for x in ev[36:44]))
    print(f"{'r':>4}  {'attnKL mean':>12} {'p95':>10} {'max':>10}  {'o relres':>9} {'max':>8}")
    all_kl = []
    for r in ranks:
        kl, rel = evaluate(a, cfg, basis, r, rows)
        all_kl.append(kl)
        print(f"{r:4d}  {kl.mean():12.3e} {np.percentile(kl, 95):10.3e} {kl.max():10.3e}"
              f"  {rel.mean():9.4f} {rel.max():8.4f}")
    return all_kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=pathlib.Path)
    ap.add_argument("--ranks", default="32,40,48,64,96,128")
    ap.add_argument("--stride", type=int, default=4, help="evaluate every Nth chunk row (default 4)")
    ap.add_argument("--max-rows", type=int, default=128)
    ap.add_argument("--fit", choices=("prefix", "all"), default="prefix",
                    help="fit on the dumped prefix (held-out chunk) or on all dumped rows")
    args = ap.parse_args()
    ranks = [int(x) for x in args.ranks.split(",") if x and int(x) <= fo.HD]
    for d in args.dirs:
        run_dir(d, ranks, args.stride, args.fit, args.max_rows)


if __name__ == "__main__":
    sys.exit(main())
