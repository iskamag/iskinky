#!/usr/bin/env python3
"""TRUE oracle page checks on one fold-oracle dump (k=16).

(a) existing chrono 32-token pages, top-16 by exact 128D softmax mass, per-group RR, fold OFF
(b) regrouped balanced semantic pages (balanced 128D L2 k-d split of d>=1024 keys, 32/page),
    top-16 by exact mass, per-group RR, fold OFF
(c) (a) + per-token fold (own q_t & sink)
(d) (b) + per-token fold

RR = the engine's flat-E8 round-robin: rank units per head, then h=0,1,2 repeatedly, dedup.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fold_oracle as fo  # noqa: E402
from sparse_arm_table import exact_row, kl_region, region_masks, relres, sel_of  # noqa: E402


def exact_weights(a, cfg, row):
    """Per-key exact weights [n,3] and page masses [n_pages,3] per group (sink token included)."""
    pos = cfg["P"] + row
    q, r = fo.q_scaled(a, row), fo.r_scaled(a, row)
    ws, lets, pms = [], [], []
    for g in range(fo.NKV):
        let, k, v = fo.kv_rows(a, g, 0, pos + 1)
        s = fo.scores(a, row, g, pos, let, k, q, r)
        m0 = np.maximum(s.max(0), 0.0)
        w = np.exp(s - m0)
        l = np.exp(-m0) + w.sum(0)
        w = w / l[None, :]
        pm = np.zeros((int(let[-1] // 32) + 1, 3))
        np.add.at(pm, let // 32, w)
        ws.append(w); lets.append(let); pms.append(pm)
    return ws, lets, pms


def rr_top(scores, k=16):
    order = [np.argsort(-s) for s in scores]
    ptr = [0, 0, 0]
    chosen, used = [], set()
    while len(chosen) < k:
        progressed = False
        for h in range(3):
            while ptr[h] < len(order[h]) and int(order[h][ptr[h]]) in used:
                ptr[h] += 1
            if ptr[h] < len(order[h]) and len(chosen) < k:
                u = int(order[h][ptr[h]])
                ptr[h] += 1
                chosen.append(u)
                used.add(u)
                progressed = True
            if len(chosen) >= k:
                break
        if not progressed:
            break
    return chosen


def balanced_split(x, leaf=32):
    """Balanced 128D L2 split: recurse on the max-variance dim at the median until <= leaf rows."""
    out, stack = [], [np.arange(len(x))]
    while stack:
        idx = stack.pop()
        if len(idx) <= leaf:
            out.append(idx)
            continue
        xi = x[idx]
        d = int(xi.var(0).argmax())
        mid = len(idx) // 2
        part = np.argpartition(xi[:, d], mid)
        stack.append(idx[part[:mid]])
        stack.append(idx[part[mid:]])
    return out


def oracle_masks(a, cfg, row, tag, ws, lets, pms, cand_end):
    """Per-group key mask for (a)/(b); returns (masks, picked pages/groups per group)."""
    pos, head = cfg["P"] + row, cfg["sink"]
    masks, picks = [], []
    for g in range(fo.NKV):
        let = lets[g]
        keep = (let // 32 < head) | ((pos - let) < 1024)       # sink + recent always kept
        if tag == "a":
            cand = np.arange(head, cand_end)
            pick = rr_top([pms[g][cand, h] for h in range(3)], 16)
            keep = keep | np.isin(let // 32, cand[pick])
            picks.append(cand[pick].tolist())
        else:
            far = (pos - let) >= 1024
            leaves = balanced_split(a["_K"][g][let[far]], 32)
            mass = np.stack([[ws[g][far][leaf, h].sum() for leaf in leaves] for h in range(3)])
            pick = rr_top([mass[h] for h in range(3)], 16)
            sel = np.zeros(len(let), bool)
            idx = np.where(far)[0]
            for u in pick:
                sel[idx[leaves[u]]] = True
            keep = keep | sel
            picks.append([lets[g][idx[leaves[u]]].tolist() for u in pick])
        masks.append(keep)
    return masks, picks


def listed(a, cfg, row, masks, folds=None):
    pos = cfg["P"] + row
    sb = row // cfg["sb_len"]
    total, head, recent = int(a["spans"][sb][2]), cfg["sink"], cfg["recent"]
    q, r = fo.q_scaled(a, row), fo.r_scaled(a, row)
    m = np.zeros((fo.NKV, 3, 4))
    o = np.zeros((fo.NH, fo.HD))
    for g in range(fo.NKV):
        let, k, v = fo.kv_rows(a, g, 0, pos + 1)
        keep = masks[g]
        s = fo.scores(a, row, g, pos, let[keep], k[keep], q, r)
        vv, pp = v[keep], let[keep] // 32
        if folds is None:
            m0 = np.maximum(s.max(0), 0.0)
            w = np.exp(s - m0)
            l = np.exp(-m0) + w.sum(0)
            pw, bg, zero = w / l[None, :], np.zeros(3), np.exp(-m0) / l
            oo = (w.T @ vv) / l[:, None]
        else:
            lb, vb = folds[g]
            m0, l, oo = fo.online(s, vv)
            m2 = np.maximum(m0, lb)
            w_old = np.where(m0 == -np.inf, 0.0, np.exp(m0 - m2))
            w_bg = np.exp(np.where(np.isfinite(lb), lb, -1e30) - m2)
            l2 = l * w_old + w_bg
            pw = np.exp(s - m2) / l2[None, :]
            bg = w_bg / l2
            zero = np.exp(-m2) / l2
            oo = (oo * w_old[:, None] + w_bg[:, None] * vb) / l2[:, None]
        sink, rec, far = region_masks(pp, head, total, recent)
        for h in range(3):
            m[g, h, 0] = pw[sink, h].sum()
            m[g, h, 1] = pw[rec, h].sum()
            m[g, h, 2] = pw[far, h].sum() + bg[h]
            m[g, h, 3] = zero[h]
        o[g * 3:g * 3 + 3] = oo
    return m, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=pathlib.Path, default=pathlib.Path("target/mi/o31k_flat16_L23"))
    ap.add_argument("--rows", default="0,15,200,511")
    args = ap.parse_args()
    a, cfg = fo.load(args.dir)
    state_row, _ = fo.fold_ctx(a, cfg, float(os.environ.get("INK_PROTO_MGF_C", "0.25")))
    rows = [int(x) for x in args.rows.split(",")]
    print(f"{args.dir}  layer {cfg['ip']} slot {a['slot']} P={cfg['P']} T={cfg['T']} "
          f"k={cfg['topk']} recent={cfg['recent']}")
    hdr = f"{'row':>4} {'pos':>6}  {'a KL':>8} {'a rr':>7}  {'b KL':>8} {'b rr':>7}  {'c KL':>8} {'c rr':>7}  {'d KL':>8} {'d rr':>7}"
    print(hdr)
    agg = {k: {"kl": [], "rr": []} for k in ("a", "b", "c", "d")}
    recs = {"a": [], "b": []}
    for row in rows:
        sb = row // cfg["sb_len"]
        folds = state_row(row, sb)["row"]
        ws, lets, pms = exact_weights(a, cfg, row)
        m_ex, o_ex = exact_row(a, cfg, row)
        total, head = int(a["spans"][sb][2]), cfg["sink"]
        cand_end = max(head, total - cfg["recent"])
        flat = sel_of(a, sb)
        line = {}
        for tag, key in (("a", "a"), ("b", "b")):
            masks, picks = oracle_masks(a, cfg, row, tag, ws, lets, pms, cand_end)
            m, o = listed(a, cfg, row, masks)
            line[key] = (kl_region(m_ex, m).mean(), relres(o, o_ex))
            m, o = listed(a, cfg, row, masks, folds)
            line["c" if tag == "a" else "d"] = (kl_region(m_ex, m).mean(), relres(o, o_ex))
            # flat k=16 candidate recall vs this oracle (per group, then mean)
            rr = []
            for g in range(fo.NKV):
                fc = {p for p in flat[g] if head <= p < cand_end}
                if tag == "a":
                    oc = set(picks[g])
                    rr.append(len(fc & oc) / max(len(fc), 1))
                else:
                    bkeys = set().union(*[set(x) for x in picks[g]]) if picks[g] else set()
                    fkeys = set(lets[g][np.isin(lets[g] // 32, list(fc))].tolist()) if fc else set()
                    rr.append(len(bkeys & fkeys) / max(len(bkeys), 1))
            recs[tag].append(float(np.mean(rr)))
        for k, (kl, rr) in line.items():
            agg[k]["kl"].append(kl); agg[k]["rr"].append(rr)
        print(f"{row:4d} {cfg['P'] + row:6d}  {line['a'][0]:8.4f} {line['a'][1]:7.4f}  "
              f"{line['b'][0]:8.4f} {line['b'][1]:7.4f}  {line['c'][0]:8.4f} {line['c'][1]:7.4f}  "
              f"{line['d'][0]:8.4f} {line['d'][1]:7.4f}")
    print()
    for k in ("a", "b", "c", "d"):
        kl, rr = np.array(agg[k]["kl"]), np.array(agg[k]["rr"])
        print(f"({k}) KL mean={kl.mean():.4f}  relres mean={rr.mean():.4f}")
    print(f"\nflat k=16 rec@16 vs (a) = {np.mean(recs['a']):.3f}   vs (b) = {np.mean(recs['b']):.3f}")


if __name__ == "__main__":
    sys.exit(main())
