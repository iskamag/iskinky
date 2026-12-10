#!/usr/bin/env python3
"""Offline arm table: sparse selection / fold vs exact dense attention at a long prefix.

Reads the `fold_oracle` dumps produced at one prefix P and chunk T, one per
(layer, selector/k) configuration, and computes, per (row, KV group, head):

    KL_region = KL( exact [sink | recent | far] mass || arm [sink | recent | far] mass )

The arm's far mass is its selected far pages plus the fold's background token (fold-on arms);
unselected pages are simply absent. This keeps the KL finite for fold-off arms and makes the
missed far mass visible. Also reports the attention-output relres and the p95 head KL.

Expected dump names under --root (L = physical layer):
    o31k_flat16_L{L}  o31k_flat32_L{L}  o31k_flat64_L{L}  o31k_subq16_L{L}

Run:
    uv run --with numpy python3 tools/sparse_arm_table.py --root target/mi --prefix o31k
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fold_oracle as fo  # noqa: E402

ARMS = ("1 flat16", "2 subq16", "3 perfold16", "4 sb16", "5 recent16", "6 cosmean16",
        "7 flat32", "7 recent32", "7 flat64", "7 recent64")


def read_manifest(d: pathlib.Path):
    cfg, shapes = {}, {}
    for line in (d / "manifest.txt").read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "cfg":
            for i in range(1, len(p), 2):
                cfg[p[i]] = int(p[i + 1])
        else:
            shapes[p[0]] = tuple(int(x) for x in p[2:])
    cfg["_shapes"] = shapes
    return cfg


def load_light(d: pathlib.Path):
    """Small arrays only: sel / n_sel / stein / tcut / spans (not the 1 GiB kv)."""
    cfg = read_manifest(d)
    out = {"cfg": cfg}
    for name, dt in (("sel.u32", "<u4"), ("n_sel.u32", "<u4"), ("spans.u32", "<u4"),
                     ("tcut.f32", "<f4"), ("stein.u8", "u1")):
        p = d / name
        if p.exists():
            out[name.split(".")[0]] = np.fromfile(p, dtype=dt)
    for name in ("sel", "n_sel", "spans", "tcut", "stein"):
        f = name + (".u32" if name in ("sel", "n_sel", "spans") else ".f32" if name == "tcut" else ".u8")
        if name in out:
            out[name] = out[name].reshape(cfg["_shapes"][f])
    if "stein" in out:
        out["stein"] = out["stein"].view("<f4")
    return out


def sel_of(a, sb):
    n = int(a["n_sel"][sb])
    return [a["sel"][sb, g, :n].tolist() for g in range(a["sel"].shape[1])]


def region_masks(pages, head, total, recent):
    sink = pages < head
    rec = pages >= total - recent
    far = ~(sink | rec)
    return sink, rec, far


def exact_row(a, cfg, row):
    pos, sb = cfg["P"] + row, row // cfg["sb_len"]
    total, head, recent = int(a["spans"][sb][2]), cfg["sink"], cfg["recent"]
    q, r = fo.q_scaled(a, row), fo.r_scaled(a, row)
    m = np.zeros((fo.NKV, 3, 4))
    o = np.zeros((fo.NH, fo.HD))
    for g in range(fo.NKV):
        let, k, v = fo.kv_rows(a, g, 0, pos + 1)
        s = fo.scores(a, row, g, pos, let, k, q, r)
        # engine tile starts at `m=0, l=1`: the attention-sink token (score 0, v=0)
        m0 = np.maximum(s.max(0), 0.0)
        w = np.exp(s - m0)
        l = np.exp(-m0) + w.sum(0)
        w /= l[None, :]
        zero = np.exp(-m0) / l
        sink, rec, far = region_masks(let // 32, head, total, recent)
        for h in range(3):
            m[g, h, 0], m[g, h, 1], m[g, h, 2], m[g, h, 3] = \
                w[sink, h].sum(), w[rec, h].sum(), w[far, h].sum(), zero[h]
        o[g * 3:g * 3 + 3] = w.T @ v
    return m, o


def arm_row(a, cfg, row, sel, folds=None):
    """Listed attention over `sel[g]`; `folds[g] = (l_bg, v_bg)` adds the background token."""
    pos, sb = cfg["P"] + row, row // cfg["sb_len"]
    total, head, recent = int(a["spans"][sb][2]), cfg["sink"], cfg["recent"]
    q, r = fo.q_scaled(a, row), fo.r_scaled(a, row)
    m = np.zeros((fo.NKV, 3, 4))
    o = np.zeros((fo.NH, fo.HD))
    for g in range(fo.NKV):
        pages = np.asarray(sel[g], dtype=np.int64)
        let, k, v = fo.kv_rows(a, g, 0, pos + 1)
        keep = np.isin(let // 32, pages)
        s = fo.scores(a, row, g, pos, let[keep], k[keep], q, r)
        vv, pp = v[keep], (let[keep] // 32)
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


def kl_region(m_ex, m_arm):
    pe = np.clip(m_ex, 0.0, None)
    pa = np.clip(m_arm, 1e-12, None)
    return np.where(pe > 0.0, pe * np.log(pe / pa), 0.0).sum(-1)   # [g, 3]


def relres(o_arm, o_ex):
    return float(np.linalg.norm(o_arm - o_ex) / (np.linalg.norm(o_ex) + 1e-30))


def qnorms(a, row):
    q = a["q"][row].reshape(fo.NH, fo.HD).astype(np.float64) * a["qclip"].reshape(fo.NH, fo.HD)
    return np.sqrt((q * q).sum(1))


def page_mean(a, g, page):
    return a["_K"][g, page * fo.KV_PAGE:(page + 1) * fo.KV_PAGE].mean(0)


def cosine_page_sel(a, cfg, row, k):
    """Top-k candidate pages by spherical page-mean score, round-robin balanced over the 3 heads."""
    sb = row // cfg["sb_len"]
    total, head, recent = int(a["spans"][sb][2]), cfg["sink"], cfg["recent"]
    cand_end = max(head, total - recent)
    cand = list(range(head, cand_end))
    q = fo.q_scaled(a, row)
    out = []
    for g in range(fo.NKV):
        if not cand:
            out.append([])
            continue
        m = np.stack([page_mean(a, g, p) for p in cand])
        mn = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-30)
        score = np.empty((3, len(cand)))
        for h in range(3):
            qh = q[g * 3 + h]
            score[h] = mn @ (qh / (np.linalg.norm(qh) + 1e-30))
        order = [np.argsort(-score[h]) for h in range(3)]
        ptr = [0, 0, 0]
        chosen, used = [], set()
        target = min(k, len(cand))
        while len(chosen) < target:
            progressed = False
            for h in range(3):
                while ptr[h] < len(order[h]) and int(order[h][ptr[h]]) in used:
                    ptr[h] += 1
                if ptr[h] < len(order[h]) and len(chosen) < target:
                    c = int(order[h][ptr[h]])
                    ptr[h] += 1
                    chosen.append(cand[c])
                    used.add(c)
                    progressed = True
                if len(chosen) >= target:
                    break
            if not progressed:
                break
        out.append(sorted(set(range(0, head)) | set(chosen) | set(range(cand_end, total))))
    return out


def recent_sel(a, cfg, row, k):
    sb = row // cfg["sb_len"]
    total, head, recent = int(a["spans"][sb][2]), cfg["sink"], cfg["recent"]
    cand_end = max(head, total - recent)
    lo = max(head, cand_end - k)
    pages = list(range(0, head)) + list(range(lo, cand_end)) + list(range(cand_end, total))
    return [pages for _ in range(fo.NKV)]


def evaluate_layer(base_dir: pathlib.Path, root: pathlib.Path, prefix: str, layer: int, stride: int):
    a, cfg = fo.load(base_dir)
    light = {name: load_light(root / f"{prefix}_{name}_L{layer}")
             for name in ("subq16", "flat32", "flat64")}
    head, recent = cfg["sink"], cfg["recent"]
    sub = dict(a)
    sub["sel"] = light["subq16"]["sel"]
    sub["n_sel"] = light["subq16"]["n_sel"]
    sub["stein"] = light["subq16"]["stein"]
    sub["tcut"] = light["subq16"]["tcut"]
    state_row, _ = fo.fold_ctx(sub, cfg, float(os.environ.get("INK_PROTO_MGF_C", "0.25")))

    rows = list(range(0, cfg["T"], stride))
    res = {name: {"kl": [], "rr": [], "mass": [], "q": []} for name in ARMS}
    rec_subq, sel_frac, mass_ex = [], [], []
    for row in rows:
        sb = row // cfg["sb_len"]
        m_ex, o_ex = exact_row(a, cfg, row)
        mass_ex.append(m_ex.mean(1))
        qn = qnorms(a, row)
        sb_folds = [fo.parse_stein(sub["stein"][sb][g]) for g in range(fo.NKV)]
        row_folds = state_row(row, sb)["row"]
        sels = {
            "1 flat16": sel_of(a, sb),
            "2 subq16": [light["subq16"]["sel"][sb, g, :int(light["subq16"]["n_sel"][sb])].tolist() for g in range(fo.NKV)],
            "3 perfold16": [light["subq16"]["sel"][sb, g, :int(light["subq16"]["n_sel"][sb])].tolist() for g in range(fo.NKV)],
            "4 sb16": [light["subq16"]["sel"][sb, g, :int(light["subq16"]["n_sel"][sb])].tolist() for g in range(fo.NKV)],
            "5 recent16": recent_sel(a, cfg, row, 16),
            "6 cosmean16": cosine_page_sel(a, cfg, row, 16),
            "7 flat32": light["flat32"]["sel"][sb, :, :int(light["flat32"]["n_sel"][sb])].tolist(),
            "7 recent32": recent_sel(a, cfg, row, 32),
            "7 flat64": light["flat64"]["sel"][sb, :, :int(light["flat64"]["n_sel"][sb])].tolist(),
            "7 recent64": recent_sel(a, cfg, row, 64),
        }
        for name in ARMS:
            folds = None
            if name == "3 perfold16":
                folds = row_folds
            elif name == "4 sb16":
                folds = sb_folds
            m_arm, o_arm = arm_row(a, cfg, row, sels[name], folds)
            res[name]["kl"].extend(kl_region(m_ex, m_arm).reshape(-1).tolist())
            res[name]["rr"].append(relres(o_arm, o_ex))
            res[name]["mass"].append(m_arm.mean(1))     # [g, region] -> mean over g
            res[name]["q"].extend(qn.tolist())  # kl_region is [g,3] -> g-major, h inside
        # SubQ2 recall of the oracle semantic set
        oracle = sels["6 cosmean16"]
        sq = sels["2 subq16"]
        rec_subq.append(np.mean([len(set(sq[g]) & set(oracle[g])) / max(len(oracle[g]), 1) for g in range(fo.NKV)]))
        cand_end = max(head, int(a["spans"][sb][3]))
        sel_frac.append(np.mean([sum(1 for p in sq[g] if head <= p < cand_end) / max(1, cand_end - head) for g in range(fo.NKV)]))
    return cfg, res, np.mean(rec_subq), np.mean(sel_frac), np.asarray(mass_ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("target/mi"))
    ap.add_argument("--prefix", default="o31k")
    ap.add_argument("--layers", default="5,11,17,23")
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    agg = {name: {"kl": [], "rr": [], "mass": [], "q": []} for name in ARMS}
    recs, fracs = [], []
    for L in layers:
        d = args.root / f"{args.prefix}_flat16_L{L}"
        cfg, res, rec, frac, me = evaluate_layer(d, args.root, args.prefix, L, args.stride)
        print(f"\n=== layer {L} slot {cfg.get('slot', '?')} P={cfg['P']} T={cfg['T']} "
              f"k={cfg['topk']} recent={cfg['recent']} rows={len(range(0, cfg['T'], args.stride))} ===")
        print(f"{'arm':12s} {'KL mean':>10} {'KL p95':>10} {'relres':>8}")
        for name in ARMS:
            kl, rr = np.array(res[name]["kl"]), np.array(res[name]["rr"])
            print(f"{name:12s} {kl.mean():10.4f} {np.percentile(kl, 95):10.4f} {rr.mean():8.4f}")
            for k in ("kl", "rr", "mass", "q"):
                agg[name][k].append(res[name][k])
        print(f"SubQ2 rec@16 (vs cosmean16) = {rec:.3f}   selected candidates/n_cand = {frac:.3f}")
        agg.setdefault("_exact_mass", []).append(me)
        recs.append(rec); fracs.append(frac)
    print("\n=== aggregate ===")
    print(f"{'arm':12s} {'KL mean':>10} {'KL p95':>10} {'relres':>8} {'relres p95':>10}")
    for name in ARMS:
        kl = np.concatenate([np.asarray(x) for x in agg[name]["kl"]])
        rr = np.concatenate([np.asarray(x) for x in agg[name]["rr"]])
        print(f"{name:12s} {kl.mean():10.4f} {np.percentile(kl, 95):10.4f} {rr.mean():8.4f} "
              f"{np.percentile(rr, 95):10.4f}")
    print(f"\nSubQ2 rec@16 mean (cosmean16) = {np.mean(recs):.3f}   selected candidates/n_cand = {np.mean(fracs):.3f}")
    me = np.concatenate(agg["_exact_mass"])
    print("exact mass sink/recent/far/sinktok = "
          + "/".join(f"{100 * me[:, :, i].sum() / me.sum():.1f}%" for i in range(4)))
    # mass and quartiles for arms 1 and 3
    for name in ("1 flat16", "3 perfold16"):
        mass = np.concatenate([np.asarray(x) for x in agg[name]["mass"]])  # [rows, g, region]
        kl = np.concatenate([np.asarray(x) for x in agg[name]["kl"]])
        qn = np.concatenate([np.asarray(x) for x in agg[name]["q"]])
        print(f"\n{name}: mass sink/recent/far/sinktok = "
              + "/".join(f"{100 * mass[:, :, i].sum() / mass.sum():.1f}%" for i in range(4)))
        for i, (lo, hi) in enumerate(zip(np.percentile(qn, [0, 25, 50, 75]),
                                         np.percentile(qn, [25, 50, 75, 100]))):
            m = (qn >= lo) & (qn <= hi if i == 3 else qn < hi)
            print(f"  ||q|| Q{i + 1} [{lo:.2f},{hi:.2f}]: KL={kl[m].mean():.4f}")


if __name__ == "__main__":
    sys.exit(main())
