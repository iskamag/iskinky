#!/usr/bin/env python3
"""Mass-fold oracle: float64 analysis of one real sparse-prefill chunk.

Reads the dump written by `tests/paged_core/fold_oracle.rs` and:
  1. reproduces the engine's listed (selected pages + ProtoMem fold) attention output from the dump
     and compares it with the probed `attn_z` (validates q/K/V/rel-bias/sink/scale reconstruction).
     The engine's fold cadence comes from the manifest (`cadence row|sb`): `row` is the fused
     per-row fold the tile evaluates from the atoms (no per-sub-block `SteinTok` exists), `sb` the
     legacy `SteinTok` table. `--cadence` overrides the record.
  2. computes exact attention over every stored key;
  3. decomposes the fold error: l_bg mass bias, v_bg direction, T_cut binding, prototype
     contamination (selected pages counted in the background), per-row vs per-sub-block query.
  4. when `proto_state_pre.u8` (the state the chunk's `k_proto_eval_b` actually saw) or
     `proto_state.u8` is present, evaluates the exact `k_proto_eval_b` formula at every row from
     the raw `ProtoHeadState` and measures what a per-row (or per-4/8-token) fold would buy over
     the production one-fold-per-16-token-query, incl. an `mgf_c` / `T_cut` sweep and an
     exact-mass / exact-v_bg ablation.

Run:
    uv run --with numpy python3 tools/fold_oracle.py [--dir target/mi/fold_oracle] [--grid]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

QK_CLIP = 22.627416610717773
REL_CLIP = 8.0
QSCALE = 0.08838834764831845
HD, NH, NKV, NREL, EXT = 128, 24, 8, 16, 1024

# `ProtoHeadState` / `k_proto_eval_b` constants (`src/hip_e8.hip`, `src/proto_mem.rs`).
PROTO_K = 64
PROTO_SK = 64.0
PROTO_SV = 128.0
PROTO_SK2 = 16.0
PROTO_MASS_CAP = 1048576.0
KV_PAGE = 32
STATE_DT = np.dtype([
    ("M_tot", "<u4"), ("pad", "<u4", (3,)),
    ("cnt", "<u4", (PROTO_K,)),
    ("sum_k", "<i4", (PROTO_K, HD)),
    ("sum_k2", "<u4", (PROTO_K, HD)),
    ("sum_v", "<i4", (PROTO_K, HD)),
])
STATE_DT_LEGACY = np.dtype([
    ("M_tot", "<u8"), ("pad", "<u8"),
    ("cnt", "<u8", (PROTO_K,)),
    ("sum_k", "<i8", (PROTO_K, HD)),
    ("sum_k2", "<i8", (PROTO_K, HD)),
    ("sum_v", "<i8", (PROTO_K, HD)),
])


def load(d: pathlib.Path):
    a, cfg = {}, {}
    for line in (d / "manifest.txt").read_text().splitlines():
        p = line.split()
        if p[0] == "cfg":
            for i in range(1, len(p), 2):
                v = p[i + 1]
                cfg[p[i]] = int(v) if v.lstrip("-").isdigit() else v
            continue
        name, dtype = p[0], p[1]
        shape = tuple(int(x) for x in p[2:])
        dt = {"f32": "<f4", "u32": "<u4", "u16": "<u2", "u8": "u1"}[dtype]
        v = np.fromfile(d / name, dtype=dt)
        a[name.split(".")[0]] = v if name.startswith("proto.") else v.reshape(shape)
    a["kv"] = a["kv"].view("<f2")  # stored as raw f16 bit patterns
    if "stein" in a:
        a["stein"] = a["stein"].view("<f4")  # [n_sb][NKV][388 floats]
    # `proto_state_pre` is the state `k_proto_eval_b` actually saw for the chunk (the chunk's own
    # pages are only accumulated by `paged_finish_prefill_on` afterwards); prefer it when present.
    state_name = "proto_state_pre" if "proto_state_pre" in a else ("proto_state" if "proto_state" in a else None)
    if state_name is not None:
        raw = np.ascontiguousarray(a[state_name]).reshape(-1)
        dt = STATE_DT if a[state_name].shape[-1] == STATE_DT.itemsize else STATE_DT_LEGACY
        assert raw.size % dt.itemsize == 0, "proto_state shape vs ProtoHeadState"
        a["state"] = raw.view(dt)
        a["state_name"] = state_name
    a["slot"] = cfg.get("slot", 0)
    if "tcut_all" in a:
        slot0 = int(a["slot0"][0])
        a["tcut"] = a["tcut_all"][slot0:slot0 + a["stein"].shape[0]]  # per-sub-block view
        del a["tcut_all"]
    a["cfg_pos"] = cfg["P"]
    a["cadence"] = cfg.get("cadence", "sb")   # dumps before the fused fold never recorded one
    if "kv" in a:
        a["_K"], a["_V"] = prep_kv(a)
    return a, cfg


def q_scaled(a, row):
    """[NH, HD] query exactly as the kernel uses it: qclip * clamp(QK_CLIP/|q|) * tau / sqrt(128)."""
    q = a["q"][row].reshape(NH, HD).astype(np.float64) * a["qclip"].reshape(NH, HD)
    tot = (q * q).sum(1)
    f = np.clip(QK_CLIP / (np.sqrt(tot) + 1e-6), 0.0, 1.0) * float(a["tau"][row]) * QSCALE
    return q * f[:, None]


def r_scaled(a, row):
    r = a["rel"][row].reshape(NH, NREL).astype(np.float64) * a["relclip"].reshape(NH, NREL)
    rn = (r * r).sum(1)
    f = np.clip(REL_CLIP / (np.sqrt(rn) + 1e-6), 0.0, 1.0) * float(a["tau"][row])
    return r * f[:, None]


def prep_kv(a):
    """[NKV, n_pages*32, HD] float64 K/V of the target slot, position-indexed (cached)."""
    kv = a["kv"][:, a["slot"]].astype(np.float64)   # [n_pages, 2, NKV, 32, HD]
    k = kv[:, 0].transpose(1, 0, 2, 3).reshape(NKV, -1, HD)
    v = kv[:, 1].transpose(1, 0, 2, 3).reshape(NKV, -1, HD)
    return k, v


def kv_rows(a, g, lo, hi):
    hi = min(hi, a["kv"].shape[0] * 32)
    idx = np.arange(lo, hi)
    if "_K" in a:
        return idx, a["_K"][g, lo:hi], a["_V"][g, lo:hi]
    pg, off = idx // 32, idx % 32
    s = a.get("slot", 0)
    return idx, a["kv"][pg, s, 0, g, off].astype(np.float64), a["kv"][pg, s, 1, g, off].astype(np.float64)


def scores(a, row, g, pos, let, k, q=None, r=None):
    """[n,3] scores = q.k - sink + relbias(dist<EXT), matching `k_attn_b_tile_t`."""
    q = q_scaled(a, row) if q is None else q
    r = r_scaled(a, row) if r is None else r
    s = k @ q[g * 3:g * 3 + 3].T
    s -= a["sink"][row, g * 3:g * 3 + 3].astype(np.float64)[None, :]
    dist = pos - let
    near = dist < EXT
    if near.any():
        s[near] += (r[g * 3:g * 3 + 3] @ a["relbias"][dist[near]].T).T
    return s


def online(s, v, m=None, l=None, o=None):
    """Causal-free online softmax over the supplied keys (all already <= pos). m=0,l=1 baseline."""
    if m is None:
        m, l, o = np.zeros(3), np.ones(3), np.zeros((3, HD))
    for c0 in range(0, s.shape[0], 2048):
        sc = s[c0:c0 + 2048]
        mx = np.maximum(m, sc.max(0))
        w = np.exp(sc - mx[None, :])
        o = o * np.exp(m - mx)[:, None] + w.T @ v[c0:c0 + 2048]
        l = l * np.exp(m - mx) + w.sum(0)
        m = mx
    return m, l, o


def fold(m, l, o, lb, vb):
    m2 = np.maximum(m, lb)
    w_old = np.where(m == -np.inf, 0.0, np.exp(m - m2))
    w_bg = np.exp(lb - m2)
    return m2, l * w_old + w_bg, o * w_old[:, None] + w_bg[:, None] * vb


def parse_stein(raw):
    f = np.asarray(raw, dtype=np.float64).reshape(-1)
    return f[0:3], f[4:4 + 3 * HD].reshape(3, HD)


def page_mask(let, pages):
    return np.isin(let // 32, np.asarray(sorted(set(int(p) for p in pages)), dtype=np.int64))


def sel_of(a, sb):
    """Engine page lists of prefill sub-block `sb`: `[NKV][n_sel]`."""
    return a["sel"][sb].reshape(NKV, -1)[:, : int(a["n_sel"][sb])]


def q_nat_kernel(a, row):
    """[NH,HD] query in `k_proto_eval_b`'s float32 arithmetic (qclip * clamp(QK_CLIP/|q|) * tau / sqrt(128))."""
    q32 = a["q"][row].reshape(NH, HD).astype(np.float32) * a["qclip"].reshape(NH, HD).astype(np.float32)
    tot = (q32 * q32).sum(1, dtype=np.float32)
    clip = np.clip(np.float32(QK_CLIP) / (np.sqrt(tot, dtype=np.float32) + np.float32(1e-6)),
                   np.float32(0.0), np.float32(1.0))
    f = (clip * np.float32(a["tau"][row]) * np.float32(QSCALE)).astype(np.float64)
    return q32.astype(np.float64) * f[:, None]


def engine_cadence(a, override):
    return override or a.get("cadence", "sb")


def engine_folds(a, state_row, row, sb):
    """The engine's own fold at `row`: per-row from the state (fused cadence) or the dumped SteinTok."""
    if state_row is None:
        return [parse_stein(a["stein"][sb][g]) for g in range(NKV)]
    return state_row(row, sb)["row"]


def eff_ratio_of(st, n_cand, top_k):
    """`k_proto_eval_b`'s prefill mass clamp: never extrapolate past the accumulated mass."""
    m_tot = float(st["M_tot"])
    m_bg = float((n_cand - top_k) * KV_PAGE) if n_cand > top_k else 0.0
    if m_tot <= 0.0 or m_bg <= 0.0:
        return 0.0
    return min(min(m_bg, m_tot), PROTO_MASS_CAP) / m_tot


# The engine evaluates from `ProtoAtomFull` (normalized fp16 mu_k/mu_v/var + exact count), so the
# reconstruction rounds the same quantities; `--i64-state` restores the pre-atom exact-state path.
FP16_ATOMS = True


def state_fold(st, qn, sink, tcut, eff_ratio, mgf_c, mgf="mgf", use_tcut=True):
    """Float64 `k_proto_eval_b` for one row: `(l_bg[3], v_bg[3][HD])`; `-inf` heads are disabled."""
    lb = np.full(3, -np.inf)
    vb = np.zeros((3, HD))
    if not eff_ratio > 0.0:
        return lb, vb
    cnt = st["cnt"].astype(np.float64)
    live = cnt > 0.0
    cnt = cnt[live]
    if cnt.size == 0:
        return lb, vb
    legacy = st["sum_k"].dtype == np.int64
    sk = 65536.0 if legacy else PROTO_SK
    sv = 65536.0 if legacy else PROTO_SV
    sk2 = 256.0 if legacy else PROTO_SK2
    mk = st["sum_k"][live].astype(np.float64) * ((1.0 / sk) / cnt)[:, None]
    mk2 = st["sum_k2"][live].astype(np.float64) * ((1.0 / sk2) / cnt)[:, None]
    mv = st["sum_v"][live].astype(np.float64) * ((1.0 / sv) / cnt)[:, None]
    var = np.maximum(0.0, mk2 - mk * mk)
    if FP16_ATOMS:
        mk = mk.astype(np.float16).astype(np.float64)
        mv = mv.astype(np.float16).astype(np.float64)
        var = var.astype(np.float16).astype(np.float64)
    log_w = np.log(cnt * eff_ratio)
    for h in range(3):
        q = qn[h]
        dot = mk @ q
        qvk = np.maximum(0.0, var @ (q * q))
        if mgf == "off":
            corr = np.zeros_like(qvk)
        elif mgf == "gauss":
            corr = 0.5 * qvk
        else:
            corr = mgf_c * np.log1p(0.5 * qvk / mgf_c)
        sc = dot + corr
        if use_tcut:
            sc = np.minimum(sc, tcut[h])
        logit = sc + log_w - sink[h]
        mm = logit.max()
        w = np.exp(logit - mm)
        sw = w.sum()
        lb[h] = mm + np.log(sw)
        vb[h] = (w @ mv) / sw
    return lb, vb


def exact_comp(a, row, sel, q=None, r=None):
    """Per group `(logZ, v_mean)` over the keys the listed tile does not score (the fold's ideal)."""
    pos = a["cfg_pos"] + row
    q = q_scaled(a, row) if q is None else q
    r = r_scaled(a, row) if r is None else r
    out = []
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        keep = ~page_mask(let, sel[g])
        let, k, v = let[keep], k[keep], v[keep]
        if let.size == 0:
            out.append((np.full(3, -np.inf), np.zeros((3, HD))))
            continue
        s = scores(a, row, g, pos, let, k, q, r)
        mm = s.max(0)
        w = np.exp(s - mm)
        sw = w.sum(0)
        out.append((mm + np.log(sw), (w.T @ v) / sw[:, None]))
    return out


def far_agg(a, row, sel, q=None, r=None):
    """Per group `(logZ, v_mean)` of the unselected **far** keys (`pos - let >= EXT`, the NoPE regime),
    plus the exact all-keys logZ and the unselected-far token count."""
    pos = a["cfg_pos"] + row
    q = q_scaled(a, row) if q is None else q
    r = r_scaled(a, row) if r is None else r
    out = []
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        s = scores(a, row, g, pos, let, k, q, r)
        mm = s.max(0)
        w = np.exp(s - mm)
        z_all = mm + np.log(w.sum(0))
        keep = ((pos - let) >= EXT) & ~page_mask(let, sel[g])
        z, vv = _agg(s[keep], v[keep])
        out.append((z_all, z, vv, int(keep.sum())))
    return out


def _agg(s, v):
    if s.shape[0] == 0:
        return np.full(3, -np.inf), np.zeros((3, HD))
    mm = s.max(0)
    w = np.exp(s - mm)
    sw = w.sum(0)
    return mm + np.log(sw), (w.T @ v) / sw[:, None]


def listed_base(a, row, sel, q=None, r=None):
    """Per group `(m, l, o)` of the selected pages' online softmax (before the fold)."""
    pos = a["cfg_pos"] + row
    q = q_scaled(a, row) if q is None else q
    r = r_scaled(a, row) if r is None else r
    out = []
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        sm = page_mask(let, sel[g])
        s = scores(a, row, g, pos, let[sm], k[sm], q, r)
        out.append(online(s, v[sm]))
    return out


def apply_fold(base, folds):
    """Normalized attention output after folding `folds[g] = (l_bg, v_bg)` into each group."""
    out = np.zeros((NH, HD))
    for g, (m, l, o) in enumerate(base):
        lb, vb = folds[g]
        live = lb > -1e20
        if live.any():
            m2 = np.where(live, np.maximum(m, lb), m)
            w_old = np.where(m == -np.inf, 0.0, np.exp(m - m2))
            w_bg = np.where(live, np.exp(np.where(live, lb, 0.0) - m2), 0.0)
            l = l * w_old + w_bg
            o = o * w_old[:, None] + w_bg[:, None] * vb
        out[g * 3:g * 3 + 3] = o / l[:, None]
    return out


def run_listed_fold(a, row, sel, folds, q=None, r=None):
    """Listed attention with `folds[g] = (l_bg, v_bg)`, folded per head exactly like `k_attn_b_tile_t`."""
    return apply_fold(listed_base(a, row, sel, q, r), folds)


def run_listed(a, row, sel, sb, folds=None):
    """Engine-shaped listed attention; `folds[g] = (l_bg, v_bg)` overrides the dumped `SteinTok`."""
    pos = a["cfg_pos"] + row
    out = np.zeros((NH, HD))
    q, r = q_scaled(a, row), r_scaled(a, row)
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        sel_mask = page_mask(let, sel[g])
        s = scores(a, row, g, pos, let[sel_mask], k[sel_mask], q, r)
        m, l, o = online(s, v[sel_mask])
        lb, vb = parse_stein(a["stein"][sb][g]) if folds is None else folds[g]
        if np.isfinite(lb).all():
            m, l, o = fold(m, l, o, lb, vb)
        out[g * 3:g * 3 + 3] = o / l[:, None]
    return out


def run_exact(a, row, far_only=False):
    pos = a["cfg_pos"] + row
    out = np.zeros((NH, HD))
    q, r = q_scaled(a, row), r_scaled(a, row)
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        if far_only:
            keep = pos - let >= EXT
            let, k, v = let[keep], k[keep], v[keep]
        s = scores(a, row, g, pos, let, k, q, r)
        m, l, o = online(s, v)
        out[g * 3:g * 3 + 3] = o / l[:, None]
    return out


def far_stats(a, row, sel, q=None, r=None):
    """Per group: exact far log Z / v mean over all far keys and over unselected far keys."""
    pos = a["cfg_pos"] + row
    q = q_scaled(a, row) if q is None else q
    r = r_scaled(a, row) if r is None else r
    res = []
    for g in range(NKV):
        let, k, v = kv_rows(a, g, 0, pos + 1)
        far = pos - let >= EXT
        selm = page_mask(let, sel[g])
        s = scores(a, row, g, pos, let, k, q, r)
        for mask, tag in ((far, "far"), (far & ~selm, "far_unsel")):
            if not mask.any():
                res.append((tag, g, None, None, 0))
                continue
            sm = s[mask]
            mm = sm.max(0)
            w = np.exp(sm - mm)
            res.append((tag, g, np.log(w.sum(0)) + mm, (w.T @ v[mask]) / w.sum(0)[:, None], int(mask.sum())))
    return res


def relres(rep, exact):
    return float(np.linalg.norm(exact - rep) / (np.linalg.norm(exact) + 1e-9))


def fold_ctx(a, cfg, mgf_c):
    """`state_row(row, sb)` -> all state-fold variants at `row` (cached), plus per-group eff_ratio."""
    slot, top_k, head = a["slot"], cfg["topk"], cfg["sink"]
    st_all = a["state"]

    def state_of(g):
        return st_all[slot * NKV + g]

    def tcut_of(sb, g):
        tc = a["tcut"][sb][g].astype(np.float64)
        return np.where(np.isfinite(tc), tc, 1e30)

    def eff_of(sb, g):
        n_cand = max(0, int(a["spans"][sb][3]) - head)
        return eff_ratio_of(state_of(g), n_cand, min(top_k, n_cand))

    cache = {}

    def state_row(row, sb):
        if row in cache:
            return cache[row]
        qn = q_nat_kernel(a, row)
        sink = a["sink"][row].astype(np.float64)
        fl = {"row": [], "row_mgf0": [], "row_gauss": [], "row_notcut": []}
        for g in range(NKV):
            args = (state_of(g), qn[g * 3:g * 3 + 3], sink[g * 3:g * 3 + 3],
                    tcut_of(sb, g), eff_of(sb, g), mgf_c)
            fl["row"].append(state_fold(*args))
            fl["row_mgf0"].append(state_fold(*args, mgf="off"))
            fl["row_gauss"].append(state_fold(*args, mgf="gauss"))
            fl["row_notcut"].append(state_fold(*args, use_tcut=False))
        cache[row] = fl
        return fl

    return state_row, eff_of


def rowfold_analysis(a, cfg, mgf_c):
    """Per-row `k_proto_eval_b` from the raw `ProtoHeadState` vs one fold per 16-token sub-block."""
    t_len, n_sb, sb_len = cfg["T"], cfg["n_sb"], cfg["sb_len"]
    slot = a["slot"]
    st_all = a["state"]
    state_row, _ = fold_ctx(a, cfg, mgf_c)
    m_tot = int(st_all[slot * NKV]["M_tot"])
    print(f"\nproto state `{a.get('state_name', '?')}`: M_tot={m_tot} tok ({m_tot // KV_PAGE} pages), "
          f"mgf_c={mgf_c:g}")

    # ---- validate the state formula against the engine's own SteinTok at the scoring rows ----
    if engine_cadence(a, None) == "row":
        print("\nengine cadence is per-row: the tile evaluates the atoms itself (no `SteinTok` to check)")
    else:
        print("\nper-row `k_proto_eval_b` reconstruction of the dumped SteinTok (sub-block scoring rows):")
        dl, dv = [], []
        for sb in range(n_sb):
            row = min((sb + 1) * sb_len, t_len) - 1
            fr = state_row(row, sb)["row"]
            for g in range(NKV):
                lb_s, vb_s = parse_stein(a["stein"][sb][g])
                lb, vb = fr[g]
                both = np.isneginf(lb) & np.isneginf(lb_s)
                dl.append(0.0 if both.all() else float(np.max(np.abs(np.where(both, 0.0, lb - lb_s)))))
                dv.append(float(np.linalg.norm(vb - vb_s) / (np.linalg.norm(vb_s) + 1e-12)))
        print(f"  max |dl_bg|={max(dl):.2e}   max rel|dv_bg|={max(dv):.2e}   heads={len(dl)}   "
              f"=> formula {'OK' if max(dl) < 2e-3 and max(dv) < 2e-3 else 'MISMATCH'}")

    # ---- every row of the chunk ----
    variants = ["sb", "row", "row4", "row8", "row_mgf0", "row_gauss", "row_notcut",
                "row_mass", "row_v", "row_both", "sel"]
    err = {v: [] for v in variants}
    lg = {"sb": [], "row": []}
    cos = {"sb": [], "row": []}
    mass = {"sb": [], "row": []}
    none_fold = [(np.full(3, -np.inf), np.zeros((3, HD))) for _ in range(NKV)]
    for row in range(t_len):
        sb = row // sb_len
        sel = sel_of(a, sb)
        ex = run_exact(a, row)
        base = listed_base(a, row, sel)
        comp = exact_comp(a, row, sel)
        fr = state_row(row, sb)
        f8 = state_row(min((row // 8) * 8 + 7, t_len - 1), sb)["row"]
        f4 = state_row(min((row // 4) * 4 + 3, t_len - 1), sb)["row"]
        sb_folds = engine_folds(a, state_row, min((sb + 1) * sb_len, t_len) - 1, sb)
        reps = {
            "sb": apply_fold(base, sb_folds),
            "row": apply_fold(base, fr["row"]),
            "row4": apply_fold(base, f4),
            "row8": apply_fold(base, f8),
            "row_mgf0": apply_fold(base, fr["row_mgf0"]),
            "row_gauss": apply_fold(base, fr["row_gauss"]),
            "row_notcut": apply_fold(base, fr["row_notcut"]),
            "sel": apply_fold(base, none_fold),
            "row_mass": apply_fold(base, [(comp[g][0], fr["row"][g][1]) for g in range(NKV)]),
            "row_v": apply_fold(base, [(fr["row"][g][0], comp[g][1]) for g in range(NKV)]),
            "row_both": apply_fold(base, [(comp[g][0], comp[g][1]) for g in range(NKV)]),
        }
        for v in variants:
            err[v].append(relres(reps[v], ex))
        for tag, folds in (("sb", sb_folds), ("row", fr["row"])):
            for g in range(NKV):
                z, vv = comp[g]
                lb, vb = folds[g]
                for h in range(3):
                    if np.isfinite(z[h]) and lb[h] > -1e20:
                        lg[tag].append(float(lb[h] - z[h]))
                        mass[tag].append(float(np.exp(lb[h] - z[h])))
                        cos[tag].append(float(np.dot(vb[h], vv[h]) /
                                              (np.linalg.norm(vb[h]) * np.linalg.norm(vv[h]) + 1e-12)))

    # ---- report ----
    ends = [row for row in range(t_len) if row % sb_len == sb_len - 1]
    print("\nfold variant                    relres(mean)  median   sb-end rows")
    names = {
        "sb": "engine (1 SteinTok / 16 tok)", "row": "per-row state fold", "row4": "per-4-token fold",
        "row8": "per-8-token fold", "row_mgf0": "per-row, MGF off (c=0)", "row_gauss": "per-row, MGF=0.5*qvk",
        "row_notcut": "per-row, no T_cut", "row_mass": "per-row + exact mass",
        "row_v": "per-row + exact v_bg", "row_both": "per-row + exact mass + v_bg",
        "sel": "selected pages only",
    }
    for v in variants:
        e = np.array(err[v])
        ee = e[ends].mean()
        print(f"  {names[v]:32s} {e.mean():8.4f}  {np.median(e):7.4f}   {ee:8.4f}")
    e_sb, e_row, e_sel = (np.array(err[v]) for v in ("sb", "row", "sel"))
    print(f"\nper-row beats the engine fold on {int((e_row < e_sb).sum())}/{t_len} rows; "
          f"per-row beats no fold on {int((e_row < e_sel).sum())}/{t_len}; "
          f"engine fold beats no fold on {int((e_sb < e_sel).sum())}/{t_len}")

    print("\nmass / direction vs the exact unselected complement (per row, per head, finite folds):")
    for tag in ("sb", "row"):
        if lg[tag]:
            print(f"  {tag:3s}: l_bg-exact mean={np.mean(lg[tag]):+.3f} std={np.std(lg[tag]):.3f}  "
                  f"mass ratio median={np.median(mass[tag]):.3f}  v_bg cos mean={np.mean(cos[tag]):.3f}")

    pos = np.arange(t_len) % sb_len
    print("\nrelres by position inside the 16-token sub-block (fold query is the sb's last row):")
    print("  pos  " + " ".join(f"{p:6d}" for p in range(sb_len)))
    for v, name in (("sb", "engine"), ("row", "per-row"), ("sel", "no fold")):
        e = np.array(err[v])
        print(f"  {name:5s}" + " ".join(f"{e[pos == p].mean():6.3f}" for p in range(sb_len)))


def out_err(lb, vb, z, vv):
    """Per head `|| exp(l_bg) v_bg - exp(logZ) v || / || exp(logZ) v ||` (inf where the fold is off)."""
    e = np.full(3, np.inf)
    for h in range(3):
        if not (lb[h] > -1e20) or not np.isfinite(z[h]):
            continue
        w, w_exact = np.exp(lb[h]), np.exp(z[h])
        den = w_exact * np.linalg.norm(vv[h])
        if den > 0.0:
            e[h] = np.linalg.norm(w * vb[h] - w_exact * vv[h]) / den
    return e


def longrange_analysis(a, cfg, mgf_c):
    """Long-range (`d >= EXT`, NoPE) fold quality vs the exact unselected-far aggregate.

    The fold is designed for the position-free far field; near keys (`d < EXT`) are supposed to be
    run densely. This measures the fold's aggregate output error there, with the mass model both as
    the engine sets it (all unselected candidates) and corrected to the far-unselected token count,
    and the far-unselected share of the exact output (the ceiling on any far-fold improvement)."""
    t_len, sb_len = cfg["T"], cfg["sb_len"]
    state_row, _ = fold_ctx(a, cfg, mgf_c)
    slot, head = a["slot"], cfg["sink"]
    st_all = a["state"]
    variants = ["engine", "row", "row_far", "dir", "dir_far", "mass_far"]
    names = {
        "engine": "engine (per-16, engine mass)", "row": "per-row, engine mass",
        "row_far": "per-row, far-mass corrected", "dir": "engine mass + exact direction",
        "dir_far": "far mass + exact direction", "mass_far": "far mass, engine direction",
    }
    err = {v: [] for v in variants}
    row_err = {v: [] for v in variants}
    lg, mass, cos, share = [], [], [], []
    for row in range(t_len):
        sb = row // sb_len
        sel = sel_of(a, sb)
        fr = state_row(row, sb)["row"]
        sb_folds = engine_folds(a, state_row, min((sb + 1) * sb_len, t_len) - 1, sb)
        qn = q_nat_kernel(a, row)
        sink = a["sink"][row].astype(np.float64)
        far = far_agg(a, row, sel)
        per_row = {v: [] for v in variants}
        for g in range(NKV):
            z_all, z, vv, n_far = far[g]
            st = st_all[slot * NKV + g]
            tc = a["tcut"][sb][g].astype(np.float64)
            tc = np.where(np.isfinite(tc), tc, 1e30)
            m_tot = float(st["M_tot"])
            eff_far = (min(min(float(n_far), m_tot), PROTO_MASS_CAP) / m_tot
                       if m_tot > 0.0 and n_far > 0 else 0.0)
            lb_far, vb_far = state_fold(st, qn[g * 3:g * 3 + 3], sink[g * 3:g * 3 + 3],
                                        tc, eff_far, mgf_c)
            lb_e, vb_e = fr[g]
            lb_s, vb_s = sb_folds[g]
            for tag, (lb, vb) in (("engine", (lb_s, vb_s)), ("row", (lb_e, vb_e)),
                                  ("row_far", (lb_far, vb_far)), ("dir", (z, vb_e)),
                                  ("dir_far", (z, vb_far)), ("mass_far", (lb_far, vv))):
                e = out_err(lb, vb, z, vv)
                err[tag].extend(e[np.isfinite(e)].tolist())
                per_row[tag].append(float(np.mean(e)))
            if np.isfinite(z).all() and np.isfinite(z_all).all():
                share.extend(np.exp(z - z_all).tolist())
            for h in range(3):
                if lb_far[h] > -1e20 and np.isfinite(z[h]):
                    lg.append(float(lb_far[h] - z[h]))
                    mass.append(float(np.exp(lb_far[h] - z[h])))
                    cos.append(float(np.dot(vb_far[h], vv[h]) /
                                     (np.linalg.norm(vb_far[h]) * np.linalg.norm(vv[h]) + 1e-12)))
        for v in variants:
            row_err[v].append(float(np.mean(per_row[v])))

    print(f"\nlong-range fold quality (`d >= {EXT}`, NoPE; exact unselected-far aggregate as reference):")
    print("  source                             output err mean   median")
    for v in variants:
        e = np.array(err[v])
        print(f"  {names[v]:34s} {e.mean():8.4f}  {np.median(e):7.4f}")
    e_far, e_eng = np.array(row_err["row_far"]), np.array(row_err["engine"])
    print(f"  per-row far-corrected beats the engine on {int((e_far < e_eng).sum())}/{t_len} rows")
    if share:
        print(f"\nfar-unselected share of the exact attention output: mean={100 * np.mean(share):.1f}% "
              f"median={100 * np.median(share):.1f}%  (ceiling on any far-fold improvement)")
    if lg:
        print(f"far-corrected mass: l_bg-exact mean={np.mean(lg):+.3f} std={np.std(lg):.3f}  "
              f"ratio median={np.median(mass):.3f}  v_bg cos mean={np.mean(cos):.3f}  heads={len(lg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="target/mi/fold_oracle")
    ap.add_argument("--grid", action="store_true", help="scan every row (slow) instead of sub-block ends")
    ap.add_argument("--all-heads", action="store_true", help="aggregate over solo-head and group stats")
    ap.add_argument("--mgf-c", type=float, default=None, help="override INK_PROTO_MGF_C (engine default 0.25)")
    ap.add_argument("--skip-rowfold", action="store_true", help="skip the per-row ProtoHeadState analysis")
    ap.add_argument("--i64-state", action="store_true", help="evaluate the fold from the exact i64 state (pre-atom)")
    ap.add_argument("--cadence", choices=["row", "sb"], default=None,
                    help="engine fold cadence to reconstruct (default: the dump's manifest record)")
    args = ap.parse_args()
    global FP16_ATOMS
    FP16_ATOMS = not args.i64_state
    a, cfg = load(pathlib.Path(args.dir))
    t_len, n_sb, sb_len = cfg["T"], cfg["n_sb"], cfg["sb_len"]
    cadence = engine_cadence(a, args.cadence)
    print(f"P={cfg['P']} T={t_len} top_k={cfg['topk']} sink={cfg['sink']} recent={cfg['recent']} "
          f"exec={cfg['exec']} slot={cfg['slot']} atoms={cfg['proto_atoms']} cadence={cadence}")

    rows = list(range(t_len)) if args.grid else [min((sb + 1) * sb_len, t_len) - 1 for sb in range(n_sb)]

    # ---- the engine's own fold of a row: per-row (fused, evaluated in the tile) or the dumped SteinTok ----
    mgf_c0 = args.mgf_c if args.mgf_c is not None else float(os.environ.get("INK_PROTO_MGF_C", "0.25"))
    state_row = fold_ctx(a, cfg, mgf_c0)[0] if ("state" in a and cadence == "row") else None

    # ---- 1. validate the dump against the engine ----
    eng = a["attn_z"].reshape(t_len, NH, HD).astype(np.float64)
    gate = 1.0 / (1.0 + np.exp(-a["gate"].reshape(t_len, NH, HD).astype(np.float64)))
    errs, rels = [], []
    for row in rows:
        sb = row // sb_len
        sel = a["sel"][sb].reshape(NKV, -1)[:, : int(a["n_sel"][sb])]
        rep = run_listed(a, row, sel, sb, engine_folds(a, state_row, row, sb) if cadence == "row" else None)
        mask = gate[row] > 1e-2
        d = np.abs(rep - eng[row] / np.maximum(gate[row], 1e-6))[mask]
        if d.size:
            errs.append(d.mean())
            rels.append(d.mean() / (np.abs(eng[row])[mask].mean() + 1e-9))
    print(f"oracle vs engine sparse output: mean|d|={np.mean(errs):.3e} "
          f"({100 * np.mean(rels):.2f}% of |o|), worst={np.max(errs):.3e}, rows={len(errs)}")
    if np.mean(rels) > 0.05:
        print("!! oracle does not reproduce the engine; fix the reconstruction before trusting the rest")

    # ---- 2. exact vs sparse + fold diagnostics at the sub-block scoring queries ----
    hdr = ("row   pos  relErr   farFrac  lgErr   vCos   bind  selFar")
    print("\n" + hdr)
    agg = {"err": [], "lg": [], "cos": [], "bind": [], "far": [], "lf": [], "nonfinite": 0}
    for row in rows:
        sb = row // sb_len
        sel = a["sel"][sb].reshape(NKV, -1)[:, : int(a["n_sel"][sb])]
        exact = run_exact(a, row)
        rep = run_listed(a, row, sel, sb, engine_folds(a, state_row, row, sb) if cadence == "row" else None)
        err = np.linalg.norm(exact - rep) / (np.linalg.norm(exact) + 1e-9)
        st = far_stats(a, row, sel)
        zf = {g: z for tag, g, z, v, n in st if tag == "far"}
        zu = {g: (z, v) for tag, g, z, v, n in st if tag == "far_unsel"}
        mass = np.mean([np.exp(zu[g][0] - zf[g]) for g in zu if zf[g] is not None]) if zu else 0.0
        lg, cos, bind = [], [], []
        for g in range(NKV):
            if g not in zu or zu[g][0] is None:
                continue
            za, va = zu[g]
            lb, vb = engine_folds(a, state_row, row, sb)[g]
            if not np.isfinite(lb).all():
                agg["nonfinite"] += 1
                continue
            lg.append(float(np.mean(lb - za)))
            cos.append(float(np.mean([np.dot(vb[h], va[h]) /
                                      (np.linalg.norm(vb[h]) * np.linalg.norm(va[h]) + 1e-12) for h in range(3)])))
            bind.append(float(np.mean(lb > a["tcut"][sb][g])))
            for h in range(3):
                agg["lf"].append(float(np.exp(lb[h] - za[h])))
        sel_pages = set(int(p) for g in range(NKV) for p in sel[g])
        far_sel = sum(1 for p in sel_pages if pos_far(cfg, row, p))
        print(f"{row:4d} {cfg['P'] + row:6d}  {err:6.3f}  {mass:7.3f}  {np.mean(lg):+7.3f} "
              f"{np.mean(cos):6.3f} {np.mean(bind):5.2f}  {far_sel}/{len(sel_pages)}")
        agg["err"].append(err)
        agg["lg"].extend(lg)
        agg["cos"].extend(cos)
        agg["bind"].extend(bind)
        agg["far"].append(mass)

    print(f"\nSUMMARY rows={len(agg['err'])}: relErr mean={np.mean(agg['err']):.4f} "
          f"(median {np.median(agg['err']):.4f}), farFrac mean={np.mean(agg['far']):.3f}")
    print(f"l_bg - exact-far-logZ: mean={np.mean(agg['lg']):+.3f} nats, "
          f"std={np.std(agg['lg']):.3f}; exp(l_bg)/exact mass ratio mean={np.mean(agg['lf']):.3f} "
          f"(median {np.median(agg['lf']):.3f})")
    print(f"v_bg cosine mean={np.mean(agg['cos']):.4f}; T_cut binding mean={np.mean(agg['bind']):.2f}; "
          f"non-finite folds={agg['nonfinite']}")

    # ---- 3. per-row spread inside each sub-block (cost of one SteinTok per 16 tokens) ----
    if not args.grid:
        print("\nsub-block query spread (per-token exact far logZ, nats):")
        for sb in range(n_sb):
            r0, r1 = sb * sb_len, min((sb + 1) * sb_len, t_len)
            zs = []
            for row in range(r0, r1):
                st = far_stats(a, row, a["sel"][sb].reshape(NKV, -1)[:, : int(a["n_sel"][sb])])
                zs.append(np.mean([z for tag, g, z, v, n in st if tag == "far_unsel" and z is not None]))
            print(f"  sb {sb:2d} rows {r0:3d}-{r1 - 1:3d}: far logZ span {np.ptp(zs):.3f} "
                  f"(first->last {zs[-1] - zs[0]:+.3f})")

    # ---- 4. per-row fold: what would a finer `SteinTok` cadence buy? ----
    if "state" in a and not args.skip_rowfold:
        mgf_c = args.mgf_c if args.mgf_c is not None else float(os.environ.get("INK_PROTO_MGF_C", "0.25"))
        rowfold_analysis(a, cfg, mgf_c)
        longrange_analysis(a, cfg, mgf_c)


def pos_far(cfg, row, page):
    return (cfg["P"] + row) - page * 32 >= EXT


if __name__ == "__main__":
    sys.exit(main())
