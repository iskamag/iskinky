#!/usr/bin/env python3
"""Which page scorer loses the mass? Existing chrono 32-token pages, k=16, per-group RR.

Scorers (all on the same pages, no ballot carry):
  1 PageE8Desc v1 (WHT-8, 3 kb + 2 dl E8 stages, kb + |dl|)
  1b PageE8Desc v2 (CB1 + 4x sub-8 Haar 2+3 + 4x6-bit RMS spread, 96 B)
  2 exact unquantized kb_dot + |dl_dot| (k_bar, k_delta=hi-half minus lo-half)
  3 exact q.k_bar
  4 exact cosine q.(k_bar/|k_bar|)
  5 exact q.k_bar + beta*sqrt(q^2 . var_page), beta 1 / 2
  6 exact max over 4 x 8-token sub-page means q.k_sub8[s]

Selection is the engine's per-KV-group RR over the 3 heads (no ballot). The reference (a) is the
true top-16 by exact softmax mass over the same pages. KL is the 4-bucket [sink|recent|far|sinktok]
KL vs exact dense; relres is the listed output error (fold off).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fold_oracle as fo  # noqa: E402
from oracle_pages_check import exact_weights, listed, rr_top  # noqa: E402
from sparse_arm_table import exact_row, kl_region, relres, sel_of  # noqa: E402

SQ8 = 0.35355339059327376
IDX = np.arange(8)


def wht8(x):
    x = np.asarray(x, dtype=np.float64).copy()
    for off in (1, 2, 4):
        o = x[..., IDX ^ off]
        x = np.where((IDX & off) != 0, o - x, x + o)
    return x * SQ8


def popcount8(v):
    return np.array([bin(int(x)).count("1") for x in np.asarray(v).reshape(-1)], dtype=np.int64).reshape(np.shape(v))


def snap8(x):
    """Conway-Sloane E8 snap of [...,8] -> nearest root vector [...,8] (norm^2=2)."""
    ax = np.abs(x)
    neg = (x < 0).astype(np.int64)
    neg_mask = np.zeros(x.shape[:-1], np.int64)
    for s in range(8):
        neg_mask |= neg[..., s] << s
    sum_ax = ax.sum(-1)
    min_sub = ax.argmin(-1)
    max1_sub = ax.argmax(-1)
    max1_ax = np.take_along_axis(ax, max1_sub[..., None], -1)[..., 0]
    min_ax = np.take_along_axis(ax, min_sub[..., None], -1)[..., 0]
    odd = (popcount8(neg_mask) & 1) != 0
    h_mask = np.where(odd, neg_mask ^ (np.int64(1) << min_sub), neg_mask)
    dh = 0.5 * np.where(odd, sum_ax - 2.0 * min_ax, sum_ax)
    ax2 = ax.copy()
    np.put_along_axis(ax2, max1_sub[..., None], -np.inf, -1)
    max2_sub = ax2.argmax(-1)
    max2_ax = np.take_along_axis(ax2, max2_sub[..., None], -1)[..., 0]
    dd = max1_ax + max2_ax
    a = np.minimum(max1_sub, max2_sub)
    b = np.maximum(max1_sub, max2_sub)
    sa = (neg_mask >> a) & 1
    sb = (neg_mask >> b) & 1
    r = np.empty(x.shape, np.float64)
    for s in range(8):
        h = np.where(((h_mask >> s) & 1) != 0, -0.5, 0.5)
        d = np.where((s == a), 1.0 - 2.0 * sa, 0.0) + np.where((s == b), 1.0 - 2.0 * sb, 0.0)
        r[..., s] = np.where(dd > dh, d, h)
    return r


def e8_descs(kb, kd):
    """kb/kd [n,128] -> decoded kb_hat/dl_hat [n,128] after the exact encoder+decoder."""
    n = len(kb)

    def quant(res0, stages, delta=False):
        res = wht8(res0.reshape(n, 16, 8))     # encoder: WHT-8 per block
        roots, scales, mlts = [], [], []
        for s in range(stages):
            r = snap8(res)
            dot = (res * r).sum(-1)                      # [n,16]
            alpha = np.float16(dot.sum(-1) / 32.0).astype(np.float64)   # [n]
            if delta and s == 0:
                ratio = np.maximum((dot * 0.5) / np.maximum(np.abs(alpha)[:, None], 1e-20), 1e-20)
                code = np.clip(np.rint(np.log2(ratio)).astype(np.int64) + 3, 0, 7)
                ab = alpha[:, None] * (np.float64(1 << code) * 0.125)
                res = res - ab[..., None] * r
                mlts.append(code)
            else:
                res = res - alpha[:, None, None] * r
                if delta:
                    mlts.append(np.full((n, 16), 3, np.int64))
            roots.append(r); scales.append(alpha)
        w = np.zeros((n, 16, 8))
        for s, r in enumerate(roots):
            w += (scales[s][:, None, None] if not (delta and s == 0) else
                  scales[s][:, None, None] * (np.float64(1 << mlts[0]) * 0.125)[..., None]) * r
        return wht8(w).reshape(n, 128)

    kb_hat = quant(kb, 3, False)
    dl_hat = quant(kd, 2, True)
    return kb_hat, dl_hat


def e8_descs_v2(K_raw, sub, C=None, mu=None, gamma=0.85):
    """Scheme 2 `PageE8Desc` (96 B): CB1 + 2-stage kb_r + 3 Haar (dh, dl, dr) + 4x6-bit RMS spread."""
    n = len(sub)
    P = K_raw.reshape(n, 4, 8, 128)
    rms = np.sqrt(np.maximum(((P - sub[:, :, None, :]) ** 2).mean((2, 3)), 0.0))
    spr_q = np.clip(np.rint(rms / 0.05), 0, 63) * 0.05

    def q1(res):
        r = snap8(res)
        alpha = np.float16((res * r).sum((-2, -1)) / 32.0).astype(np.float64)
        return alpha[:, None, None] * r

    mu0 = np.zeros(128) if mu is None else mu
    sub_c = sub - mu0[None, None, :]
    kb_c = sub_c.mean(1)
    dh = (sub_c[:, 2] + sub_c[:, 3] - sub_c[:, 0] - sub_c[:, 1]) * 0.25
    dl = (sub_c[:, 1] - sub_c[:, 0]) * 0.5
    dr = (sub_c[:, 3] - sub_c[:, 2]) * 0.5
    if C is not None:
        dots = kb_c @ C.T
        idx = np.argmax(dots, axis=-1)
        sc = np.float16(np.maximum(np.take_along_axis(dots, idx[:, None], -1)[:, 0], 0.0)).astype(np.float64)
        cb_h = C[idx] * sc[:, None]
    else:
        cb_h = np.zeros_like(kb_c)
    w_kb = wht8((kb_c - cb_h).reshape(n, 16, 8))
    h0 = q1(w_kb)
    h1 = q1(w_kb - h0)
    kb_h = mu0[None, :] + cb_h + wht8(h0 + h1).reshape(n, 128)
    dh_h = gamma * wht8(q1(wht8(dh.reshape(n, 16, 8)))).reshape(n, 128)
    dl_h = gamma * wht8(q1(wht8(dl.reshape(n, 16, 8)))).reshape(n, 128)
    dr_h = gamma * wht8(q1(wht8(dr.reshape(n, 16, 8)))).reshape(n, 128)
    sub_hat = np.stack([kb_h - dh_h - dl_h, kb_h - dh_h + dl_h, kb_h + dh_h - dr_h, kb_h + dh_h + dr_h], axis=1)
    return sub_hat, spr_q


def page_feats(K, n_pages):
    P = K.reshape(n_pages, 32, 128)
    kb = P.mean(1)
    kd = (P[:, 16:].sum(1) - P[:, :16].sum(1)) / 32.0
    var = P.var(1)
    sub = P.reshape(n_pages, 4, 8, 128).mean(2)
    return kb, kd, var, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=pathlib.Path, default=pathlib.Path("target/mi/o31k_flat16_L23"))
    ap.add_argument("--rows", default="0,15,200,511")
    args = ap.parse_args()
    a, cfg = fo.load(args.dir)
    state_row, _ = fo.fold_ctx(a, cfg, float(os.environ.get("INK_PROTO_MGF_C", "0.25")))
    pcb_path = pathlib.Path("ref/inkling2-proto-cb.pcb")
    cb_all = None
    if pcb_path.exists():
        raw = pcb_path.read_bytes()
        _, ns, nkv, pk = struct.unpack_from("<4sIII", raw, 0)
        if int(a["slot"]) < ns and nkv == fo.NKV:
            cb_all = np.frombuffer(raw, dtype=np.float16, offset=16).reshape(ns, nkv, pk + 1, 128).astype(np.float64)
    n_pages = a["kv"].shape[0]
    feats = []
    for g in range(fo.NKV):
        kb, kd, var, sub = page_feats(a["_K"][g], n_pages)
        kb_hat, dl_hat = e8_descs(kb, kd)
        C = cb_all[int(a["slot"]), g, :-1] if cb_all is not None else None
        mu = cb_all[int(a["slot"]), g, -1] if cb_all is not None else None
        sub_v2, spr_v2 = e8_descs_v2(a["_K"][g], sub, C, mu)
        feats.append((kb, kd, var, sub, kb_hat, dl_hat, sub_v2, spr_v2))
    rows = [int(x) for x in args.rows.split(",")]
    print(f"{args.dir} layer {cfg['ip']} slot {a['slot']} P={cfg['P']} T={cfg['T']} k={cfg['topk']}")
    names = ["1 E8 v1", "1b E8 v2 sub8", "2 exact kb|dl", "3 q.kbar", "4 cosine", "5 ell b=1", "5 ell b=2", "6 sub8 max"]
    agg = {n: {"rec": [], "kl": [], "klf": [], "rr": []} for n in names}
    for row in rows:
        sb = row // cfg["sb_len"]
        pos = cfg["P"] + row
        total, head = int(a["spans"][sb][2]), cfg["sink"]
        cand_end = max(head, total - cfg["recent"])
        cand = np.arange(head, cand_end)
        ws, lets, pms = exact_weights(a, cfg, row)
        m_ex, o_ex = exact_row(a, cfg, row)
        folds = state_row(row, sb)["row"]
        qs = fo.q_scaled(a, row)
        # true mass oracle (a)
        a_pages = []
        for g in range(fo.NKV):
            pick = rr_top([pms[g][cand, h] for h in range(3)], 16)
            a_pages.append(cand[pick].tolist())
        for name in names:
            masks, recs = [], []
            for g in range(fo.NKV):
                kb, kd, var, sub, kb_hat, dl_hat, sub_v2, spr_v2 = feats[g]
                q = qs[g * 3:g * 3 + 3]
                qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-30)
                kn = kb / (np.linalg.norm(kb, axis=1, keepdims=True) + 1e-30)
                if name == "1 E8 v1":
                    sc = q @ kb_hat[cand].T + np.abs(q @ dl_hat[cand].T)
                elif name == "1b E8 v2 sub8":
                    qnorm = np.linalg.norm(q, axis=1, keepdims=True)
                    sc = np.max(np.stack([q @ sub_v2[cand, s].T + 0.20 * qnorm * spr_v2[cand, s][None, :] for s in range(4)]), axis=0)
                elif name == "2 exact kb|dl":
                    sc = q @ kb[cand].T + np.abs(q @ kd[cand].T)
                elif name == "3 q.kbar":
                    sc = q @ kb[cand].T
                elif name == "4 cosine":
                    sc = qn @ kn[cand].T
                elif name.startswith("5 ell"):
                    beta = 1.0 if name.endswith("1") else 2.0
                    qv = (q * q) @ var[cand].T
                    sc = q @ kb[cand].T + beta * np.sqrt(np.maximum(qv, 0.0))
                else:
                    sc = np.max(np.stack([q @ sub[cand, s].T for s in range(4)]), axis=0)
                pick = rr_top([sc[h] for h in range(3)], 16)
                pages = cand[pick].tolist()
                recs.append(len(set(pages) & set(a_pages[g])) / 16.0)
                masks.append((lets[g] // 32 < head) | (lets[g] // 32 >= cand_end) | np.isin(lets[g] // 32, pages))
            m, o = listed(a, cfg, row, masks)
            kls = kl_region(m_ex, m).mean()
            rrs = relres(o, o_ex)
            m, o = listed(a, cfg, row, masks, folds)
            klf = kl_region(m_ex, m).mean()
            agg[name]["rec"].append(np.mean(recs)); agg[name]["kl"].append(kls)
            agg[name]["klf"].append(klf); agg[name]["rr"].append(rrs)
        # E8 selection vs the engine dump's own candidate pages, validation
        eng = set()
        for g in range(fo.NKV):
            eng |= {p for p in sel_of(a, sb)[g] if head <= p < cand_end}
        print(f"row {row}: engine-flat candidate pages={len(eng)}; done")
    print(f"\n{'scorer':16s} {'rec@16(a)':>9} {'KL off':>8} {'KL fold':>8} {'relres':>8}")
    for n in names:
        print(f"{n:16s} {np.mean(agg[n]['rec']):9.3f} {np.mean(agg[n]['kl']):8.4f} "
              f"{np.mean(agg[n]['klf']):8.4f} {np.mean(agg[n]['rr']):8.4f}")


if __name__ == "__main__":
    sys.exit(main())
