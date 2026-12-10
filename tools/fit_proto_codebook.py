#!/usr/bin/env python3
"""Train the model-universal offline ProtoMem router codebook (`PCB1`, ~1.02 MiB) via e-means v2.

Reads one or more `fold_oracle_dump` directories (`kv.u16` of shape `[n_pages, n_slots, 2, n_kv, 32, 128]`),
samples a balanced shuffled mix of keys across all domains for every `(full_slot, kv_group)` head,
fits `PROTO_K = 64` unit centroids in cone-centered cosine space using e-means v2 (Meta FAIR 2026:
scaling-law mini-batch size B & cosine-annealed EMA step alpha on `(S_j, N_j)`, plus k=2 cost-based
revival that preserves isolated needle clusters), and writes `PCB1` binary format:

    magic:    b"PCB1" (4 B)
    n_slots:  u32 LE  (8)
    n_kv:     u32 LE  (8)
    proto_k:  u32 LE  (64)
    payload:  f16 LE  [n_slots, n_kv, proto_k + 1, 128]  (64 unit centroids + 1 cone mean mu_K)

Usage:
    uv run --with numpy python3 tools/fit_proto_codebook.py \
      --dumps target/mi/o31k_flat16_L23 target/mi/rowfold_ab/cb_prose_dump \
      --out ref/inkling2-proto-cb.pcb
"""

import argparse
import pathlib
import struct
import time
import numpy as np

HD = 128
PROTO_K = 64
MAGIC = b"PCB1"


def load_kv_keys(dump_dir: pathlib.Path, max_tokens: int) -> np.ndarray:
    """Return keys as float32 `[n_slots, n_kv, n_tok, 128]` from a fold_oracle dump."""
    shape = None
    for line in (dump_dir / "manifest.txt").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "kv.u16":
            shape = tuple(int(x) for x in parts[2:])
            break
    assert shape is not None, f"kv.u16 missing in {dump_dir}/manifest.txt"
    # shape = [n_pages, n_slots, 2, n_kv, 32, 128]
    raw = np.memmap(dump_dir / "kv.u16", dtype="<u2", mode="r", shape=shape)
    n_pages, n_slots, _, n_kv, blk, hd = shape
    assert hd == HD
    use_pages = min(n_pages, max_tokens // blk)
    # Extract K (which == 0) -> [n_slots, n_kv, use_pages * 32, 128]
    k_f16 = raw[:use_pages, :, 0, :, :, :].view("<f2")
    k_f32 = np.transpose(k_f16, (1, 2, 0, 3, 4)).reshape(n_slots, n_kv, use_pages * blk, HD).astype(np.float32)
    return k_f32


def fit_head_emeans_v2(X: np.ndarray, k: int, epochs: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit `k` unit cone-centered centroids via e-means v2 with k=2 cost-based revival."""
    rng = np.random.default_rng(seed)
    mu = X.mean(axis=0).astype(np.float32)
    Xc = X - mu[None, :]
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    Xn = Xc / np.maximum(norms, 1e-8)

    n = len(Xn)
    # Scaling laws from e-means (Bessa et al., 2026)
    B = int(np.clip(round(0.035 * (k ** 0.13) * (n ** 0.88) * (epochs ** 0.81)), max(k * 4, 256), n))
    alpha0 = min(0.824 * (k ** -0.46) * (B ** 0.90) * (n ** -0.45) * (epochs ** -0.11), 1.0)
    nb = max(1, (n + B - 1) // B)
    Ut = nb * epochs

    # Shuffled random init
    C = Xn[rng.choice(n, k, replace=False)].copy()
    S = C.copy()
    N_ema = np.ones(k, dtype=np.float32)

    step = 0
    revivals = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        rem_cost = np.zeros(k, dtype=np.float32)
        dist_sum = np.zeros(k, dtype=np.float32)
        ep_cnt = np.zeros(k, dtype=np.int32)
        far_d2 = np.full(k, -1.0, dtype=np.float32)
        far_vec = np.zeros((k, HD), dtype=np.float32)

        for bi in range(nb):
            xb = Xn[perm[bi * B : (bi + 1) * B]]
            dots = xb @ C.T
            d2 = np.maximum(0.0, 2.0 - 2.0 * dots)
            a1 = d2.argmin(axis=1)
            idx_r = np.arange(len(xb))
            d1 = d2[idx_r, a1]
            d2[idx_r, a1] = 1e30
            d2s = d2.min(axis=1)

            np.add.at(rem_cost, a1, np.maximum(0.0, d2s - d1))
            np.add.at(dist_sum, a1, d1)
            np.add.at(ep_cnt, a1, 1)

            # Track farthest point per cluster (spread axis for donor splitting)
            for c_id in np.unique(a1):
                m = a1 == c_id
                dm = d1[m]
                jmax = int(dm.argmax())
                if dm[jmax] > far_d2[c_id]:
                    far_d2[c_id] = dm[jmax]
                    far_vec[c_id] = xb[m][jmax]

            al = 0.1 * alpha0 + 0.9 * alpha0 * 0.5 * (1.0 + np.cos(np.pi * step / max(Ut, 1)))
            step += 1
            sb = np.zeros_like(C)
            nb_ = np.zeros(k, dtype=np.float32)
            np.add.at(sb, a1, xb)
            np.add.at(nb_, a1, 1.0)
            S = (1.0 - al) * S + al * sb
            N_ema = (1.0 - al) * N_ema + al * nb_
            lv = N_ema > 1e-6
            Cn = S[lv] / N_ema[lv, None]
            C[lv] = Cn / np.maximum(np.linalg.norm(Cn, axis=1, keepdims=True), 1e-8)

        # v2 Cost-based revival (except on final epoch)
        if ep + 1 < epochs:
            pos = rem_cost[rem_cost > 0]
            med = float(np.median(pos)) if len(pos) > 0 else 0.0
            victims = np.where((ep_cnt == 0) | (rem_cost < 0.3 * med))[0]
            donors = np.argsort(-dist_sum)
            used = set()
            di = 0
            for vi in victims[: max(1, k // 16)]:
                while di < k and (int(donors[di]) in used or ep_cnt[donors[di]] < 4 or donors[di] == vi or far_d2[donors[di]] <= 0):
                    di += 1
                if di >= k:
                    break
                d_id = int(donors[di])
                di += 1
                if ep_cnt[vi] > 0 and 0.25 * dist_sum[d_id] <= rem_cost[vi]:
                    continue
                used.add(d_id)
                # Split donor along its actual farthest spread vector
                dv = 0.25 * (far_vec[d_id] - C[d_id])
                c_a = C[d_id] + dv
                c_b = C[d_id] - dv
                C[d_id] = c_a / max(float(np.linalg.norm(c_a)), 1e-8)
                C[vi] = c_b / max(float(np.linalg.norm(c_b)), 1e-8)
                hn = max(float(N_ema[d_id]) * 0.5, 1.0)
                N_ema[d_id] = hn
                N_ema[vi] = hn
                S[d_id] = C[d_id] * hn
                S[vi] = C[vi] * hn
                revivals += 1

    # Final exact Lloyd polish pass (e-means finalization stage)
    asgn = (Xn @ C.T).argmax(axis=1)
    dead = 0
    for c in range(k):
        m = asgn == c
        if m.any():
            v = Xn[m].mean(axis=0)
            nv = float(np.linalg.norm(v))
            if nv > 1e-8:
                C[c] = v / nv
        else:
            dead += 1
    asgn = (Xn @ C.T).argmax(axis=1)
    cos_mean = float(np.sum(Xn * C[asgn], axis=1).mean())
    return C, mu, {"dead": dead, "revivals": revivals, "cos": cos_mean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", required=True, help="fold_oracle dump dirs containing kv.u16")
    ap.add_argument("--per-dump-tokens", type=int, default=16384, help="balanced tokens per dump (default 16384)")
    ap.add_argument("--epochs", type=int, default=12, help="e-means v2 epochs (default 12)")
    ap.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    ap.add_argument("--out", required=True, help="output .pcb path")
    args = ap.parse_args()

    t0 = time.time()
    parts = [load_kv_keys(pathlib.Path(d), args.per_dump_tokens) for d in args.dumps]
    n_slots, n_kv = parts[0].shape[0], parts[0].shape[1]
    for p in parts[1:]:
        assert p.shape[:2] == (n_slots, n_kv), f"slot/nkv mismatch: {p.shape[:2]} vs {(n_slots, n_kv)}"
    K_all = np.concatenate(parts, axis=2)  # [n_slots, n_kv, total_tok, 128]
    print(f"[fit_proto_cb] loaded {len(parts)} dumps -> shape {K_all.shape} ({K_all.shape[2]} tok/head) in {time.time() - t0:.1f}s")

    out_cb = np.zeros((n_slots, n_kv, PROTO_K + 1, HD), dtype="<f2")
    tot_dead, tot_rev, cos_l = 0, 0, []
    for s in range(n_slots):
        for g in range(n_kv):
            C, mu, st = fit_head_emeans_v2(K_all[s, g], PROTO_K, args.epochs, args.seed + s * 31 + g)
            out_cb[s, g, :PROTO_K, :] = C.astype("<f2")
            out_cb[s, g, PROTO_K, :] = mu.astype("<f2")
            tot_dead += st["dead"]
            tot_rev += st["revivals"]
            cos_l.append(st["cos"])
        print(f"  slot {s}/{n_slots - 1}: mean_cos={np.mean(cos_l[-n_kv:]):.4f}, dead={tot_dead}, revivals={tot_rev}")

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<III", n_slots, n_kv, PROTO_K))
        f.write(out_cb.tobytes())
    print(f"[fit_proto_cb] wrote {out_p} ({out_p.stat().st_size} B), mean_cos={np.mean(cos_l):.4f}, dead={tot_dead}/{n_slots * n_kv * PROTO_K} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
