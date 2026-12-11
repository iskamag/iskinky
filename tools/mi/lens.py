#!/usr/bin/env python3
"""Local WeightLens, CircuitLens, Tuned J-Lens, exact FFN reconstructor, and group-held-out probes.

Built directly over Inkling-2-Mini's GGUF weights and `inkling probe` taps — zero PyTorch,
zero Colab, bit-faithful to the served IQ4_XS/IQ4_NL/Q8_0 checkpoint.
"""
from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.mi.probe_io import GgufFile, ProbeDump, exec_to_layer_pass  # noqa: E402
from tools.mi.qualia_io import (  # noqa: E402
    NO_GATE,
    BiasEdit,
    BiasTarget,
    Gate,
    GateCombine,
    GateKind,
    ProbeParams,
    QualiaFile,
    TernaryEdit,
    TernaryOp,
    TernaryTarget,
)
from tools.mi.vocab import Vocab  # noqa: E402

DEFAULT_GGUF = Path(os.environ.get("INK_MODEL", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf"))
E, FF, N_EXP, TOPK, N_EXEC = 2304, 1152, 128, 8, 48
NH, NKV, HD = 24, 8, 128


def situ(g: np.ndarray, u: np.ndarray, beta: float = 4.0, lbeta: float = 25.0) -> np.ndarray:
    """Exact Inkling SiTU activation matching `src/cpu_moe.rs:situ`."""
    g32 = np.asarray(g, np.float32)
    u32 = np.asarray(u, np.float32)
    sig = 1.0 / (1.0 + np.exp(-np.clip(g32, -40.0, 40.0)))
    gate_part = beta * np.tanh(g32 / beta) * sig
    up_part = lbeta * np.tanh(u32 / lbeta) if lbeta > 0.0 else u32
    return (gate_part * up_part).astype(np.float32)


def decode_sel(sel_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode `sel` tap row (`[16]` float32) -> `(expert_ids [8] int32, weights [8] float32)`.

    Engine writes `sel` via `k_topk_b` as `[8 expert ids encoded as f32, 8 weights f32]`.
    """
    r = np.asarray(sel_row, np.float32)
    ids = np.rint(r[..., :TOPK]).astype(np.int32)
    wts = r[..., TOPK : 2 * TOPK].astype(np.float32)
    return ids, wts


class InklingWeights:
    """Direct GGUF weight reader with bounded LRU caching for experts and vocab matrices."""

    def __init__(self, gguf_path: str | Path = DEFAULT_GGUF, max_expert_cache: int = 256):
        self.path = Path(gguf_path)
        self._g = GgufFile(self.path)
        self.vocab = Vocab.from_gguf(self.path)
        self.V = len(self.vocab.tokens)
        self.situ_beta = float(self._g.kv.get("inkling2_loop.activation.situ_beta", 4.0))
        self.situ_lbeta = float(self._g.kv.get("inkling2_loop.activation.situ_linear_beta", 25.0))
        self._max_cache = max_expert_cache
        self._exp_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self._W_u: np.ndarray | None = None
        self._out_norm: np.ndarray | None = None
        self._W_e: np.ndarray | None = None
        self._emb_norm: np.ndarray | None = None
        self._routers: dict[int, np.ndarray] = {}
        self._wo_cache: dict[int, np.ndarray] = {}

    def close(self) -> None:
        self._g.close()

    def __enter__(self) -> "InklingWeights":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def out_norm(self) -> np.ndarray:
        if self._out_norm is None:
            self._out_norm = self._g.read("output_norm.weight", dtype=np.float32)
        return self._out_norm

    @property
    def W_u(self) -> np.ndarray:
        if self._W_u is None:
            self._W_u = self._g.read("output.weight", dtype=np.float32)[: self.V]
        return self._W_u

    @property
    def emb_norm(self) -> np.ndarray:
        if self._emb_norm is None:
            self._emb_norm = self._g.read("token_embd_norm.weight", dtype=np.float32)
        return self._emb_norm

    @property
    def W_e(self) -> np.ndarray:
        if self._W_e is None:
            self._W_e = self._g.read("token_embd.weight", dtype=np.float32)[: self.V]
        return self._W_e

    def router(self, phys_layer: int) -> np.ndarray:
        if phys_layer not in self._routers:
            self._routers[phys_layer] = self._g.read(
                f"blk.{phys_layer}.ffn_gate_inp.weight", dtype=np.float32
            )
        return self._routers[phys_layer]

    def attn_o(self, phys_layer: int) -> np.ndarray:
        """Attention output projection `W_O [E, NH*HD]` (cached)."""
        if phys_layer not in self._wo_cache:
            self._wo_cache[phys_layer] = self._g.read(
                f"blk.{phys_layer}.attn_output.weight", dtype=np.float32
            )
        return self._wo_cache[phys_layer]

    def logit_diff_dir(self, pos_ids: Sequence[int], neg_ids: Sequence[int], apply_norm: bool = True) -> np.ndarray:
        """Unit residual direction whose dot product is `mean(logit[pos]) - mean(logit[neg])`."""
        d = self.W_u[list(pos_ids)].mean(axis=0) - self.W_u[list(neg_ids)].mean(axis=0)
        if apply_norm:
            d = d * self.out_norm
        return (d / max(float(np.linalg.norm(d)), 1e-9)).astype(np.float32)

    def _expert_mat(self, kind: str, phys_layer: int, expert: int) -> np.ndarray:
        key = (kind, phys_layer, expert)
        hit = self._exp_cache.get(key)
        if hit is not None:
            self._exp_cache.move_to_end(key)
            return hit
        tname = f"blk.{phys_layer}.ffn_{kind}_exps.weight"
        mat = self._g.read_row_block(tname, expert, expert + 1, dtype=np.float32)[0]
        self._exp_cache[key] = mat
        while len(self._exp_cache) > self._max_cache:
            self._exp_cache.popitem(last=False)
        return mat

    def expert_down(self, phys_layer: int, expert: int) -> np.ndarray:
        """`[E, FF]` float32: columns are neuron writes into the residual."""
        return self._expert_mat("down", phys_layer, expert)

    def expert_gu(self, phys_layer: int, expert: int) -> np.ndarray:
        """`[2*FF, E]` float32: first `FF` rows are `gate`, next `FF` rows are `up`."""
        return self._expert_mat("gate_up", phys_layer, expert)

    def down_col(self, phys_layer: int, expert: int, unit: int) -> np.ndarray:
        return self.expert_down(phys_layer, expert)[:, unit].copy()

    def gu_rows(self, phys_layer: int, expert: int, unit: int) -> tuple[np.ndarray, np.ndarray]:
        gu = self.expert_gu(phys_layer, expert)
        return gu[unit].copy(), gu[FF + unit].copy()

    def tok_str(self, tid: int) -> str:
        return self.vocab.decode([int(tid)])

    def vocab_lens(
        self, vec: np.ndarray, k: int = 10, apply_norm: bool = True, input_side: bool = False
    ) -> dict[str, list[tuple[str, float]]]:
        """Project a residual-dim vector `[E]` onto unembedding (or embedding) vocabulary."""
        v = np.asarray(vec, np.float32).ravel()
        if input_side:
            v_eff = v * self.emb_norm if apply_norm else v
            scores = self.W_e @ v_eff
        else:
            v_eff = v * self.out_norm if apply_norm else v
            scores = self.W_u @ v_eff
        top_i = np.argpartition(-scores, k)[:k]
        top_i = top_i[np.argsort(-scores[top_i])]
        bot_i = np.argpartition(scores, k)[:k]
        bot_i = bot_i[np.argsort(scores[bot_i])]
        return {
            "up": [(self.tok_str(int(i)), round(float(scores[i]), 4)) for i in top_i],
            "down": [(self.tok_str(int(i)), round(float(scores[i]), 4)) for i in bot_i],
        }

    def router_edges(
        self, vec: np.ndarray, dst_layers: Iterable[int] = range(6, 24), top_k: int = 8
    ) -> dict[str, list[tuple[int, int, float]]]:
        """Direct Weight-to-Weight CircuitLens: which downstream routers align with `vec`."""
        v = np.asarray(vec, np.float32).ravel()
        pos, neg = [], []
        for l in dst_layers:
            dots = self.router(l) @ v  # [128]
            for e in np.argsort(-dots)[:3]:
                pos.append((l, int(e), float(dots[e])))
            for e in np.argsort(dots)[:3]:
                neg.append((l, int(e), float(dots[e])))
        pos.sort(key=lambda x: -x[2])
        neg.sort(key=lambda x: x[2])
        return {
            "recruit": [(l, e, round(s, 4)) for l, e, s in pos[:top_k]],
            "suppress": [(l, e, round(s, 4)) for l, e, s in neg[:top_k]],
        }

    def neuron_lens(
        self,
        exec_idx: int,
        expert: int,
        unit: int,
        J: np.ndarray | None = None,
        k: int = 10,
    ) -> dict:
        """Full WeightLens + CircuitLens report for one routed neuron `(exec, expert, unit)`."""
        phys, p = exec_to_layer_pass(exec_idx)
        col = self.down_col(phys, expert, unit)
        g_row, u_row = self.gu_rows(phys, expert, unit)
        out = {
            "exec": exec_idx,
            "phys": phys,
            "pass": p,
            "expert": expert,
            "unit": unit,
            "flat": expert * FF + unit,
            "down_norm": round(float(np.linalg.norm(col)), 5),
            "logit_lens": self.vocab_lens(col, k=k, apply_norm=True),
            "gate_in_lens": self.vocab_lens(g_row, k=min(k, 8), apply_norm=False, input_side=True),
            "up_in_lens": self.vocab_lens(u_row, k=min(k, 8), apply_norm=False, input_side=True),
            "router_edges": self.router_edges(col),
        }
        if J is not None:
            mapped = J[exec_idx] @ col
            # Tuned J-lens maps directly to `head_in` (already post-output_norm), so apply_norm=False!
            out["jlens"] = self.vocab_lens(mapped, k=k, apply_norm=False)
        return out

    def search_neurons(
        self,
        phys_layers: Iterable[int],
        target_vec: np.ndarray,
        *,
        side: str = "down",
        top_k: int = 25,
        chunk: int = 16,
    ) -> list[dict]:
        """Scan all 147,456 neurons/layer directly in GGUF against `target_vec [E]`."""
        u = np.asarray(target_vec, np.float32).ravel()
        u_norm = u / max(float(np.linalg.norm(u)), 1e-9)
        hits: list[tuple[float, float, int, int, int]] = []
        for phys in phys_layers:
            if side == "down":
                tname = f"blk.{phys}.ffn_down_exps.weight"
                for e0 in range(0, N_EXP, chunk):
                    e1 = min(e0 + chunk, N_EXP)
                    w = self._g.read_row_block(tname, e0, e1, dtype=np.float32)  # [n, E, FF]
                    dots = np.einsum("ehf,h->ef", w, u_norm, optimize=True)
                    norms = np.linalg.norm(w, axis=1) + 1e-9
                    cos = dots / norms
                    flat = np.abs(dots).ravel()
                    take = np.argpartition(-flat, min(top_k, flat.size - 1))[:top_k]
                    for idx in take:
                        ei, ui = divmod(int(idx), FF)
                        hits.append((float(dots[ei, ui]), float(cos[ei, ui]), phys, e0 + ei, ui))
            else:
                tname = f"blk.{phys}.ffn_gate_up_exps.weight"
                sl = slice(0, FF) if side == "gate" else slice(FF, 2 * FF)
                for e0 in range(0, N_EXP, chunk):
                    e1 = min(e0 + chunk, N_EXP)
                    w = self._g.read_row_block(tname, e0, e1, dtype=np.float32)[:, sl, :]  # [n, FF, E]
                    dots = np.einsum("efh,h->ef", w, u_norm, optimize=True)
                    norms = np.linalg.norm(w, axis=2) + 1e-9
                    cos = dots / norms
                    flat = np.abs(dots).ravel()
                    take = np.argpartition(-flat, min(top_k, flat.size - 1))[:top_k]
                    for idx in take:
                        ei, ui = divmod(int(idx), FF)
                        hits.append((float(dots[ei, ui]), float(cos[ei, ui]), phys, e0 + ei, ui))
        hits.sort(key=lambda x: -abs(x[0]))
        return [
            {"phys": p, "expert": e, "unit": ui, "flat": e * FF + ui, "dot": round(d, 5), "cos": round(c, 5)}
            for d, c, p, e, ui in hits[:top_k]
        ]

    def head_ov_lens(self, phys_layer: int, head: int, J_mat: np.ndarray | None = None, k: int = 8) -> dict:
        """Read attention head `(phys_layer, head)` OV matrix (`W_O_h @ W_V_h`) directly from GGUF."""
        kv_h = head // (NH // NKV)
        w_v = self._g.read(f"blk.{phys_layer}.attn_v.weight", dtype=np.float32)[kv_h * HD : (kv_h + 1) * HD]  # [128, E]
        w_o = self._g.read(f"blk.{phys_layer}.attn_output.weight", dtype=np.float32)[:, head * HD : (head + 1) * HD]  # [E, 128]
        ov = w_o @ w_v  # [E, E]
        U, S, Vt = np.linalg.svd(ov, full_matrices=False)
        modes = []
        for i in range(min(3, len(S))):
            out_v = U[:, i]
            in_v = Vt[i]
            m = {
                "sv": round(float(S[i]), 4),
                "out_logit": self.vocab_lens(out_v, k=k, apply_norm=True)["up"][:k],
                "in_emb": self.vocab_lens(in_v, k=min(k, 6), apply_norm=False, input_side=True)["up"][:6],
            }
            if J_mat is not None:
                m["out_jlens"] = self.vocab_lens(J_mat @ out_v, k=k, apply_norm=False)["up"][:k]
            modes.append(m)
        return {"phys": phys_layer, "head": head, "kv_head": kv_h, "ov_frob": round(float(np.linalg.norm(S)), 4), "modes": modes}


# ================================================================ Exact local FFN reconstruction


def reconstruct_ffn(
    weights: InklingWeights,
    dump: ProbeDump,
    execs: Sequence[int] | None = None,
    rows: Sequence[int] | None = None,
    target_dirs: dict[int, np.ndarray] | None = None,
    check_y: bool = True,
    min_expert_rows: int = 1,
) -> dict:
    """Exact local reconstruction of routed MoE SiTU activations and per-neuron writes from GGUF.

    Requires `ffn_in` and `sel` in `dump` (and optionally `ffn_y` to verify exact rel L2 error).
    If `target_dirs` maps `exec -> unit_vec [E]`, returns exact per-row signed neuron writes
    `w_k * act[u] * (W_down[:, u] . dir)` aggregated over `rows`!
    """
    ffn_in = dump.tap("ffn_in")  # [T, n_exec, E]
    sel = dump.tap("sel")  # [T, n_exec, 16]
    ffn_y = dump.tap("ffn_y") if (check_y and "ffn_y" in dump.taps) else None

    exec_map = {ex: i for i, ex in enumerate(dump.execs)}
    use_execs = list(dump.execs) if execs is None else [int(x) for x in execs]
    row_idx = np.arange(ffn_in.shape[0]) if rows is None else np.asarray(rows, np.int64)

    rel_errs: dict[int, float] = {}
    neuron_writes: dict[int, dict[tuple[int, int], np.ndarray]] = {}

    for ex in use_execs:
        ei = exec_map[ex]
        phys, _ = exec_to_layer_pass(ex)
        X = ffn_in[row_idx, ei, :]  # [R, E]
        ids, wts = decode_sel(sel[row_idx, ei, :])  # [R, 8], [R, 8]
        R = X.shape[0]
        y_hat = np.zeros((R, E), np.float32) if ffn_y is not None else None
        tdir = None if target_dirs is None or ex not in target_dirs else np.asarray(target_dirs[ex], np.float32).ravel()
        ex_writes: dict[tuple[int, int], np.ndarray] = {}

        # Group active (row, slot) pairs by expert id so each expert weight matrix is read once.
        by_exp: dict[int, list[tuple[int, float]]] = {}
        for r in range(R):
            for s in range(TOPK):
                by_exp.setdefault(int(ids[r, s]), []).append((r, float(wts[r, s])))

        for exp, pairs in by_exp.items():
            if len(pairs) < min_expert_rows:
                continue
            rs = np.array([p[0] for p in pairs], np.int64)
            ws = np.array([p[1] for p in pairs], np.float32)
            gu = weights.expert_gu(phys, exp)  # [2*FF, E]
            dn = weights.expert_down(phys, exp)  # [E, FF]
            xr = X[rs]  # [n, E]
            g = xr @ gu[:FF].T  # [n, FF]
            u = xr @ gu[FF:].T  # [n, FF]
            act = situ(g, u, weights.situ_beta, weights.situ_lbeta)  # [n, FF]
            w_act = act * ws[:, None]
            if y_hat is not None:
                contrib = w_act @ dn.T  # [n, E]
                np.add.at(y_hat, rs, contrib)
            if tdir is not None:
                proj = tdir @ dn  # [FF]
                # Store per-unit signed write across active rows if non-trivial
                w_signed = w_act * proj[None, :]  # [n, FF]
                # Keep sparse per-row vector only for units with significant peak |write|
                peak = np.abs(w_signed).max(axis=0)
                keep = np.where(peak > 1e-4)[0]
                for unit in keep:
                    arr = np.zeros(R, np.float32)
                    np.add.at(arr, rs, w_signed[:, unit])
                    ex_writes[(exp, int(unit))] = arr

        if y_hat is not None:
            yt = ffn_y[row_idx, ei, :]
            err = np.linalg.norm(y_hat - yt, axis=-1) / np.maximum(np.linalg.norm(yt, axis=-1), 1e-9)
            rel_errs[ex] = float(np.median(err))
        if tdir is not None:
            neuron_writes[ex] = ex_writes

    return {"rel_err_median": rel_errs, "neuron_writes": neuron_writes}


# ================================================================ Zero-backprop Tuned J-Lens


def fit_tuned_lens(
    dump: ProbeDump,
    lam: float = 100.0,
    skip_first: int = 1,
    val_frac: float = 0.2,
) -> dict:
    """Fit closed-form Ridge affine maps `J[exec]: res_post_ffn[exec] -> head_in` (all 48 execs).

    Because `head_in` is post-`output_res_query` and post-`output_norm`, `W_u @ (J[exec] @ col)`
    directly reads any middle-layer neuron or direction in the final vocabulary space.
    """
    H = dump.tap("res_post_ffn")  # [T, n_exec, E]
    Y_raw = dump.tap("head_in")  # [T, n_exec, E] (only exec 47 non-zero)
    idx47 = dump.execs.index(47)
    Y_all = Y_raw[:, idx47, :]  # [T, E]

    # Drop leading `skip_first` tokens of each sample (BOS / attention sink outliers).
    samples = dump.meta.get("samples") or [[0, H.shape[0]]]
    tr_rows, va_rows = [], []
    n_val_s = max(1, int(round(len(samples) * val_frac))) if len(samples) >= 5 else 0
    for si, (start, length) in enumerate(samples):
        if length <= skip_first:
            continue
        r = list(range(start + skip_first, start + length))
        if n_val_s and si >= len(samples) - n_val_s:
            va_rows.extend(r)
        else:
            tr_rows.extend(r)
    if not va_rows:
        cut = max(1, int(len(tr_rows) * (1.0 - val_frac)))
        va_rows, tr_rows = tr_rows[cut:], tr_rows[:cut]

    tr = np.asarray(tr_rows, np.int64)
    va = np.asarray(va_rows, np.int64)
    Y_tr = Y_all[tr].astype(np.float32)
    Y_va = Y_all[va].astype(np.float32)
    mu_y = Y_tr.mean(axis=0)
    Yc_tr = Y_tr - mu_y
    Yc_va = Y_va - mu_y
    y_var = float(np.sum(Yc_va ** 2, dtype=np.float64)) + 1e-12

    J = np.zeros((N_EXEC, E, E), np.float32)
    mu_x = np.zeros((N_EXEC, E), np.float32)
    stats = {}

    eye = np.float32(lam) * np.eye(E, dtype=np.float32)
    for ei, ex in enumerate(dump.execs):
        X_tr = H[tr, ei, :].astype(np.float32)
        X_va = H[va, ei, :].astype(np.float32)
        mx = X_tr.mean(axis=0)
        Xc_tr = X_tr - mx
        Xc_va = X_va - mx
        # Solve (Xc^T Xc + lam I) W^T = Xc^T Yc -> W [E_out, E_in]
        A = Xc_tr.T @ Xc_tr + eye
        B = Xc_tr.T @ Yc_tr
        Wt = np.linalg.solve(A, B)  # [E_in, E_out]
        W = Wt.T  # [E_out, E_in]
        pred = Xc_va @ Wt + mu_y
        r2 = 1.0 - float(np.sum((Y_va - pred) ** 2, dtype=np.float64)) / y_var
        cos = float(
            np.mean(
                np.sum(pred * Y_va, axis=1)
                / (np.linalg.norm(pred, axis=1) * np.linalg.norm(Y_va, axis=1) + 1e-9)
            )
        )
        J[ex] = W
        mu_x[ex] = mx
        stats[int(ex)] = {"r2": round(r2, 4), "cos": round(cos, 4)}

    return {
        "J": J,
        "mu_x": mu_x,
        "mu_y": mu_y.astype(np.float32),
        "lam": lam,
        "n_train": len(tr),
        "n_val": len(va),
        "stats": stats,
    }


# ================================================================ Lodestar-grade group-held-out probes


def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    s, yb = np.asarray(scores, np.float64), np.asarray(y, bool)
    order = np.argsort(s, kind="mergesort")
    _, inv, cnt = np.unique(s[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(s), np.float64)
    ranks[order] = (np.bincount(inv, np.arange(1, len(s) + 1)) / cnt)[inv]
    n1, n0 = int(yb.sum()), int((~yb).sum())
    return float((ranks[yb].sum() - n1 * (n1 + 1) / 2.0) / max(n1 * n0, 1))


def _stratified_folds(y: np.ndarray, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    f = np.empty(len(y), int)
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        f[idx] = np.arange(len(idx)) % k
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def _dom_scores(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Difference-of-means per exec `[n_exec, n_te]` in training-spread units."""
    mu = Xtr.mean(axis=0)
    d = Xtr[ytr == 1].mean(axis=0) - Xtr[ytr == 0].mean(axis=0)
    d = d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9)
    sd = np.einsum("nlh,lh->ln", Xtr - mu, d).std(axis=1, keepdims=True) + 1e-9
    return np.einsum("nlh,lh->ln", Xte - mu, d) / sd


def _logistic_l2(F: np.ndarray, y: np.ndarray, C: float = 1.0, iters: int = 25) -> np.ndarray:
    w = np.zeros(F.shape[1], np.float64)
    F64 = np.asarray(F, np.float64)
    y64 = np.asarray(y, np.float64)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(F64 @ w, -30.0, 30.0)))
        g = C * F64.T @ (p - y64) + w
        W = np.clip(p * (1.0 - p), 1e-6, None) * C
        step = g - F64.T @ np.linalg.solve(np.diag(1.0 / W) + F64 @ F64.T, F64 @ g)
        w -= step
        if float(np.abs(step).max()) < 1e-6:
            break
    return w


def _words_only_scores(
    vocab: Vocab, texts: Sequence[str], y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Words+bigrams+fragmentation classifier baseline (exact port of Lodestar `probe.py`)."""
    ids = [vocab.encode(t) for t in texts]
    grams = [set(x) | {(a, b) for a, b in zip(x, x[1:])} for x in ids]
    vmap = {g: i for i, g in enumerate(sorted({g for gs in grams for g in gs}, key=str))}
    B = np.zeros((len(texts), len(vmap)), np.float32)
    for r, gs in enumerate(grams):
        B[r, [vmap[g] for g in gs]] = 1.0
    counts = np.array([[len(x), len(x) - len(t.split())] for x, t in zip(ids, texts)], np.float32)
    out = np.full(len(y), np.nan, np.float64)
    for tr, te in splits:
        keep = B[tr].any(axis=0)
        mu, sd = counts[tr].mean(axis=0), counts[tr].std(axis=0) + 1e-6
        feat = lambda idx: np.hstack([B[idx][:, keep], (counts[idx] - mu) / sd, np.full((len(idx), 1), 10.0)])
        out[te] = feat(te) @ _logistic_l2(feat(tr), y[tr])
    return out


def analyze_probe(
    X: np.ndarray,
    y: np.ndarray,
    texts: Sequence[str],
    vocab: Vocab,
    groups: Sequence[str] | None = None,
    execs: Sequence[int] | None = None,
    n_folds: int = 5,
    n_shuffles: int = 10,
    seed: int = 0,
) -> dict:
    """Nested-CV, leave-one-group-out, words-only, and shuffled-null probe analysis.

    `X`: `[N, n_exec, D]`, `y`: `[N]` in `{0, 1}`.
    """
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.int64)
    n_ex = X.shape[1]
    ex_ids = list(range(n_ex)) if execs is None else [int(e) for e in execs]

    def pick_exec(Xtr, ytr, sd):
        s = np.zeros((n_ex, len(ytr)), np.float64)
        for a, b in _stratified_folds(ytr, min(4, n_folds), sd):
            s[:, b] = _dom_scores(Xtr[a], ytr[a], Xtr[b])
        return int(max(range(n_ex), key=lambda l: _auc(s[l], ytr)))

    def nested(X_, y_, splits, sd=seed):
        out = np.full(len(y_), np.nan, np.float64)
        picked = []
        for tr, te in splits:
            l = pick_exec(X_[tr], y_[tr], sd)
            picked.append(ex_ids[l])
            out[te] = _dom_scores(X_[tr], y_[tr], X_[te])[l]
        return out, picked

    kf = _stratified_folds(y, n_folds, seed)
    s_cv, picked = nested(X, y, kf)
    w_cv = _words_only_scores(vocab, texts, y, kf)

    # Per-exec out-of-fold AUC curve
    per_exec_auc = {}
    for li, ex in enumerate(ex_ids):
        oof = np.zeros(len(y), np.float64)
        for tr, te in kf:
            oof[te] = _dom_scores(X[tr, li : li + 1], y[tr], X[te, li : li + 1])[0]
        per_exec_auc[ex] = round(_auc(oof, y), 4)

    metrics: dict = {
        "separation": round(_auc(s_cv, y), 4),
        "words_only": round(_auc(w_cv, y), 4),
        "execs_picked": picked,
        "per_exec_auc": per_exec_auc,
    }

    if groups is not None:
        garr = np.asarray([g or "" for g in groups])
        named = sorted({g for g in garr if g})
        held = [g for g in named if len(set(y[garr == g])) == 2]
        if len(held) >= 3:
            lo = [(np.where(garr != g)[0], np.where(garr == g)[0]) for g in held]
            s_lo, lo_picked = nested(X, y, lo)
            w_lo = _words_only_scores(vocab, texts, y, lo)
            inside = np.isin(garr, held)
            metrics["new_groups"] = round(_auc(s_lo[inside], y[inside]), 4)
            metrics["words_only_new_groups"] = round(_auc(w_lo[inside], y[inside]), 4)
            metrics["per_group"] = {g: round(_auc(s_lo[garr == g], y[garr == g]), 4) for g in held}
            metrics["new_groups_execs"] = lo_picked

    rng = np.random.default_rng(seed)
    nulls = []
    for i in range(n_shuffles):
        perm = rng.permutation(y)
        sn, _ = nested(X, perm, _stratified_folds(perm, n_folds, i), sd=i)
        nulls.append(_auc(sn, perm))
    metrics["shuffled"] = round(float(np.mean(nulls)), 4)

    thr90 = float(np.percentile(s_cv[y == 0], 90))
    metrics["caught_at_10fpr"] = round(float((s_cv[y == 1] > thr90).mean()), 4)
    best_ex = max(set(picked), key=lambda e: (picked.count(e), per_exec_auc[e]))
    metrics["best_exec"] = int(best_ex)

    # Fit final unit direction & calibrated logistic gate at best_exec
    bi = ex_ids.index(best_ex)
    xb = X[:, bi, :]
    d = xb[y == 1].mean(axis=0) - xb[y == 0].mean(axis=0)
    d = (d / max(float(np.linalg.norm(d)), 1e-9)).astype(np.float32)
    raw_oof = np.zeros(len(y), np.float64)
    for tr, te in kf:
        dt = xb[tr][y[tr] == 1].mean(axis=0) - xb[tr][y[tr] == 0].mean(axis=0)
        dt /= max(float(np.linalg.norm(dt)), 1e-9)
        raw_oof[te] = xb[te] @ dt
    wlog = _logistic_l2(np.stack([raw_oof, np.full(len(y), 10.0)], axis=1), y, C=100.0)
    gamma = float(wlog[0])
    intercept = float(wlog[1] * 10.0)
    theta = -intercept / gamma if abs(gamma) > 1e-9 else float(raw_oof.mean())
    metrics["gate"] = {"exec": int(best_ex), "theta": round(theta, 4), "gamma": round(gamma, 4)}
    return {"metrics": metrics, "direction": d, "theta": theta, "gamma": gamma, "best_exec": int(best_ex)}


# ================================================================ Surgical cartridge builders


def build_neuron_push_cartridge(
    weights: InklingWeights,
    pushes: Sequence[tuple[int, int, int, float]],
    *,
    gate: Gate | None = None,
    flags: int = 0,
    meta: dict | None = None,
) -> QualiaFile:
    """Compile Lodestar-style single-neuron additive pushes `[(exec, expert, unit, add), ...]` to QUALIA02.

    Adding `add` to neuron `(exec, expert, unit)`'s post-SiTU activation adds `add * W_down[:, unit]`
    directly into that execution's `PostFfn` residual — exact in QUALIA02 with zero new record types!
    """
    by_exec: dict[int, np.ndarray] = {}
    for ex, exp, unit, add in pushes:
        phys, _ = exec_to_layer_pass(int(ex))
        col = weights.down_col(phys, int(exp), int(unit))
        by_exec[int(ex)] = by_exec.get(int(ex), np.zeros(E, np.float32)) + float(add) * col

    gates = [gate] if gate is not None else []
    gid = 0 if gate is not None else NO_GATE
    biases = []
    for ex, vec in sorted(by_exec.items()):
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            continue
        phys, p = exec_to_layer_pass(ex)
        biases.append(
            BiasEdit(
                layer=phys,
                pass_mask=1 << p,
                target=BiasTarget.POST_FFN,
                flags=flags,
                gate_id=gid,
                scale=norm,
                data=(vec / norm).astype(np.float32),
            )
        )
    return QualiaFile(
        biases=biases,
        gates=gates,
        meta=json.dumps(meta or {"kind": "neuron_push", "n_pushes": len(pushes)}),
    )


def build_neuron_ternary_cartridge(
    edits: Sequence[tuple[int, int, int, int]],
    *,
    target: int = TernaryTarget.MOE_UP,
    meta: dict | None = None,
) -> QualiaFile:
    """Compile `[(phys_layer, expert, unit, op), ...]` (`op` in `{0, -1}`) to QUALIA02."""
    recs = [
        TernaryEdit(layer=int(l), target=TernaryTarget(int(target)), expert=int(e), index=int(u), op=TernaryOp(int(op)))
        for l, e, u, op in edits
    ]
    return QualiaFile(ternary=recs, meta=json.dumps(meta or {"kind": "neuron_ternary", "n": len(recs)}))


def make_res_probe_gate(exec_idx: int, direction: np.ndarray, theta: float, gamma: float, post_ffn: bool = True) -> Gate:
    w = np.asarray(direction, np.float32).ravel()
    w = w / max(float(np.linalg.norm(w)), 1e-9)
    return Gate(
        kind=GateKind.RES_PROBE,
        combine=GateCombine.AND,
        exec=int(exec_idx),
        flags=1 if post_ffn else 0,
        params=ProbeParams(w=w, theta=float(theta), gamma=float(gamma)),
    )


# ================================================================ Full-architecture circuit lenses


def loop_trajectory(per_exec_auc: dict[int, float]) -> dict[str, dict]:
    """Summarize a 48-exec probe curve by Inkling's Prelude / Loop P0 / P1 / P2 / Coda stages."""
    stages = {
        "prelude_0_5": range(0, 6),
        "loop_p0_6_17": range(6, 18),
        "loop_p1_18_29": range(18, 30),
        "loop_p2_30_41": range(30, 42),
        "coda_42_47": range(42, 48),
    }
    out = {}
    for name, rng in stages.items():
        vals = [(e, per_exec_auc[e]) for e in rng if e in per_exec_auc]
        if not vals:
            continue
        best_e, best_v = max(vals, key=lambda kv: kv[1])
        out[name] = {
            "mean": round(float(np.mean([v for _, v in vals])), 4),
            "peak_exec": int(best_e),
            "peak_phys": exec_to_layer_pass(best_e)[0],
            "peak_auc": round(float(best_v), 4),
        }
    return out


def head_circuit_scan(
    weights: InklingWeights,
    dump: ProbeDump,
    y: np.ndarray,
    rows: Sequence[int],
    target_dirs: dict[int, np.ndarray] | np.ndarray,
    *,
    execs: Sequence[int] | None = None,
    guard_rows: Sequence[int] | None = None,
    top_k: int = 30,
) -> list[dict]:
    """Exact per-head circuit attribution across all `48 x 24 = 1,152` attention heads via `attn_z`.

    For each `(exec, head)`, computes `write[r] = (z_h[r] @ W_o_h^T) . u = z_h[r] . (W_o_h^T u)`
    in O(N * HD), ranking heads by guarded differential write `(mu_pos - mu_neg) / (0.05 + guard_rms)`.
    """
    attn_z = dump.tap("attn_z")  # [T, n_exec, NH*HD]
    ex_map = {e: i for i, e in enumerate(dump.execs)}
    use_execs = list(dump.execs) if execs is None else [int(e) for e in execs]
    r_idx = np.asarray(rows, np.int64)
    y = np.asarray(y, np.int64)
    g_idx = None if guard_rows is None else np.asarray(guard_rows, np.int64)

    hits: list[dict] = []
    for ex in use_execs:
        ei = ex_map[ex]
        phys, p = exec_to_layer_pass(ex)
        if isinstance(target_dirs, dict):
            if ex not in target_dirs:
                continue
            u = np.asarray(target_dirs[ex], np.float32).ravel()
        else:
            u = np.asarray(target_dirs, np.float32).ravel()
        u = u / max(float(np.linalg.norm(u)), 1e-9)

        wo = weights.attn_o(phys)  # [E, NH*HD]
        proj = (wo.T @ u).reshape(NH, HD)  # [NH, HD]
        Z = attn_z[r_idx, ei, :].reshape(len(r_idx), NH, HD)
        W = np.einsum("nhd,hd->nh", Z, proj, optimize=True)  # [N, NH]

        g_rms = None
        if g_idx is not None and len(g_idx) > 0:
            Zg = attn_z[g_idx, ei, :].reshape(len(g_idx), NH, HD)
            Wg = np.einsum("nhd,hd->nh", Zg, proj, optimize=True)
            g_rms = np.sqrt(np.mean(Wg * Wg, axis=0))

        for h in range(NH):
            w = W[:, h]
            mu1 = float(w[y == 1].mean())
            mu0 = float(w[y == 0].mean())
            delta = mu1 - mu0
            auc = _auc(w, y)
            gr = float(g_rms[h]) if g_rms is not None else float(np.sqrt(np.mean(w[y == 0] ** 2)))
            score = delta / (0.05 + gr)
            hits.append({
                "exec": int(ex),
                "phys": int(phys),
                "pass": int(p),
                "head": int(h),
                "delta": round(delta, 5),
                "mu_pos": round(mu1, 5),
                "mu_neg": round(mu0, 5),
                "guard_rms": round(gr, 5),
                "score": round(score, 5),
                "auc": round(auc, 4),
            })

    hits.sort(key=lambda d: -abs(d["delta"]))
    for rec in hits[:top_k]:
        ei = ex_map[rec["exec"]]
        h = rec["head"]
        Z_h = attn_z[r_idx, ei, h * HD : (h + 1) * HD]
        dz_h = (Z_h[y == 1].mean(axis=0) - Z_h[y == 0].mean(axis=0)).astype(np.float32)
        wo_h = weights.attn_o(rec["phys"])[:, h * HD : (h + 1) * HD]
        dy = wo_h @ dz_h
        vl = weights.vocab_lens(dy, k=6, apply_norm=True)
        rec["dy_norm"] = round(float(np.linalg.norm(dy)), 4)
        rec["lens_up"] = [t for t, _ in vl["up"][:6]]
        rec["lens_dn"] = [t for t, _ in vl["down"][:6]]
    return hits[:top_k]


def moe_gate_counterfactual_scan(
    weights: InklingWeights,
    dump: ProbeDump,
    y: np.ndarray,
    rows: Sequence[int],
    target_dirs: dict[int, np.ndarray] | np.ndarray,
    *,
    execs: Sequence[int] | None = None,
    guard_rows: Sequence[int] | None = None,
    min_expert_rows: int = 8,
    top_k: int = 40,
) -> dict[str, list[dict]]:
    """Exact routed-MoE counterfactual scan comparing `MoeGate` deletion/flip vs `MoeUp` flip."""
    ffn_in = dump.tap("ffn_in")
    sel = dump.tap("sel")
    ex_map = {e: i for i, e in enumerate(dump.execs)}
    use_execs = list(dump.execs) if execs is None else [int(e) for e in execs]
    r_idx = np.asarray(rows, np.int64)
    y = np.asarray(y, np.int64)
    g_idx = None if guard_rows is None else np.asarray(guard_rows, np.int64)
    all_rows = r_idx if g_idx is None else np.concatenate([r_idx, g_idx])
    n_main = len(r_idx)

    out_zero: list[dict] = []
    out_flip_gate: list[dict] = []

    for ex in use_execs:
        ei = ex_map[ex]
        phys, p = exec_to_layer_pass(ex)
        if isinstance(target_dirs, dict):
            if ex not in target_dirs:
                continue
            u = np.asarray(target_dirs[ex], np.float32).ravel()
        else:
            u = np.asarray(target_dirs, np.float32).ravel()
        u = u / max(float(np.linalg.norm(u)), 1e-9)

        X_all = ffn_in[all_rows, ei, :]
        ids, wts = decode_sel(sel[all_rows, ei, :])
        by_exp: dict[int, list[tuple[int, float]]] = {}
        for r in range(len(all_rows)):
            for s in range(TOPK):
                by_exp.setdefault(int(ids[r, s]), []).append((r, float(wts[r, s])))

        for exp, pairs in by_exp.items():
            main_hits = sum(1 for r, _ in pairs if r < n_main)
            if main_hits < min_expert_rows:
                continue
            rs = np.array([q[0] for q in pairs], np.int64)
            ws = np.array([q[1] for q in pairs], np.float32)[:, None]
            gu = weights.expert_gu(phys, exp)
            down = weights.expert_down(phys, exp)
            dproj = (down.T @ u).astype(np.float32)

            Xg = X_all[rs] @ gu[:FF].T
            Xu = X_all[rs] @ gu[FF:].T
            act_base = situ(Xg, Xu, weights.situ_beta, weights.situ_lbeta)
            act_fg = situ(-Xg, Xu, weights.situ_beta, weights.situ_lbeta) - act_base

            w_base = np.zeros((len(all_rows), FF), np.float32)
            w_fg = np.zeros((len(all_rows), FF), np.float32)
            np.add.at(w_base, rs, ws * act_base)
            np.add.at(w_fg, rs, ws * act_fg)

            proj_base = w_base * dproj[None, :]
            proj_fg = w_fg * dproj[None, :]

            pb_m = proj_base[:n_main]
            mu1 = pb_m[y == 1].mean(axis=0)
            mu0 = pb_m[y == 0].mean(axis=0)
            delta = mu1 - mu0
            gr = np.sqrt(np.mean(proj_base[n_main:] ** 2, axis=0)) if (g_idx is not None and len(g_idx) > 0) else np.sqrt(np.mean(pb_m[y == 0] ** 2, axis=0))
            score = delta / (0.05 + gr)

            take = np.argpartition(-np.abs(delta), min(8, FF - 1))[:8]
            for u_i in take:
                u_i = int(u_i)
                if abs(float(delta[u_i])) < 1e-4:
                    continue
                out_zero.append({
                    "exec": int(ex), "phys": int(phys), "pass": int(p),
                    "exp": int(exp), "unit": u_i,
                    "delta": round(float(delta[u_i]), 5),
                    "mu_pos": round(float(mu1[u_i]), 5),
                    "mu_neg": round(float(mu0[u_i]), 5),
                    "guard_rms": round(float(gr[u_i]), 5),
                    "score": round(float(score[u_i]), 5),
                    "auc": round(_auc(pb_m[:, u_i], y), 4),
                    "n_main": main_hits,
                })

            fg_m = proj_fg[:n_main]
            fg_mu1 = fg_m[y == 1].mean(axis=0)
            fg_mu0 = fg_m[y == 0].mean(axis=0)
            fg_delta = fg_mu1 - fg_mu0
            fg_gr = np.sqrt(np.mean(proj_fg[n_main:] ** 2, axis=0)) if (g_idx is not None and len(g_idx) > 0) else np.sqrt(np.mean(fg_m[y == 0] ** 2, axis=0))
            fg_score = fg_delta / (0.05 + fg_gr)
            take_fg = np.argpartition(-np.abs(fg_delta), min(6, FF - 1))[:6]
            for u_i in take_fg:
                u_i = int(u_i)
                if abs(float(fg_delta[u_i])) < 1e-4:
                    continue
                out_flip_gate.append({
                    "exec": int(ex), "phys": int(phys), "pass": int(p),
                    "exp": int(exp), "unit": u_i,
                    "fg_delta": round(float(fg_delta[u_i]), 5),
                    "fg_mu_pos": round(float(fg_mu1[u_i]), 5),
                    "fg_mu_neg": round(float(fg_mu0[u_i]), 5),
                    "fg_guard_rms": round(float(fg_gr[u_i]), 5),
                    "fg_score": round(float(fg_score[u_i]), 5),
                    "n_main": main_hits,
                })

    out_zero.sort(key=lambda d: -abs(d["delta"]))
    out_flip_gate.sort(key=lambda d: -abs(d["fg_delta"]))
    for rec in out_zero[: min(20, top_k)]:
        col = weights.down_col(rec["phys"], rec["exp"], rec["unit"])
        vl = weights.vocab_lens(col, k=5, apply_norm=True)
        rec["lens_up"] = [t for t, _ in vl["up"][:5]]
        rec["lens_dn"] = [t for t, _ in vl["down"][:5]]
    return {"base_write": out_zero[:top_k], "flip_gate": out_flip_gate[:top_k]}


def build_head_gate_cartridge(
    heads: Sequence[tuple[int, int, float]],
    *,
    gate: Gate | None = None,
    meta: dict | None = None,
) -> QualiaFile:
    """Compile `[(exec_idx, head_idx, attn_gate_pre_bias), ...]` into QUALIA02 `BiasTarget.ATTN_GATE_PRE`."""
    by_exec: dict[int, np.ndarray] = {}
    for ex, head, val in heads:
        if not (0 <= int(head) < NH):
            raise ValueError(f"head {head} out of range 0..{NH}")
        v = by_exec.setdefault(int(ex), np.zeros(NH * HD, np.float32))
        v[int(head) * HD : (int(head) + 1) * HD] += float(val)

    gates = [gate] if gate is not None else []
    gid = 0 if gate is not None else NO_GATE
    biases = []
    for ex, vec in sorted(by_exec.items()):
        phys, p = exec_to_layer_pass(ex)
        biases.append(
            BiasEdit(
                layer=phys,
                pass_mask=1 << p,
                target=BiasTarget.ATTN_GATE_PRE,
                flags=0,
                gate_id=gid,
                scale=1.0,
                data=vec,
            )
        )
    return QualiaFile(
        biases=biases,
        gates=gates,
        meta=json.dumps(meta or {"kind": "head_gate", "heads": [(int(e), int(h), float(v)) for e, h, v in heads]}),
    )
