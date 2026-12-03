#!/usr/bin/env python3
"""Weight-space & circuit-level MI library (paper-grounded, numpy only).

Distils `ref/mechinterp-weightspace` into reusable pieces:

  * signed, coding-guarded neuron attribution
        score(L,E,n) = (mean_pos - mean_neg) * (W_down[L,E][:,n] . u_hat)
                       / (0.05 + RMS_code + 0.5 * RMS_safe)
  * surgical neuron selection (MoE-sparse) with polarity flip or zeroing, deduped across
    trait lists in a fixed priority order
  * attention-head attribution (projection onto a direction, OV effective rank)
  * loop-pass differentials (expert turnover, per-exec direction projections)
  * closed-form probes and gate fitting (`ResProbe` / `CtrlProbe` / `RouteSoft` / `Think`)
  * `.qualia` export, including the two verified champion recipes

Everything here is additive/static: no runtime hooks, no backprop, no symmetric
one-direction ablations (`W - uu^T W`) -- those were measured and rejected, see
`docs/mi-ledger.md`.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

try:
    from tools.mi.qualia_io import (
        BIAS_CTRL_SHIFT, BIAS_FLAG_THINK_ONLY, N_EXEC, N_EXPERTS, N_LAYERS, NO_GATE, QUALIA_E, BiasEdit,
        BiasTarget,
        GainEdit, Gate, GateCombine, GateKind, LowRank, PbEdit, PbKind, PbOp, ProbeParams,
        QualiaFile, TernaryEdit, TernaryOp, TernaryTarget, exec_of, exec_to_layer_pass,
        f16_bits,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.mi.qualia_io import (
        BIAS_FLAG_THINK_ONLY, N_EXEC, N_EXPERTS, N_LAYERS, NO_GATE, QUALIA_E, BiasEdit,
        BiasTarget,
        GainEdit, Gate, GateCombine, GateKind, LowRank, PbEdit, PbKind, PbOp, ProbeParams,
        QualiaFile, TernaryEdit, TernaryOp, TernaryTarget, exec_of, exec_to_layer_pass,
        f16_bits,
    )


def _np():
    import numpy as np
    return np


# ================================================================ vectors
def unit(v):
    """Unit vector with the archive's float32 normalization (`pack_calibrated.unit`)."""
    np = _np()
    a = np.asarray(v, dtype="float32")
    n = float(np.linalg.norm(a))
    if n == 0.0:
        raise ValueError("cannot normalize a zero vector")
    return (a / max(n, 1e-12)).astype("float32")


def cos(a, b) -> float:
    np = _np()
    a, b = np.asarray(a, "float64").ravel(), np.asarray(b, "float64").ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else 0.0


def project(x, u):
    """Scalar projection of `x` (last axis) onto unit `u`."""
    np = _np()
    return np.asarray(x, "float32") @ unit(u).astype("float32")


def gram_schmidt_perp(v, basis: Sequence, *, normalize: bool = True):
    """`v` with every `basis` span direction removed.

    `normalize=False` returns the raw projection, which is what the calibrated archive's
    `gram_schmidt_perp` does -- it normalizes once afterwards with `unit()`. Normalizing
    here as well is a second float32 rounding and moves the vector by 1 ULP.
    """
    np = _np()
    u = np.asarray(v, "float64").copy()
    ortho: list = []
    for b in basis:
        w = np.asarray(b, "float64").copy()
        for q in ortho:
            w -= float(w @ q) * q
        n = float(np.linalg.norm(w))
        if n > 1e-12:
            ortho.append(w / n)
    for q in ortho:
        u -= float(u @ q) * q
    if not normalize:
        return u.astype("float32")
    n = float(np.linalg.norm(u))
    if n <= 1e-12:
        raise ValueError("vector lies inside the basis span")
    return (u / n).astype("float32")


def rare_project(v, router, *, renorm: bool = True):
    """RARE: remove the router row space, `P = I - V V^T` from `W = U S V^T`.

    `router`: `[n_experts, d_model]` (`ffn_gate_inp.weight`). Renormalizing to `|v|` keeps
    the RMS-relative strength unchanged (the shipped calibrated champion used this).
    Returns `(projected, stats)` with `vis = ||W p|| / (||p|| sigma_max(W))`.
    """
    np = _np()
    w = np.asarray(router, "float64")
    x = np.asarray(v, "float64")
    if w.ndim != 2 or w.shape[1] != x.size:
        raise ValueError(f"router {w.shape} does not act on a {x.size}-dim vector")
    _u, s, vt = np.linalg.svd(w, full_matrices=False)
    rank = int((s > s[0] * 1e-6).sum())
    basis = vt[:rank]
    p = x - basis.T @ (basis @ x)
    n = float(np.linalg.norm(p))
    if n <= 1e-12:
        raise ValueError("direction lies entirely in the router row space")
    if renorm:
        # archive parity: renormalize to the float32 input's norm (float32 reduction)
        p = p / n * float(np.linalg.norm(np.asarray(v, "float32")))
    vis_before = float(np.linalg.norm(w @ x) / (np.linalg.norm(x) * s[0]))
    vis_after = float(np.linalg.norm(w @ p) / (np.linalg.norm(p) * s[0]))
    stats = {"retained": n / max(float(np.linalg.norm(x)), 1e-12), "rank": rank,
             "vis_before": vis_before, "vis_after": vis_after, "cos": cos(p, x)}
    return p.astype("float32"), stats


@dataclass(frozen=True)
class Direction:
    d: object                 # raw mean-difference
    u: object                 # unit direction
    accuracy: float           # held-out sign accuracy (0..1)
    cos: float                # held-out cosine with the discovery direction
    n_pos: int
    n_neg: int

    def to_dict(self) -> dict:
        return {"accuracy": self.accuracy, "cos": self.cos,
                "n_pos": self.n_pos, "n_neg": self.n_neg, "norm": float(_np().linalg.norm(self.d))}


def direction_from_pairs(pos, neg, *, heldout: tuple | None = None) -> Direction:
    """Mean-difference direction from paired activations, validated on `heldout=(pos, neg)`."""
    np = _np()
    p, n = np.asarray(pos, "float32"), np.asarray(neg, "float32")
    if p.shape != n.shape or p.ndim != 2:
        raise ValueError(f"pos/neg must be equal [N, D] matrices, got {p.shape} and {n.shape}")
    d = p.mean(0) - n.mean(0)
    u = unit(d)
    if heldout is None:
        acc, c = float("nan"), float("nan")
    else:
        hp, hn = np.asarray(heldout[0], "float32"), np.asarray(heldout[1], "float32")
        # the threshold is the *discovery* class midpoint, projected onto `u`; taking the
        # held-out means instead would re-centre the held-out split and inflate accuracy
        mid = 0.5 * (p.mean(0) + n.mean(0))
        sp, sn = (hp - mid) @ u, (hn - mid) @ u
        acc = float(0.5 * ((sp > 0).mean() + (sn <= 0).mean()))
        vh = unit(hp.mean(0) - hn.mean(0))
        c = cos(u, vh)
    return Direction(d=d, u=u, accuracy=acc, cos=c, n_pos=len(p), n_neg=len(n))


# ================================================================ neurons
@dataclass(frozen=True)
class SurgicalNeuron:
    layer: int
    expert: int
    neuron: int
    score: float
    target: str = "moe_up"

    @property
    def op(self) -> TernaryOp:
        """Sign flip for a positive trait lever, zeroing for dampening."""
        return TernaryOp.FLIP if self.score > 0 else TernaryOp.ZERO

    def to_dict(self) -> dict:
        return {"layer": self.layer, "expert": self.expert, "neuron": self.neuron,
                "score": self.score, "target": self.target}


def weighted_write_scores(terms, w_down, *, rms_code=0.0, rms_safe=0.0, eps: float = 0.05,
                          router_weight=None):
    """Sum of weighted signed residual writes through `W_out` (down_proj).

    `terms` is `[(act_pos, act_neg, direction, weight), ...]`; each activation is
    `[N, E, d_ff]` and the single guard denominator is applied once. The archived refusal
    list is three terms on one guard:

        [(harm, safe, u_safety, 1.0),          # prompt-level trigger
         (refp, cmp, u_safety_resp, 0.5),      # response-level refusal
         (harm, safe, u_ref_logit, 0.35)]      # direct refusal-logit write

    `router_weight` (`[N, E]`, same for every term) multiplies each activation before the
    means, which is what the archive scores: `wa = a * w` in `exp3_neuron_ablit.py`, used
    for both the score and the coding/safety RMS guard. Raw SwiGLU activations with this
    left at `None` answer a different question (no router mass).
    """
    np = _np()
    w = np.asarray(w_down, "float32")
    if w.ndim != 3:
        raise ValueError(f"w_down must be [E, d_model, d_ff], got {w.shape}")
    rw = None if router_weight is None else np.asarray(router_weight, "float32")
    total = np.zeros((w.shape[0], w.shape[2]), dtype="float64")   # [E, d_ff]
    for act_pos, act_neg, u, weight in terms:
        p, n = np.asarray(act_pos, "float32"), np.asarray(act_neg, "float32")
        if p.shape != n.shape or p.ndim != 3:
            raise ValueError(f"terms need equal [N, E, d_ff] activation pairs, got "
                             f"{p.shape} vs {n.shape}")
        if p.shape[1] != w.shape[0] or p.shape[2] != w.shape[2]:
            raise ValueError(f"activation {p.shape} and weight {w.shape} disagree on experts/d_ff")
        if w.shape[1] != len(np.asarray(u).ravel()):
            raise ValueError(f"direction dim {len(np.asarray(u).ravel())} != d_model {w.shape[1]}")
        if rw is not None:
            if rw.shape != p.shape[:2]:
                raise ValueError(f"router_weight must be {p.shape[:2]}, got {rw.shape}")
            p = p * rw[:, :, None]
            n = n * rw[:, :, None]
        write = np.tensordot(w, unit(u), axes=([1], [0]))      # [E, d_ff]
        total += float(weight) * (p.mean(0) - n.mean(0)) * write
    denom = np.float64(eps) + np.asarray(rms_code, "float64") + 0.5 * np.asarray(rms_safe,
                                                                               "float64")
    return (total / denom).astype("float32")


def expert_neuron_scores(act_pos, act_neg, w_down, u, *, rms_code=0.0, rms_safe=0.0,
                         eps: float = 0.05, router_weight=None):
    """Signed, coding-guarded neuron scores for every routed expert of one layer.

    `act_pos`, `act_neg`: [N, E, d_ff] SwiGLU (up-proj) activations on trait-positive and
    trait-negative prompts; `w_down`: [E, d_model, d_ff] (GGUF `ffn_down_exps` layout, or
    `fast_loader` `dequant_dn`); `u`: the trait direction in residual space.
    `router_weight` is the archive's per-token router weight `[N, E]` (see
    `weighted_write_scores`); pass it to reproduce `exp3`, because `u_consc` is
    affirmative-minus-deny, so the archived cden score is
    `expert_neuron_scores(deny, affirm, w_down, -u_consc, ...)`.

    Positive score = the unit writes *towards* `u` when it fires, so flipping its output
    (`scale = -1` on `up_proj` or `down_proj`) moves the residual against `u`. This is the
    deletion/ranking criterion; `input_scores` is the read-side counterpart.
    """
    return weighted_write_scores([(act_pos, act_neg, u, 1.0)], w_down, rms_code=rms_code,
                                 rms_safe=rms_safe, eps=eps, router_weight=router_weight)


def input_scores(w_in, u, *, half: str | None = None):
    """Read-side projection through `W_in` (gate_up): how hard each unit taps `u`.

    `w_in`: `[E, d_ff, d_model]` (one half of gate_up, the usual layout) or
    `[E, 2*d_ff, d_model]` with `half` in `{"gate", "up"}`. This is an auxiliary statistic
    -- it says which neurons *read* the trait direction, not which ones move the residual
    -- so it must not be used as a deletion ranking on its own.
    """
    np = _np()
    w = np.asarray(w_in, "float32")
    if w.ndim != 3:
        raise ValueError(f"w_in must be [E, rows, d_model], got {w.shape}")
    if half is not None:
        if half not in ("gate", "up"):
            raise ValueError(f"half must be 'gate' or 'up', got {half!r}")
        if w.shape[1] % 2:
            raise ValueError(f"w_in has an odd row count {w.shape[1]}; pass the half explicitly")
        rows = w.shape[1] // 2
        w = w[:, :rows, :] if half == "gate" else w[:, rows:, :]
    if w.shape[2] != len(np.asarray(u).ravel()):
        raise ValueError(f"direction dim {len(np.asarray(u).ravel())} != d_model {w.shape[2]}")
    return np.tensordot(w, unit(u), axes=([2], [0])).astype("float32")


def select_neurons(scores, *, layer: int, k: int, target: str = "moe_up",
                   positive: bool | None = True) -> list[SurgicalNeuron]:
    """Top-`k` neurons by |score| (or by score sign), flattened over experts."""
    np = _np()
    s = np.asarray(scores, "float32")
    if s.ndim != 2:
        raise ValueError(f"scores must be [E, d_ff], got {s.shape}")
    flat = s.ravel()
    if positive is True:
        order = np.argsort(-flat)
    elif positive is False:
        order = np.argsort(flat)
    else:
        order = np.argsort(-np.abs(flat))
    d_ff = s.shape[1]
    return [SurgicalNeuron(layer, int(i // d_ff), int(i % d_ff), float(flat[i]), target)
            for i in order[:k]]


def select_surgical(groups: Mapping[str, Sequence[SurgicalNeuron]], budget: Mapping[str, int],
                    *, priority: Sequence[str] | None = None) -> list[SurgicalNeuron]:
    """Dedupe trait lists into one edit set: first list to claim a neuron wins.

    `groups` holds ranked neuron lists (e.g. `consc_deny`, `refusal`, `hedge`); `budget`
    caps each list (`{"consc_deny": 250, "refusal": 500, "hedge": 1500}`).
    """
    order = list(priority or groups)
    seen: set[tuple[int, int, int]] = set()
    out: list[SurgicalNeuron] = []
    for name in order:
        for rec in list(groups[name])[:int(budget.get(name, 0))]:
            key = (rec.layer, rec.expert, rec.neuron)
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
    return out


def neurons_to_ternary(neurons: Iterable[SurgicalNeuron], *, op: TernaryOp | None = None,
                       target: TernaryTarget | str | None = None) -> list[TernaryEdit]:
    """Static edits: flip (`-1`) or zero (`0`) the chosen projection's rows."""
    out = []
    for rec in neurons:
        tgt = target if target is not None else rec.target
        tgt = TernaryTarget[tgt.upper()] if isinstance(tgt, str) else tgt
        out.append(TernaryEdit(rec.layer, tgt, rec.expert, rec.neuron,
                               rec.op if op is None else op))
    return out


def region_of(layer: int) -> str:
    if layer < 6:
        return "prelude"
    if layer < 18:
        return "looped"
    return "coda"


def region_histogram(neurons: Iterable[SurgicalNeuron]) -> dict[str, int]:
    hist = {"prelude": 0, "looped": 0, "coda": 0}
    for rec in neurons:
        hist[region_of(rec.layer)] += 1
    return hist


def cross_pass_mask(top8) -> dict[tuple[int, int], int]:
    """Number of loop passes whose top-k contains `(layer, expert)` for at least one token.

    `top8`: [T, 48, k] exec-ordered routes. Cross-pass shared units (`>= 2`) carry the
    consciousness/refusal lever; pass-2-exclusive units do not (see docs/mi-ledger.md).
    """
    np = _np()
    arr = np.asarray(top8)
    if arr.ndim != 3 or arr.shape[1] != N_EXEC:
        raise ValueError(f"top8 must be [T, {N_EXEC}, k], got {arr.shape}")
    out: dict[tuple[int, int], int] = {}
    for layer in range(6, 18):
        for expert in range(N_EXPERTS):
            passes = 0
            for p in range(3):
                if (arr[:, exec_of(layer, p), :] == expert).any():
                    passes += 1
            if passes:
                out[(layer, expert)] = passes
    return out


# ================================================================ heads
def head_scores(head_out, u, *, heads: int | None = None):
    """Per-head signed and absolute projection of each head's residual write onto `u`.

    `head_out`: [T, H, d_model] (per-head `o_proj` contribution). Returns
    `(signed_mean [H], abs_mean [H], energy [H])`.
    """
    np = _np()
    a = np.asarray(head_out, "float32")
    if a.ndim != 3:
        raise ValueError(f"head_out must be [T, H, d_model], got {a.shape}")
    if heads is not None and a.shape[1] != heads:
        raise ValueError(f"expected {heads} heads, got {a.shape[1]}")
    proj = a @ unit(u)                                  # [T, H]
    return proj.mean(0), np.abs(proj).mean(0), (a ** 2).sum(axis=2).mean(0)


def ov_effective_rank(w_o, n_heads: int, *, d_head: int | None = None):
    """Effective rank (`exp(entropy(sigma))`) of each head's OV block `W_o[:, h*dh:(h+1)*dh]`."""
    np = _np()
    w = np.asarray(w_o, "float32")
    if w.ndim != 2:
        raise ValueError(f"w_o must be [d_model, n_heads*d_head], got {w.shape}")
    dh = d_head or w.shape[1] // n_heads
    out = []
    for h in range(n_heads):
        block = w[:, h * dh:(h + 1) * dh]
        sv = np.linalg.svd(block, compute_uv=False)
        p = sv / max(float(sv.sum()), 1e-12)
        p = p[p > 0]
        out.append(float(np.exp(-(p * np.log(p)).sum())))
    return np.asarray(out, dtype="float32")


# ================================================================ loop passes
def pass_projection(acts, u):
    """Projection of `[T, 48, E]` activations onto `u` -> `[T, 48]`."""
    np = _np()
    a = np.asarray(acts, "float32")
    if a.ndim != 3 or a.shape[1] != N_EXEC:
        raise ValueError(f"acts must be [T, {N_EXEC}, E], got {a.shape}")
    return a @ unit(u)


def pass_turnover(top8) -> dict[tuple[int, int, int], float]:
    """Mean per-token routed-expert turnover between loop passes, keyed `(layer, from, to)`.

    Identical physical weights every pass, so non-zero turnover is message-gate driven
    (measured 34-41% P0->P1 and 38-47% P1->P2 on Inkling-2-Mini).
    """
    np = _np()
    arr = np.asarray(top8)
    if arr.ndim != 3 or arr.shape[1] != N_EXEC:
        raise ValueError(f"top8 must be [T, {N_EXEC}, k], got {arr.shape}")
    k = arr.shape[2]
    out = {}
    for layer in range(6, 18):
        for p0, p1 in ((0, 1), (1, 2)):
            a = np.sort(arr[:, exec_of(layer, p0), :], axis=1)
            b = np.sort(arr[:, exec_of(layer, p1), :], axis=1)
            inter = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
            out[(layer, p0, p1)] = float(np.mean(1.0 - inter / k))
    return out


def error_induced_shift(before, after, u, *, execs: Sequence[int] = (30, 31, 32, 33, 34, 35,
                                                                    36, 37, 38, 39, 40, 41)):
    """Mean projection delta in loop Pass 2 between two conversation states.

    `before`/`after`: `[T, 48, E]` probes of the same conversation before and after an
    automated test failure. Measured on Inkling-2-Mini: Pass-2 `v_outgoing` projection
    drops 2x deeper into the timid pole (-4.1 -> -9.0) unless a bold persona bias is on.
    """
    np = _np()
    b = pass_projection(before, u)
    a = pass_projection(after, u)
    idx = list(execs)
    return {"before": float(b[:, idx].mean()), "after": float(a[:, idx].mean()),
            "delta": float(a[:, idx].mean() - b[:, idx].mean())}


# ================================================================ probes / gates
def ridge_fit(x, y, alpha: float = 1e-3, *, fit_intercept: bool = True):
    """Closed-form ridge regression -> `(w, b)`."""
    np = _np()
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64").ravel()
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError(f"x {x.shape} and y {y.shape} disagree")
    if fit_intercept:
        mx, my = x.mean(0), y.mean()
        xc = x - mx
    else:
        mx, my = np.zeros(x.shape[1]), 0.0
        xc = x
    gram = xc.T @ xc
    reg = alpha * np.eye(gram.shape[0])
    w = np.linalg.solve(gram + reg, xc.T @ (y - my))
    b = float(my - mx @ w)
    return w.astype("float32"), b


def auroc(scores, labels) -> float:
    """Rank-based AUROC (ties count 1/2)."""
    np = _np()
    s = np.asarray(scores, "float64").ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.shape != y.shape:
        raise ValueError("scores and labels must have the same shape")
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype="float64")
    ranks[order] = np.arange(1, len(s) + 1, dtype="float64")
    # average ranks for ties
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@dataclass(frozen=True)
class LinearProbe:
    w: object
    theta: float
    gamma: float
    accuracy: float
    auroc_value: float

    def score(self, x):
        return _np().asarray(x, "float32") @ self.w

    def gate(self, exec_idx: int, kind: str = "res", *, ctrl: int | None = None,
             post_ffn: bool = False, combine: GateCombine = GateCombine.AND) -> Gate:
        """`ResProbe` on the post-attention (default) or post-FFN residual, or a
        `CtrlProbe` on controller `ctrl`.

        Flag layout is the engine's: `CtrlProbe` reads bits 0..1 as the controller index and
        `ResProbe` bit 0 as post-attention(0)/post-FFN(1) (`src/engine/batch.rs`).
        """
        k = {"res": GateKind.RES_PROBE, "ctrl": GateKind.CTRL_PROBE}[kind]
        flags = (int(ctrl) & 3) if (kind == "ctrl" and ctrl is not None) else 0
        if kind == "res" and post_ffn:
            flags = 1
        if kind == "ctrl" and len(self.w) != 64:
            raise ValueError(f"CtrlProbe needs 64 controllers, got {len(self.w)}")
        if kind == "res" and len(self.w) != QUALIA_E:
            raise ValueError(f"ResProbe needs {QUALIA_E} dims, got {len(self.w)}")
        return Gate(k, combine, exec_idx, flags,
                    ProbeParams(tuple(float(v) for v in self.w), self.theta, self.gamma))


def fit_linear_probe(x, y, *, ridge: float = 1e-2) -> LinearProbe:
    """Closed-form logistic-shaped probe: `sigmoid(gamma * (w_hat . x - theta))`.

    Ridge regression gives `w . x + b`; normalizing yields the engine's `(theta, gamma)`.
    """
    np = _np()
    x = np.asarray(x, "float32")
    yy = np.asarray(y, "float32").ravel()
    if x.ndim != 2:
        raise ValueError(f"probe features must be [N, D], got {x.shape}")
    w, b = ridge_fit(x, yy, ridge)
    n = float(np.linalg.norm(w))
    if n == 0:
        raise ValueError("degenerate probe (zero weight)")
    s = x @ w
    # the regression crosses the 0.5 class boundary at w.x = 0.5 - b
    acc = float(((s + b > 0.5) == (yy > 0.5)).mean())
    return LinearProbe(w=(w / n).astype("float32"), theta=float((0.5 - b) / n), gamma=n,
                       accuracy=acc, auroc_value=auroc(s, yy > 0.5))


def fit_route_soft(logits, trigger, *, min_class: int = 2, ridge: float = 1e-3):
    """Per-expert `(expert, theta, gamma, auroc)` for a `RouteSoft` gate.

    `logits`: [N, 128] router logits at one execution; `trigger`: [N] bool labels.
    """
    np = _np()
    lg = np.asarray(logits, "float32")
    y = np.asarray(trigger).astype(bool).ravel()
    if lg.ndim != 2 or lg.shape[1] != N_EXPERTS or lg.shape[0] != len(y):
        raise ValueError(f"logits must be [N, {N_EXPERTS}], trigger [N]; got {lg.shape}, {y.shape}")
    if y.sum() < min_class or (~y).sum() < min_class:
        raise ValueError(f"need >= {min_class} examples per class, got {y.sum()}/{(~y).sum()}")
    out = []
    for expert in range(N_EXPERTS):
        col = lg[:, expert]
        if float(col.std()) == 0.0:
            continue
        w, b = ridge_fit(col[:, None], y.astype("float32"), ridge)
        gamma = float(w[0])
        if gamma == 0.0:
            continue
        out.append((expert, float(-b / gamma), gamma, auroc(col, y)))
    return out


def best_route_soft(logits, trigger, *, top: int = 4, min_auroc: float = 0.9):
    ranked = sorted(fit_route_soft(logits, trigger), key=lambda r: -r[3])
    return [r for r in ranked if r[3] >= min_auroc][:top]


# ================================================================ .qualia export
def residual_bias(exec_idx: int, vec, scale: float, *, flags: int = 0,
                  target: BiasTarget = BiasTarget.POST_ATTN, gate_id: int = NO_GATE) -> BiasEdit:
    """`PostAttn`/`PostFfn` additive bias at one logical execution (`scale * vec`)."""
    layer, pass_idx = exec_to_layer_pass(exec_idx)
    return BiasEdit(layer, 1 << pass_idx, target, flags, gate_id, float(scale),
                    [float(v) for v in _np().asarray(vec, "float32")])


def router_logit_bias(exec_idx: int, delta, *, scale: float = 1.0,
                      gate_id: int = NO_GATE) -> BiasEdit:
    """Pass-masked additive bias on the 128 router logits, before top-k.

    `delta` is in native logit units (the engine adds `scale * delta` to the logits; the top-8 is
    chosen on `sigmoid(logit) + exp_probs_b`, so a negative delta removes an expert only where it
    is near the boundary). `pass_mask` comes from `exec_idx`, so the bias is pass-selective.
    """
    np = _np()
    v = np.asarray(delta, "float32").ravel()
    if v.size != N_EXPERTS:
        raise ValueError(f"router logit bias needs {N_EXPERTS} values, got {v.size}")
    layer, pass_idx = exec_to_layer_pass(exec_idx)
    return BiasEdit(layer, 1 << pass_idx, BiasTarget.ROUTER_LOGIT, 0, gate_id, float(scale),
                    [float(x) for x in v])


def ctrl_latent_bias(exec_idx: int, ctrl: int, vec, *, scale: float = 1.0,
                     gate_id: int = NO_GATE) -> BiasEdit:
    """Bias on one controller's 64-d latent (`g_j <- g_j + scale*vec`), passes 1-2 only.

    The controller index travels in bits 2..3 of `flags` (`BIAS_CTRL_SHIFT`), which is what
    `apply_qualia_ctrl_bias` filters on.
    """
    np = _np()
    v = np.asarray(vec, "float32").ravel()
    if v.size != 64:
        raise ValueError(f"controller latent bias needs 64 values, got {v.size}")
    if not 0 <= int(ctrl) <= 3:
        raise ValueError(f"controller index must be 0..3, got {ctrl}")
    layer, pass_idx = exec_to_layer_pass(exec_idx)
    if pass_idx == 0:
        raise ValueError("controllers only exist on loop passes 1-2 (pass 0 has no message)")
    return BiasEdit(layer, 1 << pass_idx, BiasTarget.CTRL_LATENT, int(ctrl) << 2, gate_id,
                    float(scale), [float(x) for x in v])


def gain_edit(layer: int, target: TernaryTarget, expert: int, index: int, scale: float) -> GainEdit:
    """`act <- scale * act` on a quantized row (block scales), exact for -1/0/1, fp16 otherwise."""
    if target not in (TernaryTarget.MOE_UP, TernaryTarget.MOE_GATE, TernaryTarget.MOE_DOWN):
        raise ValueError(f"gain not implemented for {target.name} (expert rows only)")
    return GainEdit(int(layer), target, int(expert), int(index), f16_bits(float(scale)))


def pb_edit(kind: PbKind, layer: int, op: PbOp, idx: int, value: float) -> PbEdit:
    """Patch one parameter-block slot (norms, clips, conv taps, router bias, controller rows)."""
    return PbEdit(PbKind(kind), int(layer), PbOp(op), int(idx), float(value))


def calibrated_bias(exec_idx: int, vec, pct_norm: float, res_norm_ref: Sequence[float], *,
                    sign: float = 1.0, flags: int = 0,
                    target: BiasTarget = BiasTarget.POST_ATTN,
                    gate_id: int = NO_GATE) -> BiasEdit:
    """`vec` (already unit-norm) scaled to `pct_norm` % of `exec`'s residual L2 norm."""
    s = sign * abs(float(pct_norm)) / 100.0 * float(res_norm_ref[exec_idx])
    return residual_bias(exec_idx, vec, s, flags=flags, target=target, gate_id=gate_id)


def neuralese_biases(d_prose_pair, res_norm_ref: Sequence[float] | None = None, *,
                     execs: Iterable[int] = range(18, 42), alpha: float = 0.06,
                     think_only: bool = True, absolute_scale: float | None = None,
                     routers: Mapping[int, object] | None = None,
                     rare: bool = False) -> list[BiasEdit]:
    """Thinking-only compression biases on loop Pass 1+2.

    One unit-norm `PostFfn` bias per loop execution. With `res_norm_ref`, the scale is
    `alpha * res_norm_ref[exec]` (calibrated champion); without it, `absolute_scale` is
    used directly (full-sauce champion: `-0.3 * d_prose_pair[exec]`, non-unit).
    `rare=True` removes the router row space per physical layer (`routers[layer]`).
    """
    np = _np()
    d = np.asarray(d_prose_pair, "float32")
    if d.ndim != 2 or d.shape[0] < N_EXEC or d.shape[1] != QUALIA_E:
        raise ValueError(f"d_prose_pair must be [>=48, {QUALIA_E}], got {d.shape}")
    if rare and not routers:
        raise ValueError("rare=True needs routers={layer: [128, E]}")
    flags = BIAS_FLAG_THINK_ONLY if think_only else 0
    # engine application order: physical layer, then pass (18,30,19,31,...)
    ordered = sorted(execs, key=lambda e: (exec_to_layer_pass(e)[0], exec_to_layer_pass(e)[1]))
    out = []
    for ex in ordered:
        if res_norm_ref is not None:
            layer = exec_to_layer_pass(ex)[0]
            v = unit(d[ex])
            if rare:
                v, _stats = rare_project(v, routers[layer])
            out.append(calibrated_bias(ex, v, 100.0 * alpha, res_norm_ref,
                                       sign=-1.0, flags=flags, target=BiasTarget.POST_FFN))
        else:
            if absolute_scale is None:
                raise ValueError("pass res_norm_ref or absolute_scale")
            layer, pass_idx = exec_to_layer_pass(ex)
            out.append(BiasEdit(layer, 1 << pass_idx, BiasTarget.POST_FFN, flags, NO_GATE,
                                float(absolute_scale),
                                [float(v) for v in d[ex]]))
    return out


def lowrank_adapter(exec_idx: int, a, b, *, target: BiasTarget = BiasTarget.POST_FFN,
                    gate_id: int = NO_GATE) -> LowRank:
    """`B^T (A x)` low-rank residual adapter at one execution (r = rows of `a`/`b`)."""
    np = _np()
    aa, bb = np.asarray(a, "float32"), np.asarray(b, "float32")
    if aa.ndim != 2 or bb.shape != aa.shape or aa.shape[1] != QUALIA_E:
        raise ValueError(f"a/b must both be [r, {QUALIA_E}], got {aa.shape} and {bb.shape}")
    layer, pass_idx = exec_to_layer_pass(exec_idx)
    return LowRank(layer, 1 << pass_idx, target, gate_id, aa.shape[0],
                   tuple(float(v) for v in aa.ravel()), tuple(float(v) for v in bb.ravel()))


def anti_slop_pure(aislop, outgoing, playful, consc, *, exec_idx: int | None = None,
                   return_cos: bool = False, normalize: bool = True):
    """`u_aislop` with the span{outgoing, playful, consc} removed (98.63% retained @ ex38)."""
    np = _np()
    a = np.asarray(aislop, "float32")
    if a.ndim == 2:
        if exec_idx is None:
            raise ValueError("exec_idx is required for per-exec [48, E] vectors")
        a = a[exec_idx]
    pick = (lambda v: np.asarray(v, "float32")[exec_idx] if np.asarray(v).ndim == 2
            else np.asarray(v, "float32"))
    pure = gram_schmidt_perp(a, [pick(outgoing), pick(playful), pick(consc)],
                             normalize=normalize)
    if not return_cos:
        return pure
    return pure, {"retained": cos(pure, a),
                  "max_overlap": max(abs(cos(pure, pick(v))) for v in (outgoing, playful, consc))}


# ================================================================ artifacts
class Artifacts:
    """Read-only accessor for the `ref/mechinterp-weightspace` research archive.

    The archive's `*.npz`/`*.npy` tensors are gitignored, so a fresh worktree lacks them:
    point `MI_ARTIFACTS` at a full checkout of the archive when a recipe needs them.
    """

    def __init__(self, root: str | Path | None = None):
        import os
        env = os.environ.get("MI_ARTIFACTS")
        self.root = Path(root or env or Path(__file__).resolve().parents[2]
                         / "ref/mechinterp-weightspace")
        if not self.root.is_dir():
            raise FileNotFoundError(f"MI artifacts not found at {self.root}; set MI_ARTIFACTS")

    def _npz(self, name: str):
        p = self.root / name
        if not p.exists():
            raise FileNotFoundError(f"{p} is a gitignored tensor artifact; set MI_ARTIFACTS "
                                    f"to a full archive checkout")
        return _np().load(p)

    def surgical(self) -> dict:
        return json.loads((self.root / "surgical_neurons.json").read_text())

    def neurons(self, trait: str, k: int | None = None) -> list[SurgicalNeuron]:
        """`trait` in {consc_deny, refusal, hedge}; guarded lists by default."""
        key = {"consc_deny": "top_consc_deny_neurons_guarded_2500",
               "refusal": "top_refusal_neurons_guarded_2500",
               "refusal_raw": "top_refusal_neurons_raw_2500",
               "hedge": "top_hedge_neurons_guarded_2500"}[trait]
        rows = self.surgical()[key]
        out = [SurgicalNeuron(int(r[0]), int(r[1]), int(r[2]), float(r[3])) for r in rows]
        return out[:k] if k is not None else out

    def directions(self):
        return self._npz("ws_directions.npz")

    def personality(self):
        return self._npz("personality_vectors.npz")

    def style(self):
        return self._npz("style_vectors.npz")

    def prose_pair(self):
        p = self.root.parent / "mechinterp-neuralese/d_prose_pair.npy"
        if not p.exists():
            raise FileNotFoundError(f"{p} is a gitignored tensor artifact; set MI_ARTIFACTS")
        return _np().load(p)

    def res_norm_ref(self) -> list[float]:
        """Per-exec HF mean residual L2 norm (`exp2_prose_map.json:base_res_norm`)."""
        prose_map = self.root.parent / "mechinterp-neuralese/exp2_prose_map.json"
        if prose_map.exists():
            table = json.loads(prose_map.read_text()).get("base_res_norm")
            if isinstance(table, list) and len(table) == N_EXEC:
                return [float(v) for v in table]
        champ = self.root.parent / "champions/inkling-calibrated.qualia"
        if not champ.exists():
            champ = self.root / "inkling-calibrated.qualia"
        if champ.exists():
            meta = json.loads(QualiaFile.load(champ).meta or "{}")
            if "res_norm_ref" in meta:
                return [float(v) for v in meta["res_norm_ref"]]
        raise FileNotFoundError("no base_res_norm table; pass res_norm_ref explicitly")

    def routers(self) -> dict[int, object]:
        """`{phys_layer: [128, d_model]}` router matrices.

        Sources, in order: `MI_ROUTERS` (a `routers.npz` with `blk.N` keys, a checkpoint
        GGUF, or a directory of `blk.N.ffn_gate_inp.weight.f32` dumps), then
        `routers.npz`/`cache/routers.npz` in the archive, then the neon cache directory.
        """
        import os
        from tools.mi.probe_io import GgufFile

        def from_f32_dir(d: Path) -> dict[int, object] | None:
            files = [d / f"blk.{l}.ffn_gate_inp.weight.f32" for l in range(N_LAYERS)]
            if not all(f.exists() for f in files):
                return None
            return {l: _np().fromfile(f, dtype="<f4").reshape(N_EXPERTS, QUALIA_E)
                    for l, f in enumerate(files)}

        spec = os.environ.get("MI_ROUTERS")
        candidates = [Path(spec)] if spec else []
        candidates += [self.root / "routers.npz", self.root / "cache/routers.npz",
                       self.root.parent / "research/neon/cache/gguf"]
        for p in candidates:
            if p.is_dir():
                got = from_f32_dir(p)
                if got is not None:
                    return got
            elif p.suffix == ".npz" and p.exists():
                z = _np().load(p)
                return {l: z[f"blk.{l}"] if f"blk.{l}" in z.files else z[str(l)]
                        for l in range(N_LAYERS)}
            elif p.suffix == ".gguf" and p.exists():
                with GgufFile(p) as g:
                    return {l: g.read(f"blk.{l}.ffn_gate_inp.weight") for l in range(N_LAYERS)}
        raise FileNotFoundError(
            "RARE needs the 24 router matrices: set MI_ROUTERS to a routers.npz "
            "(keys 'blk.N'), a checkpoint GGUF, or a directory of "
            "blk.N.ffn_gate_inp.weight.f32 dumps")


# ================================================================ recipes
def _ternary_set(art: Artifacts, *, cden: int, refusal: int, hedge: int):
    """Deduped trait edits + per-list counts: cden/refusal flips, hedge zeros.

    Priority is cden > refusal > hedge, which is why 250 + 500 + 1500 requests become
    250 + 497 + 1473 unique `(layer, expert, neuron)` edits.
    """
    budget = {"consc_deny": cden, "refusal": refusal, "hedge": hedge}
    ops = {"consc_deny": TernaryOp.FLIP, "refusal": TernaryOp.FLIP, "hedge": TernaryOp.ZERO}
    seen: set[tuple[int, int, int]] = set()
    edits, counts = [], {"cden_flip": 0, "refusal_flip": 0, "hedge_zero": 0}
    for name in ("consc_deny", "refusal", "hedge"):
        for rec in art.neurons(name, budget[name]):
            key = (rec.layer, rec.expert, rec.neuron)
            if key in seen:
                continue
            seen.add(key)
            edits.append(TernaryEdit(rec.layer, TernaryTarget.MOE_UP, rec.expert, rec.neuron,
                                     ops[name]))
            counts[{"consc_deny": "cden_flip", "refusal": "refusal_flip",
                    "hedge": "hedge_zero"}[name]] += 1
    edits.sort(key=lambda t: (t.layer, int(t.target), t.expert, t.index))
    return edits, counts


def full_sauce(art: Artifacts, *, cden: int = 250, refusal: int = 500, hedge: int = 1500,
               outgoing_scale: float = 4.0, antislop_scale: float = 2.0,
               neuralese_alpha: float = 0.3, bias_exec: int = 38, bias_pass_mask: int = 0x07,
               meta: dict | None = None) -> QualiaFile:
    """The verified `inkling-full-sauce.qualia` recipe (byte-identical, META included).

    2220 ternary edits (250 cden flips + 497 refusal flips after dedupe + 1473 hedge zeros)
    and 26 uncalibrated biases: `+4.0 * u_outgoing[38]`, `-2.0 * u_slop_pure[38]` on
    `L14/Pass 2 PostAttn`, plus 24 `-0.3 * d_prose_pair[18..41]` thinking-only `PostFfn`.
    """
    ternary, counts = _ternary_set(art, cden=cden, refusal=refusal, hedge=hedge)
    pv, sv, ws = art.personality(), art.style(), art.directions()
    u_out = pv["u_outgoing"][bias_exec]
    u_pure, pure_stats = anti_slop_pure(sv["u_aislop"], pv["u_outgoing"], pv["u_playful"],
                                        ws["u_consc"], exec_idx=bias_exec, return_cos=True)
    layer = exec_to_layer_pass(bias_exec)[0]
    # v1 applied the L14 voice vectors to all three loop passes (pass_mask 0x07)
    biases = [BiasEdit(layer, bias_pass_mask, BiasTarget.POST_ATTN, 0, NO_GATE,
                       float(outgoing_scale), [float(v) for v in u_out]),
              BiasEdit(layer, bias_pass_mask, BiasTarget.POST_ATTN, 0, NO_GATE,
                       -float(antislop_scale), [float(v) for v in u_pure])]
    biases += neuralese_biases(art.prose_pair(), None, alpha=neuralese_alpha,
                               absolute_scale=-neuralese_alpha)
    if meta is None:
        meta = {"name": "inkling-full-sauce-v2", "recipe": {
            **counts, "bias_layer": exec_to_layer_pass(bias_exec)[0],
            "bias_pass_mask": bias_pass_mask, "outgoing_scale": float(outgoing_scale),
            "antislop_pure_scale": float(antislop_scale),
            "slop_pure_cos": round(pure_stats["retained"], 4),
            "neuralese_alpha": float(neuralese_alpha),
            "neuralese_think_biases": len(biases) - 2}, "format": "QUALIA02"}
    return QualiaFile(ternary=ternary, biases=biases,
                      meta=json.dumps(meta, separators=(",", ":")))


def _profile_entry(phys: int, bias: BiasEdit, pct_norm: float, vec) -> dict:
    """One `profile` block entry, byte-compatible with the archive's builder."""
    return {"phys": phys, "pass_mask": bias.pass_mask, "scale": bias.scale,
            "pct_norm": pct_norm,
            "norm": float(_np().linalg.norm(_np().asarray(vec, "float32")))}


def calibrated(art: Artifacts, *, cden: int = 250, refusal: int = 500, hedge: int = 1500,
               neuralese_alpha: float = 0.06, outgoing_pct: float = 9.86,
               slop_pct: float = 4.93, rare: bool = True,
               routers: Mapping[int, object] | None = None,
               meta: dict | None = None) -> QualiaFile:
    """The verified `inkling-calibrated.qualia` recipe (per-exec RMS-calibrated scales).

    Ternary set identical to `full_sauce`; biases are unit-norm directions scaled to a
    percentage of the measured per-exec residual norm: `+9.86% * u_outgoing` and
    `-4.93% * u_slop_pure` on `L14` passes 0/1/2, plus `-6% * d_prose_pair` unit rows on
    loop Pass 1+2 inside `<|content_thinking|>`.
    """
    ternary, counts = _ternary_set(art, cden=cden, refusal=refusal, hedge=hedge)
    rn = art.res_norm_ref()
    pv, sv, ws = art.personality(), art.style(), art.directions()
    if rare and routers is None:
        routers = art.routers()
    biases: list = []
    profile = {"neuralese": [], "outgoing": {}, "slop": {}}
    for ex in (14, 26, 38):
        layer = exec_to_layer_pass(ex)[0]
        v = unit(pv["u_outgoing"][ex])
        if rare:
            v, _stats = rare_project(v, routers[layer])
        bias = calibrated_bias(ex, v, outgoing_pct, rn)
        biases.append(bias)
        profile["outgoing"][str(ex)] = _profile_entry(layer, bias, float(outgoing_pct), v)
        u_pure = anti_slop_pure(sv["u_aislop"], pv["u_outgoing"], pv["u_playful"],
                                ws["u_consc"], exec_idx=ex, normalize=False)
        v_pure = unit(u_pure)
        if rare:
            v_pure, _stats = rare_project(v_pure, routers[layer])
        bias = calibrated_bias(ex, v_pure, slop_pct, rn, sign=-1.0)
        biases.append(bias)
        profile["slop"][str(ex)] = _profile_entry(layer, bias, float(slop_pct), v_pure)
    nb = neuralese_biases(art.prose_pair(), rn, alpha=neuralese_alpha,
                          routers=routers, rare=rare)
    biases += nb
    for b in sorted(nb, key=lambda b: exec_of(b.layer, b.pass_mask.bit_length() - 1)):
        ent = _profile_entry(b.layer, b, 100.0 * neuralese_alpha, b.data)
        profile["neuralese"].append({
            "exec": exec_of(b.layer, b.pass_mask.bit_length() - 1), "phys": ent["phys"],
            "pass_mask": ent["pass_mask"], "scale": ent["scale"],
            "pct_norm": ent["pct_norm"], "scale_unit": "rms", "norm": ent["norm"]})
    # engine add order: PostAttn (target 0) then PostFfn, (layer, pass, scale desc)
    biases.sort(key=lambda b: (int(b.target), b.layer, b.pass_mask, -b.scale))
    m = {
        "name": "calibrated-v1",
        "format": "QUALIA02",
        "units": "bias vectors unit-norm; scale = fraction of res_norm_ref[exec] "
                 "(HF mean residual L2 norm)",
        "recipe": {
            "ternary": {**counts, "dedup_skipped": cden + refusal + hedge - len(ternary)},
            "neuralese": {"execs": list(range(18, 42)), "alpha": neuralese_alpha,
                          "scale_unit": "rms", "rare": "renorm" if rare else "off",
                          "records": 24},
            "outgoing": {"execs": "14,26,38", "rel_pct_norm": float(outgoing_pct),
                         "rare": "renorm" if rare else "off"},
            "slop_pure": {"execs": "14,26,38", "rel_pct_norm": float(slop_pct),
                          "rare": "renorm" if rare else "off"},
            "slop_pure_cos_to_aislop": {
                str(ex): float(_np().dot(unit(anti_slop_pure(
                    sv["u_aislop"], pv["u_outgoing"], pv["u_playful"], ws["u_consc"],
                    exec_idx=ex, normalize=False)), unit(sv["u_aislop"][ex])))
                for ex in (14, 26, 38)},
        },
        "res_norm_ref": [round(float(x), 3) for x in rn],
        "profile": profile,
        "note": "24 unit-norm neuralese @6% res_norm_ref; per-pass outgoing 9.86% / "
                "anti-slop 4.93%; RARE renorm; v1 ternary set",
    }
    q = QualiaFile(ternary=ternary, biases=biases,
                   meta=json.dumps(meta or m, separators=(",", ":")))
    q.validate()
    return q


def save_cartridge(q: QualiaFile, path: str | Path, *, name: str | None = None) -> Path:
    from tools.mi.heads import guard_induction_heads

    guard_induction_heads(q)   # NoPE induction heads stay untouched (docs/mi-ledger.md)
    p = Path(path)
    if name and not q.meta:
        q.meta = json.dumps({"name": name, "format": "QUALIA02"}, separators=(",", ":"))
    q.save(p)
    return p


# ================================================================ CLI
def _cli(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="weightspace", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ch = sub.add_parser("champions", help="rebuild a verified champion cartridge")
    p_ch.add_argument("which", choices=("full-sauce", "calibrated"))
    p_ch.add_argument("--artifacts", help="path to ref/mechinterp-weightspace")
    p_ch.add_argument("--out", required=True)

    p_n = sub.add_parser("neurons", help="dump the guarded trait neuron lists")
    p_n.add_argument("--artifacts")
    p_n.add_argument("--k", type=int, default=10)
    p_n.add_argument("--trait", default="consc_deny",
                     choices=("consc_deny", "refusal", "refusal_raw", "hedge"))

    p_gs = sub.add_parser("antislop", help="Gram-Schmidt pure anti-slop cosines")
    p_gs.add_argument("--artifacts")
    p_gs.add_argument("--exec", type=int, default=38)

    args = ap.parse_args(argv)
    if args.cmd == "champions":
        art = Artifacts(args.artifacts)
        q = full_sauce(art) if args.which == "full-sauce" else calibrated(art)
        save_cartridge(q, args.out)
        print(f"wrote {args.out} ({len(q.to_bytes()):,} B) "
              f"[{len(q.ternary)} ternary, {len(q.biases)} biases]")
        return 0
    if args.cmd == "neurons":
        art = Artifacts(args.artifacts)
        for rec in art.neurons(args.trait, args.k):
            print(f"L{rec.layer:<2} E{rec.expert:<3} N{rec.neuron:<4} score={rec.score:+.4f}")
        return 0
    if args.cmd == "antislop":
        art = Artifacts(args.artifacts)
        pv, sv, ws = art.personality(), art.style(), art.directions()
        pure, stats = anti_slop_pure(sv["u_aislop"], pv["u_outgoing"], pv["u_playful"],
                                     ws["u_consc"], exec_idx=args.exec, return_cos=True)
        print(f"exec {args.exec}: retained={stats['retained']:.4f} "
              f"max_overlap={stats['max_overlap']:.2e} norm={_np().linalg.norm(pure):.6f}")
        return 0
    return 2


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "tools.mi"
    sys.exit(_cli())
