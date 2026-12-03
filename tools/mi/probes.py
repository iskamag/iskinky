#!/usr/bin/env python3
"""Fit model-computed gates from contrast captures: RouteSoft, CtrlProbe, ResProbe.

A condition (effort level, thinking vs visible text, a system prompt) gives two captures; per
execution this fits the engine's gate kinds on the rows of the discovery samples and reports the
score on held-out samples:

* `rlog`      -> `RouteSoft`: per expert `sigmoid(gamma * (logit_e - theta))`, the gate score is
                 the max over its terms (`k_route_soft_mask`, `src/hip_spec.hip`);
* `ctrl_g*`   -> `CtrlProbe`: `sigmoid(gamma * (w . g - theta))` on the 64-d controller latent;
* `res_post_*`-> `ResProbe`: the same on the residual, `flags` bit 0 = post-FFN.

  python3 -m tools.mi.probes fit --pos D/high --neg D/none --tap rlog \\
      --heldout 2 --top 4 --min-auroc 0.9 --out ref/mi/gates/effort_route.npz \\
      --qualia-out ref/mi/gates/effort_route.q2

Outputs an `.npz` (what the params are) and optionally a QUALIA02 file carrying only the gates,
so a bias can reference `gate_id` and the engine evaluates it without new code. Held-out rows are
whole samples: a per-token AUC over the discovery samples alone is optimistic, because tokens of
one reply are correlated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402
from tools.mi.probe_io import ProbeDump  # noqa: E402
from tools.mi.qualia_io import (Gate, GateCombine, GateKind, ProbeParams, QualiaFile,  # noqa: E402
                                RouteSoftParams, exec_to_layer_pass)


def _np():
    import numpy
    return numpy


ROUTE_TAPS = ("rlog",)
CTRL_TAPS = ("ctrl_g", "ctrl_g0", "ctrl_g1", "ctrl_g2", "ctrl_g3")
RES_TAPS = ("res_post_attn", "res_post_ffn")


def kind_of(tap: str) -> GateKind:
    if tap in ROUTE_TAPS:
        return GateKind.ROUTE_SOFT
    if tap in CTRL_TAPS:
        return GateKind.CTRL_PROBE
    if tap in RES_TAPS:
        return GateKind.RES_PROBE
    raise KeyError(f"{tap} has no gate kind (have {ROUTE_TAPS + CTRL_TAPS + RES_TAPS})")


def ctrl_index(tap: str) -> int:
    return 3 if tap == "ctrl_g" else int(tap[-1])


def rows_by_sample(dump: ProbeDump, tap: str):
    """`[rows, n_exec, dim]` for one tap (the capture's own row order)."""
    if tap not in dump.taps:
        raise KeyError(f"{tap} not captured (have {dump.taps})")
    return dump.tap(tap)


def think_text_labels(dump: ProbeDump) -> "object":
    """`1` inside the thinking span, `0` in the visible reply after it, `-1` before the opener.

    Uses the capture's own `meta["think"]` (the engine's `advance_think_tok` state), so the
    negative class is the visible reply, not the system/user prompt.
    """
    np = _np()
    bits = dump.think
    if bits is None:
        raise ValueError(f"{dump.root}: no think state captured (re-run probe with this build)")
    lab = np.full(len(bits), -1, dtype=np.int8)
    for a, n in dump.samples:
        span = bits[a:a + n]
        if not span.any():
            continue                                  # never entered thinking
        first = int(np.argmax(span))
        lab[a + first:a + n] = 1
        after = np.where(~span[first:])[0]
        if after.size:
            lab[a + first + int(after[0]):a + n] = 0
    return lab


def youden_threshold(z, y) -> float:
    """Cut on `z` that maximizes TPR - FPR: a threshold with a stated error trade-off instead of
    the logistic fit's p=0.5 crossing (which is where the *fit* is 50/50, not where the rows are).
    """
    np = _np()
    z = np.asarray(z, "float64").ravel()
    y = np.asarray(y).astype(bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("a threshold needs both classes")
    order = np.argsort(z, kind="mergesort")
    zs, ys = z[order], y[order]
    # a cut between zs[i] and zs[i+1] predicts positive for everything after it
    tpr = (n_pos - np.cumsum(ys)[:-1]) / n_pos
    fpr = (n_neg - np.cumsum(~ys)[:-1]) / n_neg
    i = int(np.argmax(tpr - fpr))
    return float((zs[i] + zs[i + 1]) / 2.0)


def calibrate_route_terms(terms, x, y, *, candidates: int = 200):
    """Shift every term's `theta` by one common offset so the gate fires where Youden says.

    A `RouteSoft` gate has no single threshold (`max_e sigmoid(gamma_e*(logit_e - theta_e))`), but
    the score is monotone in a common shift, so one offset calibrates the whole gate. Without this
    the logistic fit's `theta` is where *that expert's* fit is 50/50, which on real rows can fire
    everywhere (TPR 1.0 and FPR 1.0) while the ranking (AUC) is fine.
    """
    np = _np()
    z = np.asarray(x, "float64")[:, [t[0] for t in terms]]
    th = np.array([t[1] for t in terms], dtype="float64")
    ga = np.array([t[2] for t in terms], dtype="float64")
    ys = np.asarray(y).astype(bool)
    s = (z - th).max(axis=1)
    grid = np.unique(np.quantile(s, np.linspace(0, 1, max(2, min(candidates, s.size)))))
    best_shift, best_j = 0.0, -2.0
    for d in grid:
        score = (1.0 / (1.0 + np.exp(-ga * (z - th - d)))).max(axis=1)
        fire = score > 0.5
        j = float(fire[ys].mean() - fire[~ys].mean()) if ys.any() and (~ys).any() else -2.0
        if j > best_j:
            best_shift, best_j = float(d), j
    return [(t[0], float(t[1] + best_shift), float(t[2]), t[3]) if len(t) > 3 else
            (t[0], float(t[1] + best_shift), float(t[2])) for t in terms]


def sample_mask(dump: ProbeDump, samples: Sequence[int]) -> "object":
    np = _np()
    m = np.zeros(len(dump.tokens), dtype=bool)
    for i in samples:
        a, n = dump.samples[i]
        m[a:a + n] = True
    return m


def fit(pos_dir, neg_dir, tap: str, *, heldout: int = 2, top: int = 4, min_auroc: float = 0.9,
        execs: Sequence[int] | None = None, labels: bool = False, calibrate: bool = True):
    """Fit each execution's gate; returns a dict of arrays + a summary list.

    `labels=True` reads one capture (`pos_dir`) and labels its rows with `think_text_labels`
    (thinking vs visible reply) instead of two captures. `calibrate` moves `theta` to the
    operating point that maximizes TPR - FPR on the discovery rows, instead of the p=0.5 crossing.
    """
    np = _np()
    pos = ProbeDump.load(pos_dir)
    if labels:
        neg = pos
        lab = think_text_labels(pos)
        sample_of = np.full(len(lab), -1, dtype=np.int64)
        for si, (a, n) in enumerate(pos.samples):
            sample_of[a:a + n] = si
        disc = list(range(len(pos.samples) - heldout))
        held = list(range(len(pos.samples) - heldout, len(pos.samples)))
        in_d = np.isin(sample_of, disc)
        in_h = np.isin(sample_of, held)
        pm, nm = in_d & (lab == 1), in_d & (lab == 0)
        ph, nh = in_h & (lab == 1), in_h & (lab == 0)
    else:
        neg = ProbeDump.load(neg_dir)
        if pos.execs != neg.execs or pos.taps != neg.taps:
            raise ValueError("captures must share execs and taps")
        n_s = min(len(pos.samples), len(neg.samples))
        disc, held = range(n_s - heldout), range(n_s - heldout, n_s)
        pm, nm = sample_mask(pos, disc), sample_mask(neg, disc)
        ph, nh = sample_mask(pos, held), sample_mask(neg, held)
    kind = kind_of(tap)
    out = {"exec": [], "kind": [], "flags": [], "terms": [], "auroc": [], "tpr": [], "fpr": []}
    gates = []
    summary = []
    for i, e in enumerate(pos.execs):
        if execs is not None and e not in execs:
            continue
        xp, xn = pos.tap(tap)[:, i, :], neg.tap(tap)[:, i, :]
        xd = np.concatenate([xp[pm], xn[nm]]).astype("float32")
        yd = np.concatenate([np.ones(pm.sum()), np.zeros(nm.sum())])
        xh = np.concatenate([xp[ph], xn[nh]]).astype("float32")
        yh = np.concatenate([np.ones(ph.sum()), np.zeros(nh.sum())])
        if yd.size == 0 or yh.size == 0:
            raise ValueError("heldout leaves no discovery or held-out rows")
        if yd.min() == yd.max():
            continue
        # `ctrl_g`/`res_post_*` are zero-padded where the tap cannot fire (ctrl outside the loop
        # passes), which is a constant feature and a zero probe; skip rather than fit noise
        if float(xd.std(axis=0).max()) == 0.0:
            continue
        if kind == GateKind.ROUTE_SOFT:
            terms = W.best_route_soft(xd, yd, top=top, min_auroc=min_auroc)
            if not terms:
                continue
            if calibrate:
                terms = calibrate_route_terms(terms, xd, yd)
            # gate score is the max over terms; that is what the engine computes
            def score(x):
                s = [-np.inf] * x.shape[0]
                for _expert, theta, gamma, _auc in terms:
                    v = 1.0 / (1.0 + np.exp(-gamma * (x[:, _expert] - theta)))
                    s = np.maximum(s, v)
                return np.asarray(s)
            params, flags, extra = RouteSoftParams(tuple((int(x), float(t), float(g))
                                                         for x, t, g, _ in terms)), 0, list(terms)
        else:
            probe = W.fit_linear_probe(xd, yd)
            theta = youden_threshold(xd.astype("float64") @ probe.w, yd) if calibrate else probe.theta
            params = ProbeParams(tuple(float(v) for v in probe.w), float(theta), probe.gamma)
            flags = ctrl_index(tap) if kind == GateKind.CTRL_PROBE else (1 if tap == "res_post_ffn" else 0)
            # score at the gate's own theta, so tpr/fpr describe the record that is written
            score = lambda x: 1.0 / (1.0 + np.exp(-probe.gamma * (x @ probe.w - theta)))  # noqa: E731
            extra = None
        ho = W.auroc(score(xh), yh) if yh.size and 0 < yh.sum() < yh.size else float("nan")
        fire = score(xh) > 0.5
        tpr = float(fire[yh == 1].mean()) if (yh == 1).any() else float("nan")
        fpr = float(fire[yh == 0].mean()) if (yh == 0).any() else float("nan")
        out["exec"].append(int(e))
        out["kind"].append(int(kind))
        out["flags"].append(int(flags))
        out["auroc"].append(float(ho))
        out["tpr"].append(tpr)
        out["fpr"].append(fpr)
        out["terms"].append(json.dumps(extra if extra is not None else [
            params.theta, params.gamma], default=float))
        gates.append(Gate(kind, GateCombine.AND, int(e), int(flags), params))
        summary.append({"exec": int(e), "phys": int(exec_to_layer_pass(e)[0]),
                        "kind": kind.name, "auroc_heldout": float(ho),
                        "tpr_heldout": tpr, "fpr_heldout": fpr,
                        "terms": extra if extra is not None else
                        {"theta": params.theta, "gamma": params.gamma}})
    return out, gates, summary


def _summary_lines(summary, top: int = 8) -> list[str]:
    ranked = sorted(summary, key=lambda r: -(r["auroc_heldout"] if r["auroc_heldout"] == r["auroc_heldout"] else -1))
    lines = [f"{len(summary)} gates fitted"]
    for r in ranked[:top]:
        t = r["terms"]
        head = (f"  exec {r['exec']:2d} (L{r['phys']:2d}) {r['kind']:10s} "
                f"heldout AUC {r['auroc_heldout']:.3f}")
        if isinstance(t, list):
            best = max(t, key=lambda z: z[3])
            head += f"  top expert {best[0]} (auc {best[3]:.3f}, theta {best[1]:+.2f}, gamma {best[2]:+.2f})"
        else:
            head += f"  gamma {t['gamma']:+.2f} theta {t['theta']:+.2f}"
        lines.append(head)
    return lines


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.probes", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="two captures -> engine gates")
    f.add_argument("--pos", help="capture of the positive condition (or the only capture with --label)")
    f.add_argument("--neg", help="capture of the negative condition")
    f.add_argument("--tap", required=True)
    f.add_argument("--label", choices=("think-text",),
                   help="derive the labels from one capture's engine think state")
    f.add_argument("--no-calibrate", action="store_true",
                   help="keep the logistic p=0.5 crossing instead of the Youden operating point")
    f.add_argument("--heldout", type=int, default=2)
    f.add_argument("--top", type=int, default=4, help="RouteSoft terms per gate (experts by AUC)")
    f.add_argument("--min-auroc", type=float, default=0.9)
    f.add_argument("--execs", help="comma-separated execution indices (default: every captured)")
    f.add_argument("--out", required=True, help="npz with the fitted parameters")
    f.add_argument("--qualia-out", help="QUALIA02 file carrying only these gates")
    a = ap.parse_args(argv)
    execs = [int(x) for x in a.execs.split(",")] if a.execs else None
    if not a.pos or (a.neg is None and not a.label):
        ap.error("--pos is required, and --neg unless --label is given")
    arrays, gates, summary = fit(a.pos, a.neg, a.tap, heldout=a.heldout, top=a.top,
                                 min_auroc=a.min_auroc, execs=execs, labels=bool(a.label),
                                 calibrate=not a.no_calibrate)
    np = _np()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: np.asarray(v) for k, v in arrays.items()},
             summary=json.dumps(summary))
    prof = {"pos": str(a.pos), "neg": str(a.neg) if a.neg else None, "label": a.label,
            "calibrate": not a.no_calibrate, "tap": a.tap, "heldout": a.heldout,
            "top": a.top, "min_auroc": a.min_auroc, "gates": summary}
    out.with_suffix(".json").write_text(json.dumps(prof, indent=1) + "\n")
    print("\n".join(_summary_lines(summary)))
    print(f"wrote {out} ({len(gates)} gates)")
    if a.qualia_out:
        qf = QualiaFile(gates=gates, meta=json.dumps({"kind": "fitted-gates", "tap": a.tap,
                                                      "pos": str(a.pos), "neg": str(a.neg)}))
        qf.save(a.qualia_out, validate=True)
        print(f"wrote {a.qualia_out} ({len(gates)} GATE records)")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
