#!/usr/bin/env python3
"""Per-execution contrast directions from probe captures: DoM -> CCS -> RARE -> held-out cosine.

Two captures of the same prompts under different conditions (system prompt, effort level, image,
...) give `pos` and `neg`; per execution this mines the mean-difference direction, removes shared
variance (contrastive covariance subspace), removes the router row space (RARE), and reports how
well it transfers to held-out samples. The result is a unit-norm direction bank keyed by execution
(`.npy` `[48, E]`) plus a JSON profile, i.e. the input `weightspace.residual_bias`/
`calibrated_bias`/`LinearProbe` expect.

  # one capture per condition (`inkling probe --prompts FILE --mode prefill`)
  python3 -m tools.mi.directions mine --pos target/mi/effort_none --neg target/mi/effort_high \\
      --tap res_post_ffn --out ref/mi/dirs/effort --heldout 2 --ccs-k 4

Definitions (all per execution, unit-norm output):
* `dom` -- mean(pos) - mean(neg) over discovery samples; `norm` keeps the raw magnitude.
* `ccs` -- the component of `dom` orthogonal to the top-`k` principal directions of the pooled
  *within-class* covariance. Shared variance is what both conditions already vary along, so
  taking it out stops one nuisance axis from dominating the vector.
* `rare` -- orthogonal to the router row space (`weightspace.rare_project`), renormalized.
* `heldout` -- cosine of each held-out sample's own difference with the discovery direction.

Samples are the capture's `meta["samples"]` spans (one per `--prompts` line); the last
`--heldout` samples are held out, the rest are discovery. Exact numbers depend on the tokenizer
and the quantization, so this is an engine measurement, not an HF one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402  (lazy numpy via _np())
from tools.mi.probe_io import ProbeDump  # noqa: E402
from tools.mi.qualia_io import N_EXEC, exec_to_layer_pass  # noqa: E402


def _np():
    import numpy
    return numpy


def per_sample(dump: ProbeDump, tap: str):
    """`[samples, n_exec, E]`: each sample's mean activation per execution."""
    np = _np()
    rows = dump.sample_rows(tap)
    return np.stack([r.mean(axis=0) for r in rows]).astype("float32")


def split(n_samples: int, heldout: int) -> tuple[list[int], list[int]]:
    if heldout < 0 or heldout >= n_samples:
        raise ValueError(f"need 0 <= heldout < samples, got {heldout} of {n_samples}")
    disc = list(range(n_samples - heldout))
    return disc, list(range(n_samples - heldout, n_samples))


def dom(pos, neg):
    """Mean difference per execution (`[n_exec, E]`, not normalized)."""
    np = _np()
    return (pos.mean(axis=0).astype("float64") - neg.mean(axis=0).astype("float64")).astype("float32")


def shared_basis(pos, neg, k: int):
    """Top-`k` right singular vectors of the pooled within-class deviations, `[k, E]` per exec."""
    np = _np()
    if k <= 0:
        return None
    a = pos - pos.mean(axis=0, keepdims=True)
    b = neg - neg.mean(axis=0, keepdims=True)
    x = np.concatenate([a, b], axis=0).astype("float64")          # [2S, n_exec, E]
    out = np.zeros((x.shape[1], k, x.shape[2]), dtype="float64")
    for e in range(x.shape[1]):
        _u, _s, vt = np.linalg.svd(x[:, e, :], full_matrices=False)
        take = min(k, vt.shape[0])
        out[e, :take] = vt[:take]
    return out


def ccs(d, basis, k: int):
    """Remove the shared-variance subspace from every execution's direction."""
    np = _np()
    if basis is None or k <= 0:
        return d.copy()
    out = d.astype("float64").copy()
    for e in range(d.shape[0]):
        sub = basis[e, :min(k, basis.shape[1])]
        out[e] -= sub.T @ (sub @ out[e])
    return out.astype("float32")


def unit_rows(x):
    np = _np()
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 1e-12).astype("float32")


def heldout_cos(d_unit, pos, neg, held: Sequence[int]):
    """Per held-out sample, the cosine of its own difference with the discovery direction."""
    np = _np()
    out = []
    for i in held:
        delta = (pos[i] - neg[i]).astype("float64")
        n = np.linalg.norm(delta, axis=1)
        cos = np.divide((delta * d_unit).sum(axis=1), n, out=np.zeros(d_unit.shape[0]), where=n > 1e-12)
        out.append(cos)
    return np.stack(out) if out else np.zeros((0, d_unit.shape[0]))


def mine(pos_dir: str | Path, neg_dir: str | Path, *, tap: str = "res_post_ffn", heldout: int = 2,
         ccs_k: int = 4, rare: bool = True, routers: dict | None = None) -> tuple[dict, object]:
    np = _np()
    pos, neg = ProbeDump.load(pos_dir), ProbeDump.load(neg_dir)
    if pos.execs != neg.execs:
        raise ValueError(f"exec lists differ: {pos.execs} vs {neg.execs}")
    if pos.tokens and neg.tokens and len(pos.samples) != len(neg.samples):
        raise ValueError(f"sample counts differ: {len(pos.samples)} vs {len(neg.samples)}")
    if pos.taps != neg.taps:
        raise ValueError(f"taps differ: {pos.taps} vs {neg.taps}")
    if tap not in pos.taps:
        raise KeyError(f"{tap} not captured (have {pos.taps})")
    a, b = per_sample(pos, tap), per_sample(neg, tap)
    n_s = min(a.shape[0], b.shape[0])
    disc, held = split(n_s, heldout)
    ad, bd = a[disc], b[disc]
    raw = dom(ad, bd)
    norms = np.linalg.norm(raw, axis=1)
    basis = shared_basis(ad, bd, ccs_k)
    d_ccs = ccs(raw, basis, ccs_k)
    d_unit = unit_rows(d_ccs)
    ho = heldout_cos(d_unit, a, b, held) if held else np.zeros((0, len(pos.execs)))
    ho_mean = ho.mean(axis=0) if ho.size else np.zeros(len(pos.execs))
    ho_min = ho.min(axis=0) if ho.size else np.zeros(len(pos.execs))

    profile = []
    bank = np.zeros((N_EXEC, d_unit.shape[1]), dtype="float32")
    for i, e in enumerate(pos.execs):
        phys, _pass = exec_to_layer_pass(e)
        row = {"exec": int(e), "phys": int(phys), "norm": float(norms[i]),
               "cos_ccs_raw": float(W.cos(raw[i], d_ccs[i])) if norms[i] > 0 else 0.0,
               "heldout_cos": float(ho_mean[i]), "heldout_cos_min": float(ho_min[i])}
        v = d_unit[i]
        if rare and routers is not None and np.linalg.norm(v) > 0:
            projected, stats = W.rare_project(v, routers[phys], renorm=True)
            v = W.unit(projected)
            row.update({"rare_vis": stats["vis_before"], "rare_retained": stats["retained"],
                        "cos_rare_ccs": stats["cos"]})
        bank[e] = v if np.linalg.norm(v) > 0 else 0.0
        profile.append(row)
    meta = {"pos": str(pos_dir), "neg": str(neg_dir), "tap": tap, "execs_n": len(pos.execs),
            "samples": n_s, "discovery": disc, "heldout": held, "ccs_k": int(ccs_k),
            "rare": bool(rare and routers is not None),
            "heldout_cos_mean": float(ho_mean.mean()) if ho.size else None,
            "per_exec": profile}
    return meta, bank


def router_matrices(source: str | Path | None = None) -> dict[int, object]:
    """`{phys: [128, E]}`: the checkpoint GGUF, a `blk.N.ffn_gate_inp.weight.f32` dir, or the
    archive fallback chain (`weightspace.Artifacts.routers`)."""
    import os
    if source:
        os.environ["MI_ROUTERS"] = str(source)
    return W.Artifacts(REPO / "ref/mechinterp-weightspace").routers()


def write_profile(path: Path, meta: dict) -> None:
    """One line per execution: a 48-row profile with `indent=1` is 500 lines of noise."""
    head = {k: v for k, v in meta.items() if k != "per_exec"}
    body = ",\n".join("  " + json.dumps(r) for r in meta["per_exec"])
    path.write_text(json.dumps(head, indent=1)[:-2] + ',\n "per_exec": [\n' + body + "\n ]\n}\n")


def _summary(meta: dict, top: int = 6) -> str:
    rows = [r for r in meta["per_exec"] if r["norm"] > 0]
    rows.sort(key=lambda r: -abs(r["heldout_cos"]))
    lines = [f"{meta['pos']} - {meta['neg']} @ {meta['tap']}: {len(rows)} execs, "
             f"heldout cos mean {meta['heldout_cos_mean']:+.3f}" if meta["heldout_cos_mean"] is not None else ""]
    for r in rows[:top]:
        extra = ""
        if "cos_rare_ccs" in r:
            extra = f"  rare vis {r['rare_vis']:.3f} kept {r['rare_retained']:.3f}"
        lines.append(f"  exec {r['exec']:2d} (L{r['phys']:2d}) |d| {r['norm']:6.2f} "
                     f"ccs {r['cos_ccs_raw']:+.3f} heldout {r['heldout_cos']:+.3f}{extra}")
    return "\n".join(l for l in lines if l)


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.directions", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine", help="two captures -> direction bank + profile")
    m.add_argument("--pos", required=True)
    m.add_argument("--neg", required=True)
    m.add_argument("--tap", default="res_post_ffn")
    m.add_argument("--out", required=True, help="output prefix: <out>.json and <out>.npy")
    m.add_argument("--heldout", type=int, default=2)
    m.add_argument("--ccs-k", type=int, default=4)
    m.add_argument("--no-rare", action="store_true")
    m.add_argument("--routers", help="checkpoint GGUF, routers.npz, or a blk.N f32 dir")
    a = ap.parse_args(argv)
    routers = None if a.no_rare else router_matrices(a.routers)
    meta, bank = mine(a.pos, a.neg, tap=a.tap, heldout=a.heldout, ccs_k=a.ccs_k,
                      rare=not a.no_rare, routers=routers)
    import numpy as np
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), bank)
    write_profile(out.with_suffix(".json"), meta)
    print(_summary(meta))
    print(f"wrote {out.with_suffix('.npy')} [{bank.shape[0]}, {bank.shape[1]}] and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
