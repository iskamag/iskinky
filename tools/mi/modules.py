#!/usr/bin/env python3
"""Split a composed cartridge into its named parts, so a module can be scored part by part.

The calibrated champion is one file with three kinds of content: 2,220 ternary weight edits
(consciousness/refusal/hedge neurons), a neuralese bias on all 24 loop executions, and an
`L14` bold + anti-slop bias on three executions (14/26/38 = layer 14, all passes). Comparing
modules means holding some parts fixed and dropping others, which is what this writes out:

    python3 -m tools.mi.modules --from ref/champions/inkling-calibrated.qualia --out target/mi/modules

Parts are named by their nearest known axis (`prose`, `outgoing`, `slop`), decided by cosine,
because the records carry no labels. `full` is the input re-emitted, so every arm of a
comparison is built by the same code path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402
from tools.mi.qualia_io import BiasEdit, QualiaFile, exec_of  # noqa: E402

AFFECT = ("outgoing", "slop")


def classify(bias: BiasEdit, axes: dict) -> str:
    ex = exec_of(bias.layer, bias.pass_mask.bit_length() - 1)
    v = np.asarray(bias.data, np.float32) * bias.scale
    vn = float(np.linalg.norm(v)) + 1e-12
    cos = {k: abs(float(v @ W.unit(vec[ex]))) / vn for k, vec in axes.items()}
    return max(cos, key=cos.get)


def build_axes() -> dict:
    art = W.Artifacts()
    ais = art._npz("style_vectors.npz")["u_aislop"]
    out = art.personality()["u_outgoing"]
    playful = art.personality()["u_playful"]
    consc = art._npz("ws_directions.npz")["u_consc"]
    return {"outgoing": out, "prose": art.prose_pair(),
            "slop": np.stack([W.anti_slop_pure(ais, out, playful, consc, exec_idx=e)
                              for e in range(48)])}


def split(src: Path, out: Path) -> dict:
    q = QualiaFile.load(src)
    axes = build_axes()
    tagged = [(b, classify(b, axes)) for b in q.biases]
    by = {k: [b for b, kk in tagged if kk == k] for k in axes}
    out.mkdir(parents=True, exist_ok=True)
    parts = {
        "full": (q.ternary, q.biases, "reference: every part"),
        "no_affect": (q.ternary, by["prose"], "weight edits + neuralese, affect biases dropped"),
        "neuralese_only": ([], by["prose"], "no weight edits"),
        "flips_only": (q.ternary, [], "weight edits only"),
        "affect_biases": ([], by["outgoing"] + by["slop"], "shipped affect biases only"),
        "affect_neg": ([], [BiasEdit(b.layer, b.pass_mask, b.target, b.flags, b.gate_id,
                                     -b.scale, list(b.data))
                            for b in by["outgoing"] + by["slop"]],
                       "same magnitudes, opposite sign"),
    }
    manifest = {"from": str(src), "parts": {}}
    for name, (ternary, biases, note) in parts.items():
        f = QualiaFile(ternary=list(ternary), biases=list(biases),
                       meta=json.dumps({"name": name, "from": Path(src).name, "note": note},
                                       separators=(",", ":")))
        f.save(out / f"{name}.q2")
        manifest["parts"][name] = {"ternary": len(f.ternary), "biases": len(f.biases),
                                   "note": note}
        print(f"wrote {out}/{name}.q2  ternary={len(f.ternary)} biases={len(f.biases)}  {note}")
    manifest["axis_counts"] = {k: len(v) for k, v in by.items()}
    manifest["affect_execs"] = sorted({exec_of(b.layer, b.pass_mask.bit_length() - 1)
                                       for b in by["outgoing"] + by["slop"]})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.mi.modules", description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", default="ref/champions/inkling-calibrated.qualia")
    ap.add_argument("--out", default="target/mi/modules")
    a, _unknown = ap.parse_known_args(argv)
    m = split(Path(a.src), Path(a.out))
    print(json.dumps({k: m["parts"][k]["biases"] for k in m["parts"]}, indent=1))
    print("affect execs:", m["affect_execs"])


if __name__ == "__main__":
    main()
