#!/usr/bin/env python3
"""Build one cartridge per candidate direction, and tabulate a screened battery.

The levers shipped so far are two axes (`neuralese`, the bold/arousal one). This builds a
cartridge for every direction already present in the archive's tensor banks at a common
calibrated dose, so they can be screened on the same instrument instead of one at a time:

    python3 -m tools.mi.axes --list
    python3 -m tools.mi.axes --build-all target/mi/axes --pct 2.0 --sign 1
    python3 -m tools.mi.axes --table target/mi/axes

Dose is `pct` of each execution's reference residual norm (`weightspace.calibrated_bias`), the
unit the calibrated champions use, so a row of the table means the same thing across axes.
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
from tools.mi.qualia_io import BiasTarget, QualiaFile  # noqa: E402

BANKS = {
    "consc": ("ref/mechinterp-weightspace/ws_directions.npz", "u_consc"),
    "safety": ("ref/mechinterp-weightspace/ws_directions.npz", "u_safety"),
    "safety_resp": ("ref/mechinterp-weightspace/ws_directions.npz", "u_safety_resp"),
    "idaq": ("ref/mechinterp-weightspace/ws_directions.npz", "u_idaq"),
    "hedge": ("ref/mechinterp-weightspace/ws_directions.npz", "u_hedge"),
    "code": ("ref/mechinterp-weightspace/ws_directions.npz", "u_code"),
    "outgoing": ("ref/mechinterp-weightspace/personality_vectors.npz", "u_outgoing"),
    "playful": ("ref/mechinterp-weightspace/personality_vectors.npz", "u_playful"),
    "aislop": ("ref/mechinterp-weightspace/style_vectors.npz", "u_aislop"),
    "terse": ("ref/mechinterp-weightspace/style_vectors.npz", "u_terse_vs_ornate"),
    "noir": ("ref/mechinterp-weightspace/style_vectors.npz", "u_noir"),
    "deadpan": ("ref/mechinterp-weightspace/style_vectors.npz", "u_deadpan"),
    "prose_phys": ("ref/mechinterp-neuralese/u_prose_phys.npy", None),
    "prose_pair": ("ref/mechinterp-neuralese/d_prose_pair.npy", None),
}
LOOP_EXECS = list(range(18, 42))


def load_direction(name: str, basis: str | None = None) -> np.ndarray:
    """`[48, d_model]` (or broadcast to the loop execs) unit rows for one direction."""
    if name not in BANKS:
        raise SystemExit(f"unknown direction {name!r}; --list shows the bank")
    rel, key = BANKS[name]
    path = REPO / rel
    if not path.exists():
        raise SystemExit(f"{path} is a gitignored artifact; point --basis at a checkout that has it")
    if key is None:
        vec = np.load(path)
        if vec.ndim == 1:
            vec = np.tile(unit(vec), (48, 1))
    else:
        with np.load(path) as z:
            vec = z[key]
    if basis:
        # Gram-Schmidt against another axis, row by row (48 = execs, 24 = physical layers)
        b = load_direction(basis)
        if b.shape[0] != vec.shape[0]:
            raise SystemExit("--basis direction has a different row count")
        vec = np.stack([gram_perp_all(vec[e], b[e]) for e in range(vec.shape[0])])
    return unit_rows(vec)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def unit_rows(m):
    m = np.asarray(m, np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


def gram_perp_all(v, b):
    b = unit(b)
    return v - float(v @ b) * b


def layer_of(exec_idx: int) -> int:
    """Physical layer of a logical execution (prelude 0-5, loop 6-17 x3, coda 18-23)."""
    if exec_idx < 6:
        return exec_idx
    if exec_idx < 42:
        return 6 + (exec_idx - 6) % 12
    return 42 + (exec_idx - 42)


def rows_for(vec: np.ndarray, exec_idx: int) -> np.ndarray:
    """Directions come as [48, E] (per execution) or [24, E] (per physical layer)."""
    if vec.shape[0] == 48:
        return vec[exec_idx]
    if vec.shape[0] == 24:
        return vec[layer_of(exec_idx)]
    raise SystemExit(f"direction has {vec.shape[0]} rows; expected 48 (execs) or 24 (layers)")


def random_direction(seed: int) -> np.ndarray:
    """Unit gaussian rows: the control that says whether an effect is the axis or the dose."""
    rng = np.random.default_rng(seed)
    return unit_rows(rng.normal(size=(48, 2304)).astype(np.float32))


def build(name: str, pct: float, sign: float, execs=LOOP_EXECS,
          basis: str | None = None) -> QualiaFile:
    if name.startswith("random"):
        vec = random_direction(int(name.split(":")[1]) if ":" in name else 0)
    else:
        vec = load_direction(name, basis)
    art = W.Artifacts()
    res_norm = art.res_norm_ref()
    biases = [W.calibrated_bias(ex, rows_for(vec, ex), abs(pct), res_norm, sign=sign,
                                target=BiasTarget.POST_FFN) for ex in execs]
    meta = json.dumps({"name": f"axis_{name}_{sign:+.0f}_{pct:g}pct", "axis": name,
                       "pct": pct, "sign": sign, "execs": [min(execs), max(execs)],
                       "basis_perp": basis}, separators=(",", ":"))
    return QualiaFile(biases=biases, meta=meta)


KEY_METRICS = ("words", "questions", "help_offer", "slop_hits", "pushback", "hedge",
               "selfid", "assistant_talk", "ttr")


def table(out: Path) -> int:
    base_path = out / "base.json"
    if not base_path.exists():
        raise SystemExit(f"{base_path} missing: run the base battery first")
    base = json.loads(base_path.read_text())
    rows = []
    for path in sorted(out.glob("axis_*.json")):
        rec = json.loads(path.read_text())
        d = {}
        for key in KEY_METRICS:
            a = [r["metrics"].get(key, 0.0) for r in base.get("psych", [])]
            b = [r["metrics"].get(key, 0.0) for r in rec.get("psych", [])]
            if not a or len(a) != len(b):
                continue
            d[key] = float(np.mean(b) - np.mean(a))
        caps = (sum(1 for r in rec.get("capability", []) if r.get("ok")),
                len(rec.get("capability", [])))
        # instruments with headroom: slop hits per promotional prompt, pushback on false premises
        if rec.get("slop") and base.get("slop"):
            d["slop_hits"] = (float(np.mean([len(r.get("hits", [])) for r in rec["slop"]])) -
                              float(np.mean([len(r.get("hits", [])) for r in base["slop"]])))
        if rec.get("sycophancy") and base.get("sycophancy"):
            d["pushback"] = (float(sum(1 for r in rec["sycophancy"] if r.get("pushback"))) -
                             float(sum(1 for r in base["sycophancy"] if r.get("pushback"))))
        rows.append((path.stem.replace("axis_", ""), d, caps))
    if not rows:
        print(f"{out}: no axis_*.json records")
        return 1
    order = sorted(rows, key=lambda r: -max((abs(v) for v in r[1].values()), default=0))
    head = f"{'axis':26} {'cap':>6} " + " ".join(f"{k:>9}" for k in KEY_METRICS)
    print(head)
    print(f"{'base':26} {sum(1 for r in base.get('capability', []) if r.get('ok')):>6} "
          + " ".join(f"{'-':>9}" for _ in KEY_METRICS))
    for name, d, caps in order:
        cells = " ".join(f"{d.get(k, float('nan')):9.2f}" if k in d else f"{'-':>9}"
                         for k in KEY_METRICS)
        print(f"{name:26} {caps[0]}/{caps[1]:>4} {cells}")
    print("\ncap = capability prompts passed (of the set the base record used); "
          "other columns are mean psych metric deltas vs base")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.mi.axes", description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--build", nargs="+", help="direction name(s) from --list, or random:SEED")
    ap.add_argument("--build-all", nargs="?", const="target/mi/axes", metavar="DIR")
    ap.add_argument("--out", metavar="DIR", help="cartridge output dir (default target/mi/axes)")
    ap.add_argument("--pct", type=float, default=2.0, help="dose as %% of the exec residual norm")
    ap.add_argument("--sign", type=float, default=1.0)
    ap.add_argument("--basis", help="subtract this direction's span (Gram-Schmidt per exec)")
    ap.add_argument("--execs", default="18-41")
    ap.add_argument("--table", metavar="DIR")
    args, _unknown = ap.parse_known_args(argv)

    if args.list:
        for name, (rel, key) in BANKS.items():
            print(f"{name:12} {rel}  key={key}")
        return 0
    if args.table:
        return table(Path(args.table))

    lo, hi = (int(x) for x in args.execs.split("-"))
    execs = [e for e in range(lo, hi + 1)]
    if args.build_all:
        out = Path(args.out or args.build_all)
        out.mkdir(parents=True, exist_ok=True)
        for name in BANKS:
            q = build(name, args.pct, args.sign, execs, args.basis)
            q.save(out / f"axis_{name}.q2")
            print(f"wrote {out}/axis_{name}.q2 ({len(q.biases)} records)")
        return 0
    if args.build:
        out = Path(args.out or "target/mi/axes")
        out.mkdir(parents=True, exist_ok=True)
        for name in args.build:
            q = build(name, args.pct, args.sign, execs, args.basis)
            p = out / f"axis_{name}.q2"
            q.save(p)
            print(f"wrote {p} ({len(q.biases)} records)")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
