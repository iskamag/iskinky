#!/usr/bin/env python3
"""Teacher-forced KL of a cartridge over a tracked corpus, via `inkling kld`.

`kld` prefills each corpus line in chunks and compares the softcapped next-token distribution at
the last position of every chunk against a dump, so this is a forward-only measurement: no
generation, no PyTorch, one model load per run. It is the acceptance floor every arm needs
(`codeKL` on `code_kl.txt`, `gKL` on `general_kl.txt`); see `ref/mi/corpus/README.md`.

  # dump the base distributions once, then compare a cartridge against them
  python3 -m tools.mi.kls run --corpora code general --out ref/mi/kls/base.json
  python3 -m tools.mi.kls run --corpora code general \\
      --qualia ref/champions/inkling-calibrated.qualia --out ref/mi/kls/calibrated.json
  python3 -m tools.mi.kls compare ref/mi/kls/base.json ref/mi/kls/calibrated.json

Directions: `base_ours` is `KL(base || arm)` (the number `codeKL` is defined as), `ours_base` is
the reverse. `inkling kld` softcaps the logits (`final_logit_softcapping`) and reads one position
per chunk, so these are not the archive's HF `codeKL`; quote them as engine `kld` numbers.

Environment overrides (same names as `eval_harness`): `MI_CONTAINER`, `MI_BIN`, `MI_MODEL`,
`MI_LOCK`, `INK_VRAM_RESERVE`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]

# corpus name -> (repo-relative file, needs `--special`)
CORPORA = {
    "code": ("ref/mi/corpus/code_kl.txt", True),
    "general": ("ref/mi/corpus/general_kl.txt", False),
}

_KLD_AB = re.compile(r"KLD\(ref \|\| ours\) = ([0-9.eE+-]+)")
_KLD_BA = re.compile(r"KLD\(ours \|\| ref\) = ([0-9.eE+-]+)")
_AGREE = re.compile(r"argmax agreement (\d+)/(\d+)")
_WORST = re.compile(r"worst position (\d+): KLD ([0-9.eE+-]+)")
_NPOS = re.compile(r"kld over (\d+) positions")
_NDUMP = re.compile(r"kld dump: (\d+) positions written")


def container_path(path: str | Path, repo_root: str | Path | None = None) -> str:
    """Host path -> `/w/erisinky/...` for the `ink` container (absolute paths pass through)."""
    s = str(path)
    if s.startswith("/"):
        try:
            rel = Path(s).resolve().relative_to(Path(repo_root or REPO).resolve())
        except ValueError:
            return s
        return "/w/erisinky/" + str(rel)
    p = Path(path)
    if not p.is_absolute():
        p = Path(repo_root or REPO) / p
    return "/w/erisinky/" + str(p.resolve().relative_to(Path(repo_root or REPO).resolve()))


def parse_kld(text: str) -> dict:
    """Numbers from one `inkling kld` run (dump run or comparison run)."""
    # keep only the last lines, truncated: a cartridge META line is a whole JSON blob
    out: dict = {"raw": [ln[:200] for ln in text.strip().splitlines()[-3:]]}
    if m := _NDUMP.search(text):
        out["dumped_positions"] = int(m.group(1))
        out["dumped"] = True
    if m := _NPOS.search(text):
        out["positions"] = int(m.group(1))
    if m := _KLD_AB.search(text):
        out["base_ours"] = float(m.group(1))
    if m := _KLD_BA.search(text):
        out["ours_base"] = float(m.group(1))
    if m := _AGREE.search(text):
        out["agree"], out["agree_n"] = int(m.group(1)), int(m.group(2))
    if m := _WORST.search(text):
        out["worst_at"], out["worst"] = int(m.group(1)), float(m.group(2))
    return out


def kld(corpus: str, *, qualia: str | Path | None = None, n: int = 98304,
        container: str | None = None, bin_path: str | None = None, lock: str | None = None,
        model: str | None = None, vram_reserve: str | None = None,
        dump_dir: str | Path = "target/mi/kld") -> dict:
    """One `inkling kld` run for a named corpus; writes the base dump on first use."""
    if corpus not in CORPORA:
        raise KeyError(f"unknown corpus {corpus!r} (have {sorted(CORPORA)})")
    rel, special = CORPORA[corpus]
    src = REPO / rel
    if not src.is_file():
        raise FileNotFoundError(src)
    env = os.environ
    container = container or env.get("MI_CONTAINER", "ink")
    bin_path = bin_path or env.get("MI_BIN", "/w/erisinky/target/release/inkling")
    lock = lock or env.get("MI_LOCK", "/w/.inkling-gpu.lock")
    model = model or env.get("MI_MODEL", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf")
    vram_reserve = vram_reserve or env.get("INK_VRAM_RESERVE", "536870912")
    digest = hashlib.sha1(src.read_bytes()).hexdigest()[:12]
    ref = Path(dump_dir) / f"{corpus}-{digest}-n{n}{'-special' if special else ''}-all"
    ref_arg = container_path(ref)

    def _run(with_qualia: str | None) -> str:
        argv = ["docker", "exec", container, "flock", lock, "env", f"INK_VRAM_RESERVE={vram_reserve}",
                bin_path, "kld", "-m", model, "-f", container_path(src), "--ref", ref_arg, "-n", str(n),
                # a tracked corpus is taken verbatim: the engine's default floors exist for raw dumps
                "--min-tokens", "0", "--min-chars", "0"]
        if special:
            argv.append("--special")
        if with_qualia:
            argv += ["--qualia", container_path(with_qualia)]
        proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"kld failed ({proc.returncode}):\n{proc.stderr.strip()[-2000:]}")
        return proc.stdout + proc.stderr

    if not Path(str(ref) + ".kld").exists():
        # the dump is written by the container (root); create the directory there, the host checkout
        # is not writable under target/ for the build user
        subprocess.run(["docker", "exec", container, "mkdir", "-p", container_path(dump_dir)],
                       check=True, capture_output=True)
        _run(None)                       # base dump only; carries no comparison numbers
    res = parse_kld(_run(qualia))
    res.update({"corpus": corpus, "special": special, "n": n,
                "qualia": str(qualia) if qualia else None, "ref": ref_arg})
    return res


def run(corpora: Sequence[str], *, qualia: str | Path | None = None, out: str | Path | None = None,
        **kw) -> dict:
    rows = {c: kld(c, qualia=qualia, **kw) for c in corpora}
    rec = {"qualia": str(qualia) if qualia else None, "corpora": rows}
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def compare(base: str | Path | dict, arm: str | Path | dict) -> dict:
    """`KL(base || arm)` and the argmax agreement per corpus, arm minus base."""
    b = json.loads(Path(base).read_text()) if isinstance(base, (str, Path)) else base
    a = json.loads(Path(arm).read_text()) if isinstance(arm, (str, Path)) else arm
    rows = {}
    for c, ra in a["corpora"].items():
        rb = b["corpora"].get(c)
        if rb is None:
            continue
        row = {"base": {k: rb.get(k) for k in ("base_ours", "ours_base", "agree", "agree_n", "positions")},
               "arm": {k: ra.get(k) for k in ("base_ours", "ours_base", "agree", "agree_n", "positions")}}
        for k in ("base_ours", "ours_base"):
            if rb.get(k) is not None and ra.get(k) is not None:
                row[f"d_{k}"] = ra[k] - rb[k]
        if rb.get("agree") is not None and ra.get("agree") is not None:
            row["d_agree"] = ra["agree"] - rb["agree"]
        rows[c] = row
    return {"base": b.get("qualia"), "arm": a.get("qualia"), "corpora": rows}


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.kls", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one model load per corpus; dumps the base once")
    r.add_argument("--corpora", nargs="+", default=["code", "general"], choices=sorted(CORPORA))
    r.add_argument("--qualia")
    r.add_argument("--out")
    r.add_argument("-n", type=int, default=98304, help="tokens read from the corpus (default 98304)")
    r.add_argument("--dump-dir", default="target/mi/kld")
    c = sub.add_parser("compare", help="arm vs base per corpus")
    c.add_argument("base")
    c.add_argument("arm")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        rec = run(a.corpora, qualia=a.qualia, out=a.out, n=a.n, dump_dir=a.dump_dir)
        for name, row in rec["corpora"].items():
            print(f"{name:8s} KL(base||arm) {_fmt(row.get('base_ours'))}  "
                  f"KL(arm||base) {_fmt(row.get('ours_base'))}  "
                  f"argmax {_fmt(row.get('agree'))}/{_fmt(row.get('agree_n'))}  "
                  f"positions {_fmt(row.get('positions'))}")
        return 0
    res = compare(a.base, a.arm)
    print(f"base {res['base'] or '(no cartridge)'}  ->  arm {res['arm'] or '(no cartridge)'}")
    for name, row in res["corpora"].items():
        print(f"{name:8s} KL(base||arm) {_fmt(row['base']['base_ours'])} -> {_fmt(row['arm']['base_ours'])} "
              f"(d {_fmt(row.get('d_base_ours'))})  "
              f"argmax {_fmt(row['arm']['agree'])}/{_fmt(row['arm']['agree_n'])} "
              f"(d {_fmt(row.get('d_agree'))})")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
