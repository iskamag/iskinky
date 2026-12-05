#!/usr/bin/env python3
"""Head-level circuits on the engine: a causal induction score and a downstream influence profile,
one `inkling probe` load per head.

**Induction.** Each stimulus is a random sequence of word tokens `S` written twice. A trial line
ends at the second occurrence of `S[j]`, where an induction head attends back to the first `S[j]`
and copies `S[j+1]`; the engine's greedy next token (`probe -n 1`, `--raw`) is scored against
`S[j+1]`. The same prefix in the *first* copy is the control: nothing in a random sequence says
what `S[j+1]` is, so that rate bounds guessing. A head's score is the second-copy rate the base
loses when the head's output gate is closed.

**Influence.** The same cartridge is captured in prefill mode on a fixed prompt set (`res_post_ffn`
at every execution); per execution, `rms(arm - base) / rms(base)`. The head's own execution is
its direct write, later ones show where the signal reaches (across loop passes into the coda).

Both interventions are `heads.head_gate_bias` (a one-hot `ATTN_GATE_PRE` bias at -60). The
induction heads are suppressed *on purpose* here, so this module builds the records directly and
does not go through `heads.suppress_heads`' guard; nothing here is a cartridge to serve.

  python3 -m tools.mi.circuits induction make --gguf MODEL.gguf --out-prefix ref/mi/circuits/induction
  python3 -m tools.mi.circuits run --trials ref/mi/circuits/induction_trials.json \\
      --influence-prompts ref/mi/corpus/effort_contrast.txt --heads 23:0:4,9:2:17,... \\
      --out target/mi/circuits/run1
  python3 -m tools.mi.circuits score target/mi/circuits/run1 --out ref/mi/circuits/induction_heads.json
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

try:
    from tools.mi import heads as H
    from tools.mi import paths
    from tools.mi.probe_io import ProbeDump
    from tools.mi.qualia_io import QualiaFile, exec_of
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.mi import heads as H
    from tools.mi import paths
    from tools.mi.probe_io import ProbeDump
    from tools.mi.qualia_io import QualiaFile, exec_of

INDUCTION_TAP_SPEC = {"mode": "decode", "taps": ["sink"], "execs": [0]}
INDUCTION_TAP = "sink"
INFLUENCE_TAP_SPEC = {"mode": "prefill", "taps": ["res_post_ffn"], "execs": list(range(48))}
INFLUENCE_TAP = "res_post_ffn"


def _np():
    import numpy
    return numpy


# ---------------------------------------------------------------- induction stimuli
def word_tokens(vocab) -> list[int]:
    """Ids of ` word` tokens: ASCII letters only, so neighbours never merge into one pre-token."""
    return [i for i in range(len(vocab.tokens)) if (s := vocab.decode_token(i)).startswith(" ")
            and s[1:].isalpha() and s[1:].isascii() and len(s) >= 4]


def digit_tokens(vocab) -> list[int]:
    """Ids of one- or two-digit tokens: the sequence opener (`probe --prompts` trims lines, and a
    digit neither merges with the word before it nor loses a leading space)."""
    return [i for i in range(len(vocab.tokens)) if (s := vocab.decode_token(i)).isdigit() and len(s) <= 2]


def random_sequence(vocab, rng, length: int, words: Sequence[int], digits: Sequence[int]) -> list[int]:
    """`[digit, word x (length-1)]` whose text, doubled, re-encodes to exactly the doubled ids."""
    while True:
        seq = [int(digits[rng.integers(len(digits))])] + [int(words[rng.integers(len(words))])
                                                           for _ in range(length - 1)]
        if len(set(seq)) != length:
            continue                       # a repeated token would make the copy ambiguous
        if vocab.encode(vocab.decode(seq + seq).strip()) == seq + seq:
            return seq


def induction_trials(vocab, *, n_seq: int = 8, length: int = 24, seed: int = 0) -> tuple[list[str], list[dict]]:
    """`(lines, trials)` in line order: for every `S`, every `j < length - 1` as a second-copy trial
    (`S S[:j+1]` -> `S[j+1]`) and as a first-copy control (`S[:j+1]` -> `S[j+1]`)."""
    rng = _np().random.default_rng(seed)
    words, digits = word_tokens(vocab), digit_tokens(vocab)
    lines, trials = [], []
    for s in range(n_seq):
        seq = random_sequence(vocab, rng, length, words, digits)
        for j in range(length - 1):
            for kind, prefix in (("second", seq + seq[:j + 1]), ("first", seq[:j + 1])):
                lines.append(vocab.decode(prefix))
                trials.append({"seq": s, "j": j, "kind": kind, "expect": seq[j + 1]})
    return lines, trials


# ---------------------------------------------------------------- scoring
def generated_tokens(dump: ProbeDump) -> list[int]:
    """The `-n 1` decode row of every sample: the greedy token after the line's last prompt token."""
    out = []
    for a, n in dump.samples:
        if n < 2:
            raise ValueError(f"{dump.root}: sample [{a},{n}) has no decode row")
        out.append(int(dump.tokens[a + n - 1]))
    return out


def score_copy(dump: ProbeDump, trials: Sequence[dict]) -> dict:
    """Copy rates of one capture against `trials` (same line order), split by copy and position."""
    gen = generated_tokens(dump)
    if len(gen) != len(trials):
        raise ValueError(f"{dump.root}: {len(gen)} samples for {len(trials)} trials")
    hits: dict[tuple[str, int], list[int]] = {}
    for g, t in zip(gen, trials):
        hits.setdefault((t["kind"], t["j"]), []).append(int(g == t["expect"]))

    def rate(kind: str, j_min: int = 0) -> float:
        rows = [v for (k, j), v in hits.items() if k == kind and j >= j_min]
        return sum(sum(r) for r in rows) / sum(len(r) for r in rows)

    # the token after the sequence opener is never copied (its first occurrence sits next to BOS),
    # so `second_ge1` is the cleaner headline; `second` keeps every position in
    return {"second": rate("second"), "second_ge1": rate("second", 1), "first": rate("first"), "n": len(trials),
            "per_position": {j: sum(v) / len(v) for (k, j), v in sorted(hits.items()) if k == "second"}}


def influence(base: ProbeDump, arm: ProbeDump, directions=None) -> dict:
    """Per execution, `rms(arm - base) / rms(base)` of `res_post_ffn` over the teacher-forced rows,
    plus the cosine of the whole change with `directions[exec]` when a direction bank is given."""
    np = _np()
    if base.tokens != arm.tokens or base.samples != arm.samples or base.execs != arm.execs:
        raise ValueError("base and arm captures are not the same teacher-forced rows/execs")
    out = {}
    for i, e in enumerate(base.execs):
        b = base.tap(INFLUENCE_TAP)[:, i, :].astype("float64")
        delta = arm.tap(INFLUENCE_TAP)[:, i, :].astype("float64") - b
        row = {"rel": float(np.sqrt((delta ** 2).mean()) / max(np.sqrt((b ** 2).mean()), 1e-12))}
        if directions is not None:
            d = np.asarray(directions[e], "float64")
            mean = delta.mean(axis=0)                       # the direction the rows move in, on average
            row["cos_dir"] = float(mean @ d / max(float(np.linalg.norm(mean)) * np.linalg.norm(d), 1e-12))
        out[int(e)] = row
    return out


def influence_summary(profile: dict, own_execs: Sequence[int]) -> dict:
    """The edited executions, the largest downstream change, how far the change reaches."""
    rel = {int(e): r["rel"] for e, r in profile.items()}
    own = [int(e) for e in own_execs]
    later = {e: r for e, r in rel.items() if e > max(own)}
    top = max(later, key=later.get) if later else None
    return {"own_max": max(rel[e] for e in own), "max_downstream": later[top] if top is not None else 0.0,
            "max_downstream_exec": top, "reach_5pct": sum(1 for r in later.values() if r > 0.05),
            "coda_max": max((rel[e] for e in rel if e >= 42), default=0.0)}


# ---------------------------------------------------------------- engine runs
def arm_name(heads: Sequence[tuple[int, int, int]]) -> str:
    return "+".join(f"L{l}P{p}H{h}" for l, p, h in heads)


def arm_cartridge(heads: Sequence[tuple[int, int, int]], path: Path, strength: float = H.SUPPRESS) -> Path:
    """One `ATTN_GATE_PRE` record per `(layer, pass, head)`, all switched off; no induction-head guard."""
    q = QualiaFile(biases=[H.head_gate_bias(exec_of(l, p), h, strength) for l, p, h in heads],
                   meta=json.dumps({"name": f"circuits-{arm_name(heads)}", "format": "QUALIA02"},
                                   separators=(",", ":")))
    q.validate(strict=True)
    q.save(path)
    return path


def probe_run(out_dir: Path, *, prompts: Path, spec: dict, qualia: Path | None = None, raw: bool = True,
              effort: str = "none", n: int = 1, container: str | None = None, bin_path: str | None = None,
              lock: str | None = None, model: str | None = None, vram_reserve: str | None = None,
              log: Path | None = None, flock: bool = True) -> dict:
    """One `inkling probe` load inside `ink`; returns the capture's meta.json.

    Takes the GPU lock itself unless `flock=False` (the caller holds it for a whole run).
    """
    env = os.environ
    container = container or env.get("MI_CONTAINER", "ink")
    bin_path = bin_path or paths.engine_binary()
    lock = lock or env.get("MI_LOCK", "/w/.inkling-gpu.lock")
    model = model or env.get("MI_MODEL", "/models/Inkling-2-Mini-AD-IQ4_XS.gguf")
    vram_reserve = vram_reserve or env.get("INK_VRAM_RESERVE", "536870912")
    out_dir.parent.mkdir(parents=True, exist_ok=True)   # ours; the capture dir itself is root's
    spec_path = out_dir.with_name(out_dir.name + ".spec.json")
    if (out_dir / "meta.json").exists():                 # a finished capture: a resumed run keeps it
        meta = json.loads((out_dir / "meta.json").read_text())
        return {"n_tokens": meta["n_tokens"], "samples": len(meta["samples"]), "qualia_fp": meta["qualia_fp"],
                "seconds": 0.0}
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists without meta.json (an interrupted capture); remove it")
    spec_path.write_text(json.dumps(spec) + "\n")
    # a wrapper that holds the lock for us (`tools.mi.gpuq run`) says so: do not wait on it
    if os.environ.get("MI_LOCK_HELD"):
        flock = False
    argv = ["docker", "exec", container] + (["flock", lock] if flock else []) + [
        "env", f"INK_VRAM_RESERVE={vram_reserve}", bin_path, "probe", "-m", model,
        "--probe-spec", paths.container_path(spec_path), "--prompts", paths.container_path(prompts),
        "--effort", effort, "-n", str(n), "--out", paths.container_path(out_dir)]
    if raw:
        argv.append("--raw")
    if qualia is not None:
        argv += ["--qualia", paths.container_path(qualia)]
    t0 = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True)
    if log is not None:
        log.write_text(" ".join(argv) + "\n\n" + proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed ({proc.returncode}) for {out_dir}:\n{proc.stderr.strip()[-2000:]}")
    meta = json.loads((out_dir / "meta.json").read_text())
    return {"n_tokens": meta["n_tokens"], "samples": len(meta["samples"]), "qualia_fp": meta["qualia_fp"],
            "seconds": round(time.time() - t0, 1)}


def parse_arms(values: Sequence[str]) -> list[list[tuple[int, int, int]]]:
    """Arms from `L:P:H` specs: `+` joins heads into one cartridge, `,` (or a repeat) separates arms."""
    arms = []
    for v in values:
        for item in v.split(","):
            specs = H._parse_head_specs(item.split("+"))
            if specs not in arms:
                arms.append(specs)
    return arms


class gpu_lock:
    """Hold `/w/.inkling-gpu.lock` for a whole run, from the host side of the bind mount.

    One hold per capture would be one `flock` race per capture: `flock` has no queued handoff, so a
    driver that re-requests at every release keeps jumping ahead of jobs that have waited longer.
    Like an eval battery, the run is one GPU job and holds the lock until it is done (a killed run
    releases it, and resumes).
    """

    def __init__(self, lock: str | Path | None = None):
        lock = lock or os.environ.get("MI_LOCK", paths.INK_MOUNT + "/.inkling-gpu.lock")
        if Path(lock).exists():                     # a host path (tests use a scratch file)
            self.path = Path(lock)
        else:                                       # a container path under the /w mount
            self.path = Path(paths.REPO.parent) / str(lock).removeprefix(paths.INK_MOUNT).lstrip("/")
        self._f = None

    def __enter__(self) -> "gpu_lock":
        if os.environ.get("MI_LOCK_HELD"):          # a wrapper (`tools.mi.gpuq run`) holds it for us
            return self
        self._f = open(self.path, "r")              # read-only is enough to flock; the file is root's
        fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc) -> None:
        if self._f is None:
            return
        fcntl.flock(self._f, fcntl.LOCK_UN)
        self._f.close()


def run(trials_path: Path, influence_prompts: Path, heads: Sequence[Sequence[tuple[int, int, int]]], out: Path,
        *, prompts: Path | None = None, **kw) -> dict:
    """Base + one arm per head set, induction capture then influence capture, in one GPU-lock hold."""
    out.mkdir(parents=True, exist_ok=True)
    prompts = prompts or trials_path.with_name(trials_path.name.replace("_trials", "_prompts")).with_suffix(".txt")
    if not prompts.exists():
        raise FileNotFoundError(f"{prompts} missing: `induction make` writes it next to the trials file")
    for d in ("q", "A", "B"):
        (out / d).mkdir(exist_ok=True)
    arms = [("base", None, None)] + [(arm_name(hs), hs, sorted({exec_of(l, p) for l, p, _ in hs}))
                                     for hs in heads]
    record = {"trials": str(trials_path), "prompts": str(prompts),
              "influence_prompts": str(influence_prompts), "arms": {}}
    with gpu_lock(kw.pop("lock", None)):
        for name, head, own in arms:
            qualia = None if head is None else arm_cartridge(head, out / "q" / f"{name}.q2")
            a = probe_run(out / "A" / name, prompts=prompts, spec=INDUCTION_TAP_SPEC, qualia=qualia, n=1,
                          raw=True, log=out / "A" / f"{name}.log", flock=False, **kw)
            b = probe_run(out / "B" / name, prompts=influence_prompts, spec=INFLUENCE_TAP_SPEC, qualia=qualia,
                          n=0, raw=False, log=out / "B" / f"{name}.log", flock=False, **kw)
            record["arms"][name] = {"heads": head, "own_execs": own, "induction": a, "influence": b}
            print(f"[circuits] {name}: induction {a['n_tokens']} rows in {a['seconds']}s, "
                  f"influence {b['n_tokens']} rows in {b['seconds']}s", file=sys.stderr)
            (out / "runs.json").write_text(json.dumps(record, indent=1) + "\n")   # after every arm: resumable
    return record


def score(out: Path, *, directions=None) -> dict:
    """Copy rates and influence profiles of every arm under `out`, against the base arm."""
    record = json.loads((out / "runs.json").read_text())
    trials_meta = json.loads(Path(record["trials"]).read_text())
    base_copy = score_copy(ProbeDump.load(out / "A" / "base", taps=[INDUCTION_TAP]), trials_meta["trials"])
    base_b = ProbeDump.load(out / "B" / "base", taps=[INFLUENCE_TAP])
    results = {"trials": {k: trials_meta[k] for k in ("gguf", "n_seq", "length", "seed")},
               "influence_prompts": record["influence_prompts"],
               "base": {"copy": base_copy}, "heads": {}}
    for name, arm in record["arms"].items():
        if name == "base":
            continue
        copy = score_copy(ProbeDump.load(out / "A" / name, taps=[INDUCTION_TAP]), trials_meta["trials"])
        prof = influence(base_b, ProbeDump.load(out / "B" / name, taps=[INFLUENCE_TAP]), directions)
        results["heads"][name] = {"heads": arm["heads"], "own_execs": arm["own_execs"], "copy": copy,
                                  "induction_loss": base_copy["second"] - copy["second"],
                                  "influence": prof,
                                  "influence_summary": influence_summary(prof, arm["own_execs"])}
    return results


def _fmt_results(results: dict) -> str:
    bc = results["base"]["copy"]
    lines = [f"base: second-copy {bc['second']:.3f}, first-copy control {bc['first']:.3f} (n={bc['n']})",
             "arm                  own execs   copy2   loss  | influence: own   max_down@exec  reach>5%  coda_max"]
    for name, r in sorted(results["heads"].items(), key=lambda kv: -kv[1]["induction_loss"]):
        s = r["influence_summary"]
        own = ",".join(f"e{e}" for e in r["own_execs"])
        lines.append(f"{name:20s} {own:>10s} {r['copy']['second']:7.3f} {r['induction_loss']:+7.3f} |"
                     f"          {s['own_max']:6.3f}  {s['max_downstream']:6.3f}@e{s['max_downstream_exec']}"
                     f"      {s['reach_5pct']:2d}     {s['coda_max']:6.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.mi.circuits", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("induction", help="induction stimuli and scoring")
    msub = m.add_subparsers(dest="what", required=True)
    mk = msub.add_parser("make", help="write <out-prefix>_prompts.txt and <out-prefix>_trials.json")
    mk.add_argument("--gguf", required=True, help="checkpoint GGUF (tokenizer source)")
    mk.add_argument("--out-prefix", required=True)
    mk.add_argument("--n-seq", type=int, default=8)
    mk.add_argument("--length", type=int, default=24)
    mk.add_argument("--seed", type=int, default=0)
    sc = msub.add_parser("score", help="copy rates of capture dir(s) against a trials file")
    sc.add_argument("trials")
    sc.add_argument("dirs", nargs="+")

    r = sub.add_parser("run", help="base + one arm per head (GPU, sequential under the lock)")
    r.add_argument("--trials", required=True, type=Path)
    r.add_argument("--prompts", type=Path, help="default: <trials>_prompts.txt next to the trials file")
    r.add_argument("--influence-prompts", required=True, type=Path)
    r.add_argument("--heads", action="append", required=True,
                   help="arms of L:P:H specs: `+` joins heads into one cartridge, `,` separates arms")
    r.add_argument("--out", required=True, type=Path)

    s = sub.add_parser("score", help="induction loss + influence profile per head")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--dirs", type=Path, help="optional [48, E] direction bank (.npy) for alignment")
    s.add_argument("--out", type=Path, help="write the results JSON here")

    a = ap.parse_args(argv)
    if a.cmd == "induction":
        if a.what == "make":
            from tools.mi import vocab as V
            tok = V.Vocab.load(a.gguf)
            lines, trials = induction_trials(tok, n_seq=a.n_seq, length=a.length, seed=a.seed)
            prefix = Path(a.out_prefix)
            prefix.parent.mkdir(parents=True, exist_ok=True)
            Path(str(prefix) + "_prompts.txt").write_text("\n".join(lines) + "\n")
            Path(str(prefix) + "_trials.json").write_text(json.dumps({
                "gguf": os.path.basename(a.gguf), "n_seq": a.n_seq, "length": a.length, "seed": a.seed,
                "trials": trials}, separators=(",", ":")) + "\n")
            print(f"wrote {len(lines)} lines to {prefix}_prompts.txt and {prefix}_trials.json")
            return 0
        trials = json.loads(Path(a.trials).read_text())["trials"]
        for d in a.dirs:
            res = score_copy(ProbeDump.load(d, taps=[INDUCTION_TAP]), trials)
            print(f"{d}: second-copy {res['second']:.3f}  first-copy {res['first']:.3f}  (n={res['n']})")
        return 0
    if a.cmd == "run":
        record = run(a.trials, a.influence_prompts, parse_arms(a.heads), a.out, prompts=a.prompts)
        print(f"wrote {a.out / 'runs.json'}: {len(record['arms'])} arms")
        return 0
    if a.cmd == "score":
        directions = _np().load(a.dirs) if a.dirs is not None else None
        results = score(a.run_dir, directions=directions)
        print(_fmt_results(results))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(results, indent=1) + "\n")
            print(f"wrote {a.out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(_cli())
