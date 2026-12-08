#!/usr/bin/env python3
"""Standardized, fixed-prompt, fixed-config benchmark suite for erisinky (ROCm).

Eliminates TPS drift across runs by pinning:
- Model: Inkling-2-Mini-AD-IQ4_XS.gguf (+ dspark-Inkling-2-Mini-Q8_0.gguf)
- Production flags: --kivi72 --loop-cd 0.35 --effort none -c 4096 -n 96
- Optional --qualia (defaults to ref/mechinterp-weightspace/inkling-full-sauce.qualia if present)
- 5 canonical operating points:
  1. b1_plain_greedy    : B=1 plain decode (--greedy)
  2. b1_dspark_greedy   : B=1 DSpark K=5 adaptive (--greedy)
  3. b1_echo_sam_t07    : B=1 DSpark + DualSAM echo edit (--temp 0.7)
  4. b4_batch_greedy    : B=4 diverse prompts batched decode (--greedy, no DSpark)
  5. b4_swarm_dspark_t07: B=4 diverse prompts swarm (--dspark-n 5 --temp 0.7)

Run via: tools/inkdev.sh bench-std [--runs N] [--json PATH] [--no-qualia]
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

PROMPTS_4 = [
    "Write a concise Rust implementation of a lock-free ring buffer with atomic head and tail indices.",
    "Explain why speculative decoding preserves the exact target distribution even at positive temperature.",
    "Describe the architecture of a volcanic island ecosystem after fifty years of primary succession.",
    "Derive the closed-form solution for a damped harmonic oscillator in the underdamped regime.",
]

PROMPTS_8 = PROMPTS_4 + [
    "Summarize the differences between B-trees and LSM-trees for write-heavy storage engines.",
    "Write a Python function that computes the longest increasing subsequence in O(n log n) time.",
    "Explain how braided river channels form and migrate across alluvial plains.",
    "Compare TCP Cubic and BBR congestion control under high bandwidth-delay product links.",
]

ECHO_PROMPT = (
    "Refactor this Rust struct by renaming `RingBuffer` to `LockFreeRing` while keeping every method body identical:\n"
    "pub struct RingBuffer<T> { buf: Vec<T>, head: usize, tail: usize, mask: usize }\n"
    "impl<T: Default + Copy> RingBuffer<T> {\n"
    "    pub fn new(cap: usize) -> Self {\n"
    "        assert!(cap.is_power_of_two());\n"
    "        Self { buf: vec![T::default(); cap], head: 0, tail: 0, mask: cap - 1 }\n"
    "    }\n"
    "    pub fn len(&self) -> usize { self.tail.wrapping_sub(self.head) }\n"
    "    pub fn is_empty(&self) -> bool { self.head == self.tail }\n"
    "    pub fn push(&mut self, v: T) -> bool {\n"
    "        if self.len() > self.mask { return false; }\n"
    "        let idx = self.tail & self.mask;\n"
    "        self.buf[idx] = v;\n"
    "        self.tail = self.tail.wrapping_add(1);\n"
    "        true\n"
    "    }\n"
    "}\n"
)

RE_DECODE = re.compile(r"decode\s+(\d+)\s+tok\s+in\s+(\d+)\s+steps\s+@\s+([\d.]+)\s+tok/s\s+\(([\d.]+)\s+ms/step\)")
RE_PREFILL = re.compile(r"prefill\s+(\d+)\s+tok.*?@\s+([\d.]+)\s+tok/s")


def run_case(bin_path, model, dspark, qualia, args_extra, prompts, n_tok, ctx):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for p in prompts:
            tf.write(p.replace("\n", " ") + "\n")
        pfile = tf.name
    try:
        cmd = [
            bin_path, "batch-paged",
            "-m", model,
            "--kivi72",
            "--loop-cd", "0.35",
            "--effort", "none",
            "-c", str(ctx),
            "-n", str(n_tok),
            "--independent",
            "--prompts", pfile,
        ]
        if qualia:
            cmd += ["--qualia", qualia]
        if dspark:
            cmd += ["--dspark", dspark]
        cmd += args_extra
        env = os.environ.copy()
        env.setdefault("INK_VRAM_RESERVE", "536870912")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, check=True)
        out = proc.stdout
        md = RE_DECODE.search(out)
        mp = RE_PREFILL.search(out)
        if not md:
            raise RuntimeError(f"failed to parse decode stats from:\n{out[-800:]}")
        return {
            "tok": int(md.group(1)),
            "steps": int(md.group(2)),
            "tok_s": float(md.group(3)),
            "ms_step": float(md.group(4)),
            "prefill_tok_s": float(mp.group(2)) if mp else 0.0,
        }
    finally:
        os.unlink(pfile)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/w/erisinky/target/release/inkling")
    ap.add_argument("--model", default="/models/Inkling-2-Mini-AD-IQ4_XS.gguf")
    ap.add_argument("--dspark", default="/models/dspark-Inkling-2-Mini-Q8_0.gguf")
    ap.add_argument("--qualia", default="/w/erisinky/ref/mechinterp-weightspace/inkling-full-sauce.qualia")
    ap.add_argument("--no-qualia", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    qualia = "" if args.no_qualia or not os.path.exists(args.qualia) else args.qualia
    cases = [
        ("b1_plain_greedy",     None,        ["-b", "1", "--greedy"],                          [PROMPTS_4[0]]),
        ("b1_dspark_greedy",    args.dspark, ["-b", "1", "--greedy", "--dspark-n", "5"],       [PROMPTS_4[0]]),
        ("b1_echo_sam_t07",     args.dspark, ["-b", "1", "--temp", "0.7", "--seed", "42", "--dspark-n", "5"], [ECHO_PROMPT]),
        ("b4_batch_greedy",     None,        ["-b", "4", "--greedy"],                          PROMPTS_4),
        ("b4_swarm_dspark_t07", args.dspark, ["-b", "4", "--temp", "0.7", "--seed", "42", "--dspark-n", "5"], PROMPTS_4),
        ("b8_batch_greedy",     None,        ["-b", "8", "--greedy"],                          PROMPTS_8),
    ]

    print(f"[bench-std] bin={args.bin} model={os.path.basename(args.model)} qualia={os.path.basename(qualia) if qualia else 'none'} ctx={args.ctx} n={args.n} runs={args.runs}")
    print(f"{'case':<22} {'tok/s':>9} {'ms/step':>9} {'tok/step':>9} {'pf tok/s':>10}")
    print("-" * 64)
    summary = {}
    for name, ds, extra, prompts in cases:
        recs = [run_case(args.bin, args.model, ds, qualia, extra, prompts, args.n, args.ctx) for _ in range(args.runs)]
        med_tps = statistics.median(r["tok_s"] for r in recs)
        med_ms = statistics.median(r["ms_step"] for r in recs)
        med_pf = statistics.median(r["prefill_tok_s"] for r in recs)
        med_tok_step = statistics.median(r["tok"] / max(r["steps"], 1) for r in recs)
        summary[name] = {
            "tok_s": med_tps,
            "ms_step": med_ms,
            "tok_per_step": med_tok_step,
            "prefill_tok_s": med_pf,
            "runs": recs,
        }
        print(f"{name:<22} {med_tps:9.2f} {med_ms:9.2f} {med_tok_step:9.2f} {med_pf:10.1f}")
        sys.stdout.flush()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
