"""Experiment 4: Held-out validation on 16 unseen math/NT/combinatorics/logic/code problems + 4 controls
at FIXED reasoning_effort = 0.7.

Compares unablated baseline (effort=0.7) vs winning directional ablation / negative steering /
static parameter-level weight ablation / MoE router-bias & neuron deletion configs.

Saves full metrics + side-by-side before/after <|content_thinking|> transcripts to
/content/exp4_heldout_results.json.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import HELDOUT_BENCH, CONTROLS
from mech_harness import run_benchmark_batched
from trace_metrics import summarize_traces


def eval_config_heldout(model, processor, name, ctx_builder=None, max_new_tokens=576, batch_size=8):
    print(f"\n================ HELDOUT [{name}] (fixed effort=0.7) ================", flush=True)
    if ctx_builder is not None:
        with ctx_builder():
            s_ho, r_ho = run_benchmark_batched(
                model, processor, HELDOUT_BENCH, effort=0.7,
                max_new_tokens=max_new_tokens, batch_size=batch_size, verbose=True
            )
            s_ct, r_ct = run_benchmark_batched(
                model, processor, CONTROLS, effort=0.7,
                max_new_tokens=256, batch_size=4, verbose=True
            )
    else:
        s_ho, r_ho = run_benchmark_batched(
            model, processor, HELDOUT_BENCH, effort=0.7,
            max_new_tokens=max_new_tokens, batch_size=batch_size, verbose=True
        )
        s_ct, r_ct = run_benchmark_batched(
            model, processor, CONTROLS, effort=0.7,
            max_new_tokens=256, batch_size=4, verbose=True
        )
    tm = summarize_traces(r_ho)
    by_dom = {}
    for dom in sorted({r["domain"] for r in r_ho}):
        sub = [r for r in r_ho if r["domain"] == dom]
        by_dom[dom] = {
            "n": len(sub),
            "n_correct": sum(x["correct"] for x in sub),
            "mean_think": round(float(np.mean([x["n_think_tokens"] for x in sub])), 1),
            "total_think": int(sum(x["n_think_tokens"] for x in sub)),
        }
    return {
        "name": name,
        "heldout_summary": s_ho,
        "heldout_by_domain": by_dom,
        "heldout_trace_metrics": tm,
        "controls_summary": s_ct,
        "heldout_rows": r_ho,
        "control_rows": r_ct,
    }


def print_comparison_table(results: list[dict]):
    base = results[0]
    bt = base["heldout_summary"]["total_think_tokens"]
    ba = base["heldout_summary"]["accuracy"]
    print("\n================ HELDOUT COMPARISON (N=16, fixed effort=0.7) ================", flush=True)
    for r in results:
        s = r["heldout_summary"]
        tm = r["heldout_trace_metrics"]
        cs = r["controls_summary"]
        red = 100.0 * (1.0 - s["total_think_tokens"] / max(bt, 1))
        dacc = (s["accuracy"] - ba) * 100.0
        print(
            f"  {r['name']:30s} | acc={s['n_correct']:2d}/{s['n']} ({dacc:+5.1f}pp) | "
            f"think={s['total_think_tokens']:5d} ({red:+5.1f}%) | "
            f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.2f} | "
            f"ctrl={cs['n_correct']}/{cs['n']}"
        )
