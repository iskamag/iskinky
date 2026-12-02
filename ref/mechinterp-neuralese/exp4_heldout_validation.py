"""Experiment 4: Held-out validation on HELDOUT_BENCH (16 unseen hard reasoning problems) + 4 CONTROLS.

Runs baseline effort=0.9, effort=0.7, effort=0.2 alongside the top winning mechanistic
interventions discovered in Exp 3 (and fine-tuned sweet-spot alphas / hybrid combos) to verify:
  1. True out-of-sample ~33% (or better) reasoning token reduction
  2. Preserved or improved answer accuracy across math, number theory, combinatorics, logic, code
  3. Zero degradation on factual / coherence controls
  4. Quantitative trace style shift (symbol density, filler word drop, hedge drop)

Saves /content/exp4_heldout_results.json.
"""
import json
import sys
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import HELDOUT_BENCH, CONTROLS
from mech_harness import EXEC_MAP, InterventionContext, run_benchmark_batched
from trace_metrics import summarize_traces


def eval_heldout(model, processor, name, ctx_builder=None, effort=0.9, max_new_tokens=1024, batch_size=8):
    print(f"\n================ HELDOUT: {name} (effort={effort}) ================", flush=True)
    if ctx_builder is not None:
        with ctx_builder():
            s_ho, r_ho = run_benchmark_batched(
                model, processor, HELDOUT_BENCH, effort=effort,
                max_new_tokens=max_new_tokens, batch_size=batch_size, verbose=True
            )
            s_ct, r_ct = run_benchmark_batched(
                model, processor, CONTROLS, effort=effort,
                max_new_tokens=256, batch_size=4, verbose=True
            )
    else:
        s_ho, r_ho = run_benchmark_batched(
            model, processor, HELDOUT_BENCH, effort=effort,
            max_new_tokens=max_new_tokens, batch_size=batch_size, verbose=True
        )
        s_ct, r_ct = run_benchmark_batched(
            model, processor, CONTROLS, effort=effort,
            max_new_tokens=256, batch_size=4, verbose=True
        )
    tm = summarize_traces(r_ho)
    by_domain = {}
    for dom in sorted({r["domain"] for r in r_ho}):
        sub = [r for r in r_ho if r["domain"] == dom]
        by_domain[dom] = {
            "n": len(sub),
            "n_correct": sum(x["correct"] for x in sub),
            "mean_think": round(float(np.mean([x["n_think_tokens"] for x in sub])), 1),
        }
    return {
        "name": name,
        "effort": effort,
        "heldout_summary": s_ho,
        "heldout_by_domain": by_domain,
        "heldout_trace_metrics": tm,
        "controls_summary": s_ct,
        "heldout_rows": r_ho,
        "control_rows": r_ct,
    }
