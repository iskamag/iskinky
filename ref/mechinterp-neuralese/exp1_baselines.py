"""Experiment 1: Native reasoning-effort Pareto frontier on DISCOVERY_BENCH (effort 0.9, 0.7, 0.2, 0.0).

Uses the already-loaded `model` and `processor` in the persistent Colab kernel (or loads them if missing).
Saves JSON results to /content/exp1_baselines.json.
"""
import json
import sys
sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH, CONTROLS
from mech_harness import run_benchmark_batched

def run_exp1(model, processor):
    out = {"efforts": {}, "controls_09": None}
    for eff in [0.9, 0.7, 0.2, 0.0]:
        print(f"\n================ EFFORT {eff} ================", flush=True)
        summary, rows = run_benchmark_batched(model, processor, DISCOVERY_BENCH, effort=eff, max_new_tokens=1024, batch_size=10, verbose=True)
        out["efforts"][str(eff)] = {"summary": summary, "rows": rows}

    print("\n================ CONTROLS (effort=0.9) ================", flush=True)
    csum, crows = run_benchmark_batched(model, processor, CONTROLS, effort=0.9, max_new_tokens=384, batch_size=4, verbose=True)
    out["controls_09"] = {"summary": csum, "rows": crows}

    # Print comparison table
    base_toks = out["efforts"]["0.9"]["summary"]["total_think_tokens"]
    print("\n=== NATIVE EFFORT PARETO FRONTIER (DISCOVERY_BENCH, N=10) ===", flush=True)
    for eff_s, d in out["efforts"].items():
        s = d["summary"]
        red = 100.0 * (1.0 - s["total_think_tokens"] / max(base_toks, 1))
        print(
            f"  effort={eff_s:>4s} | acc={s['n_correct']:2d}/{s['n']} ({100*s['accuracy']:5.1f}%) | "
            f"mean_think={s['mean_think_tokens']:6.1f} | total_think={s['total_think_tokens']:5d} ({red:+5.1f}%)"
        )

    # Print sample thinking snippets from effort=0.9 vs 0.2 on problem 0
    print("\n=== SAMPLE THINKING TRACE (disc_math_1, effort=0.9) ===")
    print(out["efforts"]["0.9"]["rows"][0]["think_text"][:900])
    print("\n=== SAMPLE THINKING TRACE (disc_math_1, effort=0.2) ===")
    print(out["efforts"]["0.2"]["rows"][0]["think_text"][:900])

    with open("/content/exp1_baselines.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved /content/exp1_baselines.json", flush=True)
    return out

if __name__ == "__main__":
    run_exp1(model, processor)
