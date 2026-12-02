"""Experiment 4 (Final Batched Held-Out Validation, B=12 simultaneously, fixed effort=0.7).

Evaluates 12 unseen held-out problems (3 math, 3 number theory, 3 combinatorics, 2 logic, 1 code)
in a SINGLE B=12 GPU batch (~90-120s per condition!) across the 7 decisive mechanisms:
  0) BASE_07:                  Unablated baseline at fixed effort=0.7
  1) S2_neg_pair_p1p2_a035:    Negative prose steering (-0.35 * d_prose_pair, Loop Pass 1+2)
  2) S2_neg_pair_p1p2_a055:    Stronger negative prose steering (-0.55 * d_prose_pair, Loop Pass 1+2)
  3) W1_stat_ortho_pair_14_23: Static weight orthogonalization (o_proj + MoE down_proj, layers 14..23)
  4) R2_static_ebias_12_23:    Static router bias shift (e_score_correction_bias, layers 12..23, a=0.08)
  5) E1_stat_del_verb_exp30:   Static deletion of top-30 verbose-prose MoE experts (zero runtime hooks!)
  6) N1_stat_del_neurons_40:   Static deletion of top-40 verbose/hedge SwiGLU neurons (zero runtime hooks!)

Also runs CONTROLS (4 non-reasoning coherence/factual prompts) on the top winner!
Saves /content/exp4_final_results.json after every condition and exports standalone
direction vectors (/content/neuralese_prose_directions.pt & .npy).
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import HELDOUT_BENCH, CONTROLS
from mech_harness import EXEC_MAP, InterventionContext, run_benchmark_batched
from param_ablate import StaticParamEditContext
from trace_metrics import summarize_traces


# 12 diverse unseen held-out problems across all 5 reasoning categories
FINAL_IDS = {
    "ho_math_1", "ho_math_2", "ho_math_3",
    "ho_nt_1", "ho_nt_2", "ho_nt_4",
    "ho_comb_1", "ho_comb_2", "ho_comb_3",
    "ho_logic_1", "ho_logic_2",
    "ho_code_1",
}
FINAL_BENCH = [b for b in HELDOUT_BENCH if b[0] in FINAL_IDS]


def run_final_batched(model, processor):
    with open("/content/exp2_prose_map.json") as f:
        exp2 = json.load(f)
    dirs = np.load("/content/exp2c_prose_subspaces.npz")

    d_pair = dirs["d_prose_pair"]            # [48, 2304] (VERBOSE - NEURALESE)
    u_pair = dirs["u_prose_pair"]
    u_phys = dirs["u_prose_phys"]            # [24, 2304]
    u_nat_phys = dirs["u_prose_nat_phys"]
    drlog_prose = dirs["drlog_prose_disc"]   # [48, 128] (+ = VERBOSE, - = NEURALESE)

    verb_experts = exp2["top_experts_verbose_prose"]
    verb_neurons = exp2["top_neurons_verbose_prose"]
    hedge_w_neurons = exp2["weight_scan"]["top_neurons_pos"]["hedge_vs_sym"]

    # Export clean standalone .pt / .npy direction bundles for downstream tuning
    torch.save({
        "d_prose_pair": torch.from_numpy(d_pair),
        "u_prose_pair": torch.from_numpy(u_pair),
        "u_prose_nat": torch.from_numpy(dirs["u_prose_nat"]),
        "u_prose_comb_ortho": torch.from_numpy(dirs["u_prose_comb_ortho"]),
        "u_prose_phys": torch.from_numpy(u_phys),
        "u_prose_nat_phys": torch.from_numpy(u_nat_phys),
        "drlog_prose_disc": torch.from_numpy(drlog_prose),
        "dh64_prose_disc": torch.from_numpy(dirs["dh64_prose_disc"]),
    }, "/content/neuralese_prose_directions.pt")
    np.save("/content/d_prose_pair.npy", d_pair)
    np.save("/content/u_prose_phys.npy", u_phys)

    def noop_ctx():
        return StaticParamEditContext(model)

    def neg_steer(d_arr, ex_rng, alpha):
        def _b():
            c = InterventionContext(model)
            for ex in ex_rng:
                c.add_residual_steer(ex, -d_arr[ex], alpha=alpha, mode="add")
            return c
        return _b

    def static_ortho(phys_u, layers, alpha=1.0):
        def _b():
            c = StaticParamEditContext(model)
            c.orthogonalize_writers(layers, {li: phys_u[li] for li in layers}, alpha=alpha, edit_attn=True, edit_moe=True)
            return c
        return _b

    def static_router_edit(layers, alpha):
        def _b():
            c = StaticParamEditContext(model)
            for li in layers:
                if li < 6:
                    b = -drlog_prose[li]
                elif li < 18:
                    exs = [6 + p * 12 + (li - 6) for p in range(3)]
                    b = -drlog_prose[exs].mean(axis=0)
                else:
                    b = -drlog_prose[42 + (li - 18)]
                b = b / max(float(np.std(b)), 1e-4)
                c.edit_router_bias(li, alpha * b)
            return c
        return _b

    def static_del_verb_exp(k):
        def _b():
            c = StaticParamEditContext(model)
            seen = set()
            for r in verb_experts:
                key = (r["layer"], r["expert"])
                if key not in seen:
                    seen.add(key)
                    c.scale_expert_weights(r["layer"], r["expert"], 0.0)
                    if len(seen) >= k:
                        break
            return c
        return _b

    def static_del_neurons(k_act=25, k_w=15):
        def _b():
            c = StaticParamEditContext(model)
            seen = set()
            for r in verb_neurons[:k_act]:
                k = (r["layer"], r["expert"], r["neuron"])
                if k not in seen:
                    seen.add(k)
                    c.scale_neuron_weights(*k, 0.0)
            for r in hedge_w_neurons[:k_w]:
                k = (r["layer"], r["expert"], r["neuron"])
                if k not in seen:
                    seen.add(k)
                    c.scale_neuron_weights(*k, 0.0)
            return c
        return _b

    conditions = [
        ("BASE_07",                   noop_ctx),
        ("S2_neg_pair_p1p2_a035",     neg_steer(d_pair, range(18, 42), 0.35)),
        ("S2_neg_pair_p1p2_a055",     neg_steer(d_pair, range(18, 42), 0.55)),
        ("W1_stat_ortho_pair_14_23",  static_ortho(u_phys, range(14, 24), alpha=1.0)),
        ("R2_static_ebias_12_23_a08", static_router_edit(range(12, 24), 0.08)),
        ("E1_stat_del_verb_exp20",    static_del_verb_exp(20)),
        ("N1_stat_del_neurons_40",    static_del_neurons(25, 15)),
    ]

    results = []
    base_think = None
    base_acc = None

    for name, builder in conditions:
        print(f"\n================ [{name}] (B=12 held-out, fixed effort=0.7) ================", flush=True)
        with builder():
            summary, rows = run_benchmark_batched(
                model, processor, FINAL_BENCH, effort=0.7,
                max_new_tokens=384, batch_size=12, verbose=True
            )
        tm = summarize_traces(rows)
        if base_think is None:
            base_think = summary["total_think_tokens"]
            base_acc = summary["accuracy"]
        red = 100.0 * (1.0 - summary["total_think_tokens"] / max(base_think, 1))
        dacc = (summary["accuracy"] - base_acc) * 100.0
        rec = {
            "name": name,
            "summary": summary,
            "trace_metrics": tm,
            "think_reduction_pct": round(red, 2),
            "delta_acc_pp": round(dacc, 2),
            "rows": rows,
        }
        results.append(rec)
        print(
            f"  >>> {name:26s}: acc={summary['n_correct']:2d}/{summary['n']} ({dacc:+5.1f}pp) | "
            f"think={summary['total_think_tokens']:4d} ({red:+6.1f}%) | "
            f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.2f}",
            flush=True,
        )
        # Print 2 real transcripts to directly inspect prose drop!
        for r in [rows[0], rows[4]]:
            print(f"  [TRACE {r['id']} ({r['n_think_tokens']}t, pred={r['pred']}, gold={r['gold']})]:", flush=True)
            print("   ", r["think_text"][:360].replace("\n", " // "), flush=True)

        with open("/content/exp4_final_results.json", "w") as f:
            json.dump({"runs": results}, f, indent=2)

    # Run CONTROLS on the best accuracy-preserving prose-reducing winner!
    best = max(
        results[1:],
        key=lambda r: (r["summary"]["accuracy"] >= base_acc - 0.09, r["think_reduction_pct"]),
    )
    print(f"\n================ CONTROLS ON TOP WINNER: {best['name']} ================", flush=True)
    bmap = dict(conditions)
    with bmap[best["name"]]():
        csum, crows = run_benchmark_batched(model, processor, CONTROLS, effort=0.7, max_new_tokens=200, batch_size=4, verbose=True)
    with open("/content/exp4_final_results.json", "w") as f:
        json.dump({"runs": results, "winner_controls": {"winner": best["name"], "summary": csum, "rows": crows}}, f, indent=2)

    print("\n================ FINAL HELDOUT LEADERBOARD (N=12, fixed effort=0.7) ================", flush=True)
    for r in results:
        s = r["summary"]
        tm = r["trace_metrics"]
        print(
            f"  {r['name']:26s} | acc={s['n_correct']:2d}/{s['n']} ({r['delta_acc_pp']:+5.1f}pp) | "
            f"think={s['total_think_tokens']:4d} ({r['think_reduction_pct']:+6.1f}%) | "
            f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.2f}"
        )
    return results

if __name__ == "__main__":
    run_final_batched(model, processor)
