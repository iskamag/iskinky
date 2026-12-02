"""Experiment 3: Systematic causal intervention sweep on DISCOVERY_BENCH (N=10).

Tests 5 mechanistic intervention families at default effort=0.9 (comparing against
Exp 1's native effort Pareto frontier 0.9 / 0.7 / 0.2 / 0.0):
  A) Residual steering (v_neur, v_neur_ortho, v_pre_neur) across layer bands
  B) Effort-axis steering (v_eff02, v_eff07)
  C) Loop MessageGate modulation (msg_scale, forget_scale, h64 neuralese channels, v_loop_20)
  D) Zero-backprop MoE expert deletion (verbose experts) & router-bias steering
  E) Individual SwiGLU FFN neuron cluster deletion & boosting

Saves incremental results to /content/exp3_sweep_results.json after EVERY run so nothing is lost.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH
from mech_harness import EXEC_MAP, InterventionContext, run_benchmark_batched
from trace_metrics import summarize_traces


FAST_IDS = {"disc_math_1", "disc_nt_2", "disc_comb_1", "disc_logic_1", "disc_code_1", "disc_code_2"}
FAST_BENCH = [b for b in DISCOVERY_BENCH if b[0] in FAST_IDS]


def eval_condition(model, processor, name, ctx_builder, base_think_total, base_acc, max_new_tokens=640):
    print(f"\n--- [{name}] ---", flush=True)
    ctx = ctx_builder()
    with ctx:
        summary, rows = run_benchmark_batched(
            model, processor, FAST_BENCH, effort=0.9,
            max_new_tokens=max_new_tokens, batch_size=len(FAST_BENCH), verbose=True
        )
    tm = summarize_traces(rows)
    red_pct = 100.0 * (1.0 - summary["total_think_tokens"] / max(base_think_total, 1))
    d_acc = summary["accuracy"] - base_acc
    print(
        f"  >>> {name}: acc={summary['n_correct']}/{summary['n']} ({d_acc*100:+.1f} pp) | "
        f"think={summary['total_think_tokens']} ({red_pct:+.1f}% vs 0.9) | "
        f"sym={tm['mean_symbol_ratio']:.3f} filler={tm['mean_filler_ratio']:.3f} hedges={tm['mean_hedge_count']:.1f}",
        flush=True,
    )
    return {
        "name": name,
        "summary": summary,
        "trace_metrics": tm,
        "think_reduction_pct": round(red_pct, 2),
        "delta_acc": round(d_acc, 4),
        "rows": rows,
    }


def run_exp3(model, processor):
    with open("/content/exp1_baselines.json") as f:
        exp1 = json.load(f)
    with open("/content/exp2_probe_results.json") as f:
        exp2 = json.load(f)
    dirs = np.load("/content/exp2_directions.npz")

    from mech_harness import normalize_answer
    base_rows = [r for r in exp1["efforts"]["0.9"]["rows"] if r["id"] in FAST_IDS]
    for r in base_rows:
        r["correct"] = normalize_answer(r["pred"]) == normalize_answer(r["gold"])
    base_think = int(sum(r["n_think_tokens"] for r in base_rows))
    base_acc = sum(r["correct"] for r in base_rows) / len(base_rows)
    base_s = {"n": len(base_rows), "n_correct": sum(r["correct"] for r in base_rows), "accuracy": base_acc, "total_think_tokens": base_think}
    base_tm = summarize_traces(base_rows)
    print(
        f"[exp3] Baseline effort=0.9: acc={base_s['n_correct']}/{base_s['n']} ({100*base_acc:.1f}%) "
        f"total_think={base_think} sym={base_tm['mean_symbol_ratio']:.3f} "
        f"filler={base_tm['mean_filler_ratio']:.3f} hedges={base_tm['mean_hedge_count']:.1f}",
        flush=True,
    )

    v_neur = dirs["v_neur"]            # [48, 2304]
    v_neur_ortho = dirs["v_neur_ortho"]
    v_pre_neur = dirs["v_pre_neur"]
    v_eff02 = dirs["v_eff02"]
    v_eff07 = dirs["v_eff07"]
    v_loop_20 = dirs["v_loop_20"]      # [12, 2304]
    dh64_neur = dirs["dh64_neur_mean"] # [2, 12, 4, 64]
    drlog_neur = dirs["drlog_neur_disc"] # [48, 128]

    # Protect top hard-reasoning experts from accidental deletion
    hard_protected = {(r["layer"], r["pass"], r["expert"]) for r in exp2["top_experts_hard_reasoning"][:20]}
    verb_experts = [r for r in exp2["top_experts_verbose_delete"] if (r["layer"], r["pass"], r["expert"]) not in hard_protected]
    neur_experts = exp2["top_experts_neuralese_boost"]
    verb_neurons = exp2["top_neurons_verbose_push"]
    neur_neurons = exp2["top_neurons_neuralese_push"]

    experiments = []

    # ---- Family A: Residual steering (v_neur & v_neur_ortho across stages) ----
    # Note: v_neur is raw mean-diff; alpha in [0.15, 0.30, 0.50] per layer across bands
    def make_res_ctx(vec_48, exec_range, alpha, mode="add", decode_only=False):
        def _b():
            c = InterventionContext(model).set_decode_only(decode_only)
            for ex in exec_range:
                c.add_residual_steer(ex, vec_48[ex], alpha, mode=mode)
            return c
        return _b

    experiments += [
        ("A1_vneur_loop_p1p2_a015", make_res_ctx(v_neur, range(18, 42), 0.15)),
        ("A2_vneur_ortho_p1p2_a015", make_res_ctx(v_neur_ortho, range(18, 42), 0.15)),
        ("A3_vneur_ortho_p1p2_a030", make_res_ctx(v_neur_ortho, range(18, 42), 0.30)),
        ("A4_vneur_ortho_coda_a035", make_res_ctx(v_neur_ortho, range(42, 48), 0.35)),
        ("A5_vpre_neur_p1p2_a020", make_res_ctx(v_pre_neur, range(18, 42), 0.20)),
    ]

    # ---- Family B: Effort-axis steering ----
    experiments += [
        ("B1_veff02_p1p2_a015", make_res_ctx(v_eff02, range(18, 42), 0.15)),
        ("B2_veff02_p1p2_a030", make_res_ctx(v_eff02, range(18, 42), 0.30)),
    ]

    # ---- Family C: Loop MessageGate modulation & loop-delta steering ----
    def make_mg_scale(f_s, m_s, passes=(1, 2)):
        def _b():
            c = InterventionContext(model)
            for li in range(6, 18):
                for p in passes:
                    c.add_loop_gate_mod(li, pass_idx=p, gate_idx=None, forget_scale=f_s, msg_scale=m_s)
            return c
        return _b

    def make_mg_h64_steer(alpha):
        def _b():
            c = InterventionContext(model)
            for p_idx in range(2):
                for l_off in range(12):
                    for g_idx in range(4):
                        c.add_loop_gate_mod(6 + l_off, pass_idx=p_idx + 1, gate_idx=g_idx, h64_add=alpha * dh64_neur[p_idx, l_off, g_idx])
            return c
        return _b

    def make_loop_delta_ctx(alpha):
        def _b():
            c = InterventionContext(model)
            for l_off in range(12):
                # Add Pass2 - Pass0 refinement direction at end of Pass 2 (exec 30..41)
                c.add_residual_steer(30 + l_off, v_loop_20[l_off], alpha)
            return c
        return _b

    experiments += [
        ("C1_msg_gain_125", make_mg_scale(1.0, 1.25)),
        ("C2_msg_h64_neur_a060", make_mg_h64_steer(0.60)),
        ("C3_loop_delta20_a008", make_loop_delta_ctx(0.08)),
    ]

    # ---- Family D: Zero-backprop MoE Expert Deletion & Router Biasing ----
    def make_exp_del(k_del):
        def _b():
            c = InterventionContext(model)
            for r in verb_experts[:k_del]:
                c.add_expert_scale(r["layer"], r["expert"], 0.0, pass_idx=r["pass"])
            return c
        return _b

    def make_router_steer(alpha, exec_range=range(6, 48)):
        def _b():
            c = InterventionContext(model)
            for ex in exec_range:
                pl, p, _ = EXEC_MAP[ex]
                # Normalized router-logit shift per logical layer
                b = drlog_neur[ex]
                b = b / max(float(np.std(b)), 1e-4)
                c.add_router_bias(pl, alpha * b, pass_idx=p if 6 <= pl < 18 else None)
            return c
        return _b

    experiments += [
        ("D1_del_verb_exp_top20", make_exp_del(20)),
        ("D2_router_neur_a030", make_router_steer(0.30)),
    ]

    # ---- Family E: Individual SwiGLU FFN Neuron Deletions & Boosts ----
    def make_neuron_del(k_del):
        def _b():
            c = InterventionContext(model)
            for r in verb_neurons[:k_del]:
                c.add_neuron_scale(r["layer"], r["expert"], r["neuron"], 0.0, pass_idx=r["pass"] if 6 <= r["layer"] < 18 else None)
            return c
        return _b

    def make_neuron_combo(k_del, k_boost, boost_mult=2.0):
        def _b():
            c = InterventionContext(model)
            for r in verb_neurons[:k_del]:
                c.add_neuron_scale(r["layer"], r["expert"], r["neuron"], 0.0, pass_idx=r["pass"] if 6 <= r["layer"] < 18 else None)
            for r in neur_neurons[:k_boost]:
                c.add_neuron_scale(r["layer"], r["expert"], r["neuron"], boost_mult, pass_idx=r["pass"] if 6 <= r["layer"] < 18 else None)
            return c
        return _b

    experiments += [
        ("E1_del_verb_neurons_top30", make_neuron_del(30)),
        ("E2_combo_neurons_30del_30boost", make_neuron_combo(30, 30, 2.0)),
    ]

    all_results = []
    for name, builder in experiments:
        res = eval_condition(model, processor, name, builder, base_think, base_acc)
        all_results.append(res)
        # Checkpoint after every experiment!
        with open("/content/exp3_sweep_results.json", "w") as f:
            json.dump({"baseline_09": base_s, "baseline_trace": base_tm, "runs": all_results}, f, indent=2)

    print("\n================ EXP3 LEADERBOARD ================", flush=True)
    for r in sorted(all_results, key=lambda x: (x["summary"]["accuracy"], x["think_reduction_pct"]), reverse=True):
        s = r["summary"]
        tm = r["trace_metrics"]
        print(
            f"  {r['name']:32s} | acc={s['n_correct']:2d}/{s['n']} ({r['delta_acc']*100:+5.1f}pp) | "
            f"think={s['total_think_tokens']:5d} ({r['think_reduction_pct']:+6.1f}%) | "
            f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.1f}"
        )
    return all_results

if __name__ == "__main__":
    run_exp3(model, processor)
