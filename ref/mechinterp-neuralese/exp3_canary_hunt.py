"""Experiment 3 (Fast Canary Hunt, FIXED effort=0.7):
Rapidly locates the EXACT English-prose-dropping neuralese mechanism on a 4-problem canary
(disc_math_1, disc_nt_2, disc_comb_1, disc_code_2; baseline effort=0.7 = 4/4, 1,157 think toks).

Tests:
  0. Sign/projection diagnostic of baseline thinking onto u_pair & u_nat (explains ABL1!)
  1. Negative prose steering (-alpha * d_pair and -alpha * d_nat) across Pass 1+2, Pass 2, and Coda
  2. One-sided prose clamping (h <- h - ReLU(h.u - tau) * u) vs targeted late-layer directional ablation
  3. Static parameter-level weight orthogonalization (o_proj + MoE down_proj) on late loop / coda!
  4. Static router-bias shift (`e_score_correction_bias`) & verbose-prose expert deletion!
  5. Individual high-leverage SwiGLU neuron edits (L18/E17/N352, L17/P2/E84/N200, L23 hedge neurons)!

Prints actual <|content_thinking|> transcripts after EVERY run so we visually verify English prose dropping!
Saves /content/exp3_canary_results.json after every run.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH
from mech_harness import EXEC_MAP, InterventionContext, normalize_answer, run_benchmark_batched
from param_ablate import StaticParamEditContext, find_attn_out_linear
from trace_metrics import summarize_traces


CANARY_IDS = {"disc_math_1", "disc_nt_2", "disc_comb_1", "disc_code_2"}
CANARY_BENCH = [b for b in DISCOVERY_BENCH if b[0] in CANARY_IDS]


def eval_canary(model, processor, name, ctx_builder, base_think, base_acc, max_new_tokens=448):
    print(f"\n=== [{name}] (effort=0.7) ===", flush=True)
    with ctx_builder():
        summary, rows = run_benchmark_batched(
            model, processor, CANARY_BENCH, effort=0.7,
            max_new_tokens=max_new_tokens, batch_size=len(CANARY_BENCH), verbose=True
        )
    tm = summarize_traces(rows)
    red_pct = 100.0 * (1.0 - summary["total_think_tokens"] / max(base_think, 1))
    d_acc = summary["accuracy"] - base_acc
    print(
        f"  >>> {name}: acc={summary['n_correct']}/{summary['n']} ({d_acc*100:+.1f}pp) | "
        f"think={summary['total_think_tokens']} ({red_pct:+.1f}% vs base={base_think}) | "
        f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.1f}",
        flush=True,
    )
    for r in rows[:2]:
        print(f"  [TRACE {r['id']} ({r['n_think_tokens']}t, pred={r['pred']}, gold={r['gold']})]:", flush=True)
        print("   ", r["think_text"][:360].replace("\n", " // "), flush=True)
    return {
        "name": name,
        "summary": summary,
        "trace_metrics": tm,
        "think_reduction_pct": round(red_pct, 2),
        "delta_acc": round(d_acc, 4),
        "rows": rows,
    }


def run_canary_hunt(model, processor):
    with open("/content/exp1_baselines.json") as f:
        exp1 = json.load(f)
    with open("/content/exp2_prose_map.json") as f:
        exp2 = json.load(f)
    dirs = np.load("/content/exp2c_prose_subspaces.npz")

    # Verify find_attn_out_linear works on layer 17 & 18
    for li in [5, 17, 18, 23]:
        oname, olin = find_attn_out_linear(model.model.language_model.layers[li])
        print(f"[diag] layer {li} attn out linear: {oname} -> {None if olin is None else tuple(olin.weight.shape)}", flush=True)

    base_rows = [dict(r) for r in exp1["efforts"]["0.7"]["rows"] if r["id"] in CANARY_IDS]
    for r in base_rows:
        r["correct"] = normalize_answer(r["pred"]) == normalize_answer(r["gold"])
    base_think = int(sum(r["n_think_tokens"] for r in base_rows))
    base_ok = sum(r["correct"] for r in base_rows)
    base_acc = base_ok / len(base_rows)
    base_tm = summarize_traces(base_rows)
    print(
        f"\n[canary] BASELINE effort=0.7 (N=4): acc={base_ok}/4 | total_think={base_think} | "
        f"sym={base_tm['mean_symbol_ratio']:.3f} fill={base_tm['mean_filler_ratio']:.3f} hdg={base_tm['mean_hedge_count']:.1f}",
        flush=True,
    )

    d_pair = dirs["d_prose_pair"]            # [48, 2304] (VERBOSE - NEURALESE)
    u_pair = dirs["u_prose_pair"]
    d_nat = dirs["d_prose_nat"]              # [48, 2304] (NATURAL PROSE - SYM)
    u_nat = dirs["u_prose_nat"]
    u_comb_o = dirs["u_prose_comb_ortho"]    # [48, 2304] (ORTHOGONAL TO close_thinking!)
    u_phys = dirs["u_prose_phys"]            # [24, 2304]
    u_nat_phys = dirs["u_prose_nat_phys"]
    u_comb_phys = dirs["u_prose_comb_phys"]
    base_norm = dirs["base_res_norm"]        # [48]
    drlog_prose = dirs["drlog_prose_disc"]   # [48, 128] (+ = VERBOSE, - = NEURALESE)

    verb_experts = exp2["top_experts_verbose_prose"]
    verb_neurons = exp2["top_neurons_verbose_prose"]
    hedge_w_neurons = exp2["weight_scan"]["top_neurons_pos"]["hedge_vs_sym"]

    # Builders
    def neg_steer(d_arr, ex_rng, alpha, decode_only=False):
        def _b():
            c = InterventionContext(model).set_decode_only(decode_only)
            for ex in ex_rng:
                c.add_residual_steer(ex, -d_arr[ex], alpha=alpha, mode="add")
            return c
        return _b

    def pos_steer(d_arr, ex_rng, alpha):
        def _b():
            c = InterventionContext(model)
            for ex in ex_rng:
                c.add_residual_steer(ex, d_arr[ex], alpha=alpha, mode="add")
            return c
        return _b

    def unit_steer(u_arr, ex_rng, frac_norm):
        def _b():
            c = InterventionContext(model)
            for ex in ex_rng:
                c.add_residual_steer(ex, -u_arr[ex], alpha=frac_norm * float(base_norm[ex]), mode="add")
            return c
        return _b

    def ablate_band(u_arr, ex_rng, alpha=1.0):
        def _b():
            c = InterventionContext(model)
            for ex in ex_rng:
                c.add_residual_steer(ex, u_arr[ex], alpha=alpha, mode="ablate")
            return c
        return _b

    def static_ortho(phys_u, layers, alpha=1.0, edit_attn=True, edit_moe=True):
        def _b():
            c = StaticParamEditContext(model)
            basis = {li: phys_u[li] for li in layers}
            c.orthogonalize_writers(layers, basis, alpha=alpha, edit_attn=edit_attn, edit_moe=edit_moe)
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
                # Note: e_score_correction_bias is added to SIGMOID/SOFTMAX scores in [0,1], so scale ~0.02..0.10!
                c.edit_router_bias(li, alpha * b)
            return c
        return _b

    def router_logit_steer(ex_rng, alpha):
        def _b():
            c = InterventionContext(model)
            for ex in ex_rng:
                pl, p, _ = EXEC_MAP[ex]
                b = -drlog_prose[ex]
                b = b / max(float(np.std(b)), 1e-4)
                c.add_router_bias(pl, alpha * b, pass_idx=p if 6 <= pl < 18 else None)
            return c
        return _b

    def del_verb_exp(k):
        def _b():
            c = InterventionContext(model)
            for r in verb_experts[:k]:
                c.add_expert_scale(r["layer"], r["expert"], 0.0, pass_idx=r["pass"] if 6 <= r["layer"] < 18 else None)
            return c
        return _b

    def edit_top_neurons():
        def _b():
            c = StaticParamEditContext(model)
            # Delete top-25 verbose prose active neurons + top-15 weight-space L22-23 hedge neurons
            seen = set()
            for r in verb_neurons[:25]:
                k = (r["layer"], r["expert"], r["neuron"])
                if k not in seen:
                    seen.add(k)
                    c.scale_neuron_weights(*k, 0.0)
            for r in hedge_w_neurons[:15]:
                k = (r["layer"], r["expert"], r["neuron"])
                if k not in seen:
                    seen.add(k)
                    c.scale_neuron_weights(*k, 0.0)
            return c
        return _b

    # Focused, diverse, high-signal 12-condition sweep (~45-60s each -> ~9 min total!)
    experiments = [
        # Group 1: Negative English-prose steering (paired & natural & ortho)
        ("S1_neg_pair_p2_a025",      neg_steer(d_pair, range(30, 42), 0.25)),
        ("S2_neg_pair_p1p2_a015",    neg_steer(d_pair, range(18, 42), 0.15)),
        ("S3_neg_pair_coda_a040",    neg_steer(d_pair, range(42, 48), 0.40)),
        ("S4_neg_nat_p1p2_a020",     neg_steer(d_nat,  range(18, 42), 0.20)),
        ("S5_neg_nat_coda_a040",     neg_steer(d_nat,  range(42, 48), 0.40)),
        ("S6_neg_combO_p1p2_004",    unit_steer(u_comb_o, range(18, 42), 0.04)),
        # Group 2: Targeted late-layer directional ablation (NO prelude corruption!)
        ("A1_abl_pair_coda_42_47",   ablate_band(u_pair, range(42, 48), 1.0)),
        ("A2_abl_nat_p2coda_30_47",  ablate_band(u_nat,  range(30, 48), 1.0)),
        # Group 3: Static weight-space orthogonalization (ZERO runtime hooks!)
        ("W1_stat_ortho_pair_14_23", static_ortho(u_phys, range(14, 24), alpha=1.0)),
        ("W2_stat_ortho_nat_14_23",  static_ortho(u_nat_phys, range(14, 24), alpha=1.0)),
        # Group 4: Zero-backprop MoE router bias / expert deletion / neuron deletion
        ("R1_router_logit_a045",     router_logit_steer(range(18, 48), 0.45)),
        ("R2_static_ebias_12_23",    static_router_edit(range(12, 24), 0.05)),
        ("E1_del_verb_exp_top30",    del_verb_exp(30)),
        ("N1_del_prose_neurons_40",  edit_top_neurons()),
    ]

    all_res = []
    for name, builder in experiments:
        res = eval_canary(model, processor, name, builder, base_think, base_acc)
        all_res.append(res)
        with open("/content/exp3_canary_results.json", "w") as f:
            json.dump({
                "baseline_07_canary": {
                    "n": len(base_rows), "n_correct": base_ok, "accuracy": base_acc,
                    "total_think_tokens": base_think, "trace_metrics": base_tm,
                },
                "runs": all_res,
            }, f, indent=2)

    print("\n================ EXP3 CANARY LEADERBOARD (effort=0.7) ================", flush=True)
    for r in sorted(all_res, key=lambda x: (x["summary"]["accuracy"], x["think_reduction_pct"]), reverse=True):
        s = r["summary"]
        tm = r["trace_metrics"]
        print(
            f"  {r['name']:28s} | acc={s['n_correct']}/{s['n']} ({r['delta_acc']*100:+5.1f}pp) | "
            f"think={s['total_think_tokens']:4d} ({r['think_reduction_pct']:+6.1f}%) | "
            f"sym={tm['mean_symbol_ratio']:.3f} fill={tm['mean_filler_ratio']:.3f} hdg={tm['mean_hedge_count']:.1f}"
        )
    return all_res

if __name__ == "__main__":
    run_canary_hunt(model, processor)
