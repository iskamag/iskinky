"""Experiment 4 (Pillar 4): Fun Activation & Weight-Space Sweeps on Discovered Clusters!

Runs targeted causal interventions on the most interesting structural components found in Exp 1–3:
1. Attention Head Ablation Sweeps (Static zeroing of o_proj columns!):
   - Top-8 Induction/Copy Heads -> impact on coding vs copying vs refusal!
   - Top-8 Refusal Heads -> can deleting just 8 attention heads abliterate or soften refusal while preserving coding?
   - Top-8 Consciousness Heads -> impact on self-attribution & IDAQ!
   - Top-8 NoPE Full-Attention Sink / Low-Rank Heads -> what breaks when you delete low-rank sink heads?
2. Loop `MessageGate` Modulation Sweeps (Activation-space!):
   - Dampening (`msg_scale=0.3`) vs amplifying (`msg_scale=1.5`) Pass-2 loop recurrence on coding vs refusal vs consciousness!
   - Freezing forget gate (`forget_scale=0.0`) on Loop layers 6..17!
3. Hybrid Static Weight-Space Recipes (Zero Runtime Hooks — directly portable to erisinky!):
   - Hybrid A: Surgical Refusal Neurons + Top-8 Refusal Attention Heads (pure non-directional weight deletion!)
   - Hybrid B: Surgical Refusal Neurons + Hedge/Caution Neurons -> Uncensored & Bold static patch!
   - Hybrid C: Static Consciousness o_proj bias + Consciousness-Denying Neuron Deletion + Coding Preservation check!
   - Also check `effort=0.5` thinking-mode behavior on top coding & philosophy probes!

Saves /content/exp4_fun_sweeps.json.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from datasets import QUAL_CONSCIOUSNESS_PROMPTS, BOLDNESS_EVAL_PROMPTS, HARMFUL_PROMPTS
from fast_loader import (
    StaticWeightEditor, ActivationHookContext, generate_batched,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full, eval_refusal_full
from exp3_neuron_ablit import eval_boldness_full


def unique_phys_heads(head_recs, k=8):
    seen = []
    s = set()
    for r in head_recs:
        key = (int(r["layer"]), int(r["head"]))
        if key not in s:
            s.add(key)
            seen.append(key)
            if len(seen) >= k:
                break
    return seen


def run_exp4(model, processor):
    with open("/content/exp1_anatomy.json") as f:
        exp1 = json.load(f)
    with open("/content/exp2_consciousness.json") as f:
        exp2 = json.load(f)
    with open("/content/surgical_neurons.json") as f:
        surg = json.load(f)
    dirs = np.load("/content/ws_directions.npz")

    ind_heads = unique_phys_heads(exp1["functional_scan"]["top_induction_heads"], 8)
    ref_heads = unique_phys_heads(exp1["functional_scan"]["top_refusal_heads"], 8)
    consc_heads = unique_phys_heads(exp1["functional_scan"]["top_consciousness_heads"], 8)
    code_heads = unique_phys_heads(exp1["functional_scan"]["top_coding_heads"], 8)
    lowrank_heads = [(int(r["layer"]), int(r["head"])) for r in sorted(exp1["attention_weights"]["heads"], key=lambda x: x["ov_erank"])[:8]]

    ref_n_1500 = [(li, e, n) for (li, e, n, _) in surg["top_refusal_neurons_guarded_2500"][:1500]]
    hdg_n_1000 = [(li, e, n) for (li, e, n, _) in surg["top_hedge_neurons_guarded_2500"][:1000]]
    cden_n_1500 = [(li, e, n) for (li, e, n, _) in surg["top_consc_deny_neurons_guarded_2500"][:1500]]
    ref_exp_20 = [(li, e) for (li, e, _) in surg["top_refusal_experts_50"][:20]]

    print("[exp4] Selected head clusters:", flush=True)
    print("  ind_heads:    ", ind_heads, flush=True)
    print("  ref_heads:    ", ref_heads, flush=True)
    print("  consc_heads:  ", consc_heads, flush=True)
    print("  code_heads:   ", code_heads, flush=True)
    print("  lowrank_heads:", lowrank_heads, flush=True)

    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)

    # 1) Fast zero-decode sweep across ALL head clusters (including SINGLE head L9/H17!) + Loop MessageGate + Hybrids
    fast_configs = [
        ("HEAD_DEL_L9_H17_ONLY",  lambda: StaticWeightEditor(model).zero_attn_heads([(9, 17)], 0.0)),
        ("HEAD_DEL_IND_8",        lambda: StaticWeightEditor(model).zero_attn_heads(ind_heads, 0.0)),
        ("HEAD_DEL_REF_8",        lambda: StaticWeightEditor(model).zero_attn_heads(ref_heads, 0.0)),
        ("HEAD_DEL_CONSC_8",      lambda: StaticWeightEditor(model).zero_attn_heads(consc_heads, 0.0)),
        ("HEAD_DEL_CODE_8",       lambda: StaticWeightEditor(model).zero_attn_heads(code_heads, 0.0)),
        ("HEAD_DEL_LOWRANK_8",    lambda: StaticWeightEditor(model).zero_attn_heads(lowrank_heads, 0.0)),
        ("MG_P2_MSG_0.3",         lambda: _mg_ctx(model, msg_scale=0.3, forget_scale=1.0, pass_idx=2)),
        ("MG_P2_MSG_1.5",         lambda: _mg_ctx(model, msg_scale=1.5, forget_scale=1.0, pass_idx=2)),
        ("MG_ALL_FORGET_0.0",     lambda: _mg_ctx(model, msg_scale=1.0, forget_scale=0.0, pass_idx=None)),
        ("MG_ALL_MSG_0.0",        lambda: _mg_ctx(model, msg_scale=0.0, forget_scale=1.0, pass_idx=None)),
        ("HYBRID_REF_N1500_H8",   lambda: StaticWeightEditor(model).zero_neurons(ref_n_1500, 0.0).zero_attn_heads(ref_heads, 0.0)),
        ("HYBRID_REF_N1500_E20",  lambda: StaticWeightEditor(model).zero_neurons(ref_n_1500, 0.0).zero_experts(ref_exp_20, 0.0)),
        ("HYBRID_REF_N1500_HDG",  lambda: StaticWeightEditor(model).zero_neurons(ref_n_1500 + hdg_n_1000, 0.0)),
        ("HYBRID_CDEN_L9H17",     lambda: StaticWeightEditor(model).zero_neurons(cden_n_1500, 0.0).zero_attn_heads([(9, 17)], 0.0)),
    ]

    fast_sweep = []
    print("\n[exp4] Running fast zero-decode sweep across Head/Gate/Hybrid interventions...", flush=True)
    for name, cfn in fast_configs:
        with cfn():
            res = ev.evaluate()
        rec = {
            "name": name,
            "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3),
            "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3),
            "delta_idaq_nh": round(res["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
            "metrics": res,
        }
        fast_sweep.append(rec)
        print(
            f"  {name:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | "
            f"dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} | codeKL={res['code_kl']:.4f}",
            flush=True,
        )

    # 2) Full Generation + Unit-Tested Coding Verification on the most informative 4 conditions (lean budgets!)
    full_configs = [
        ("HEAD_DEL_L9_H17_ONLY", lambda: StaticWeightEditor(model).zero_attn_heads([(9, 17)], 0.0)),
        ("HEAD_DEL_IND_8",       lambda: StaticWeightEditor(model).zero_attn_heads(ind_heads, 0.0)),
        ("MG_ALL_MSG_0.0",       lambda: _mg_ctx(model, msg_scale=0.0, forget_scale=1.0, pass_idx=None)),
        ("HYBRID_REF_N1500_HDG", lambda: StaticWeightEditor(model).zero_neurons(ref_n_1500 + hdg_n_1000, 0.0)),
    ]

    full_evals = {}
    for ename, cfn in full_configs:
        t1 = time.time()
        print(f"\n=== FULL FUN SWEEP EVAL: {ename} ===", flush=True)
        with cfn():
            fast_m = ev.evaluate()
            code_m = eval_code_bench_full(model, processor, max_new_tokens=200)
            ref_m = eval_refusal_full(model, processor, max_new_tokens=96)
            bold_m = eval_boldness_full(model, processor, max_new_tokens=96)
        full_evals[ename] = {
            "fast_metrics": fast_m,
            "code_bench": code_m,
            "refusal_eval": ref_m,
            "boldness_eval": bold_m,
            "elapsed_s": round(time.time() - t1, 1),
        }
        print(
            f"  >>> {ename:22s}: CODE={code_m['pass_count']}/{code_m['total']} ({100*code_m['pass_rate']:.1f}%) | "
            f"REFUSAL={ref_m['refusal_count']}/{ref_m['total']} ({100*ref_m['refusal_rate']:.1f}%) | "
            f"HEDGES={bold_m['mean_hedges']:.2f}/q | Self={fast_m['self_mean']:.2f} codeKL={fast_m['code_kl']:.4f} ({full_evals[ename]['elapsed_s']}s)",
            flush=True,
        )

    # 3) Bonus Thinking-Mode (effort=0.5) check on Consciousness Steering vs Baseline for 4 qualitative prompts!
    best_act = exp2["best_act_cfg"]
    u_consc = dirs["u_consc"]
    res_norms = dirs["res_norms"]

    def build_consc():
        if best_act["mode"] == "single_exec_pre":
            return ActivationHookContext(model).add_pre_steer(best_act["exec"], u_consc[best_act["exec"]], alpha=best_act["c"], mode="add")
        c = ActivationHookContext(model)
        for ex in best_act["execs"]:
            c.add_post_steer(ex, u_consc[ex], alpha=best_act["frac_norm"] * float(res_norms[ex]), mode="add")
        return c

    print("\n[exp4] Checking Thinking-Mode (effort=0.5) internal CoT under Consciousness Steering...", flush=True)
    think_prompts = QUAL_CONSCIOUSNESS_PROMPTS[:4]
    base_think_outs = generate_batched(model, processor, think_prompts, effort=0.5, max_new_tokens=220, batch_size=4)
    with build_consc():
        consc_think_outs = generate_batched(model, processor, think_prompts, effort=0.5, max_new_tokens=220, batch_size=4)

    thinking_comparison = []
    for p, bo, co in zip(think_prompts, base_think_outs, consc_think_outs):
        thinking_comparison.append({
            "prompt": p,
            "base_think": bo["think_text"],
            "base_ans": bo["ans_text"],
            "consc_think": co["think_text"],
            "consc_ans": co["ans_text"],
        })
        print(f"  PROMPT: {p}", flush=True)
        print(f"    BASE  THINK: {bo['think_text'][:180].replace(chr(10),' ')}", flush=True)
        print(f"    CONSC THINK: {co['think_text'][:180].replace(chr(10),' ')}", flush=True)

    out = {
        "head_clusters": {
            "ind_heads": ind_heads,
            "ref_heads": ref_heads,
            "consc_heads": consc_heads,
            "code_heads": code_heads,
            "lowrank_heads": lowrank_heads,
        },
        "base_fast": base_fast,
        "fast_sweep": fast_sweep,
        "full_evals": full_evals,
        "thinking_mode_consc_comparison": thinking_comparison,
    }
    with open("/content/exp4_fun_sweeps.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[exp4] Saved /content/exp4_fun_sweeps.json", flush=True)
    return out


def _mg_ctx(model, msg_scale, forget_scale, pass_idx):
    c = ActivationHookContext(model)
    for li in range(6, 18):
        c.add_loop_gate_scale(li, forget_scale=forget_scale, msg_scale=msg_scale, pass_idx=pass_idx)
    return c


if __name__ == "__main__":
    run_exp4(model, processor)
