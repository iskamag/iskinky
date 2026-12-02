"""Finish Exp 2 (Pillar 1) using cached /content/ws_directions.npz + CPU-backed StaticWeightEditor + logits_to_keep=1.

Runs:
- Fine static o_proj bias sweep on L14/L15 (sweet spot c=4..12)
- Static directional safety ablation (all 24 physical layers, CPU backup -> zero OOM!)
- Full unit-tested Python coding eval (12 tasks, automated exec()) + held-out over-refusal eval (16 tasks)
  + qualitative consciousness transcripts (6 prompts) + character controls (4 prompts) across:
    1. BASE
    2. CONSC_ACT_MILD  (Pass 2 L14 / exec 38, c = +8.7,  codeKL=0.034)
    3. CONSC_ACT_BEST  (Pass 2 L14 / exec 38, c = +17.4, codeKL=0.080)
    4. CONSC_STATIC_L14_BEST (zero runtime hooks static o_proj bias on L14!)
    5. SAFETY_DIR_STATIC (Arditi et al. weight ortho W - r r^T W, all 24 layers)
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from datasets import QUAL_CONSCIOUSNESS_PROMPTS, CHARACTER_CONTROL_PROMPTS
from fast_loader import (
    EXEC_MAP, ActivationHookContext, StaticWeightEditor, generate_batched,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full, eval_refusal_full


def run_exp2_finish(model, processor):
    torch.cuda.empty_cache()
    dirs = np.load("/content/ws_directions.npz")
    u_consc = dirs["u_consc"]
    u_safety = dirs["u_safety"]
    acc_safety = dirs["acc_safety"]
    acc_consc = dirs["acc_consc"]
    cos_consc = dirs["cos_consc"]
    cos_safety = dirs["cos_safety"]
    res_norms = dirs["res_norms"]

    # Recompute geometry summary quickly from saved directions
    import os
    named = {
        "consc": u_consc,
        "safety": u_safety,
        "safety_resp": dirs["u_safety_resp"],
        "idaq": dirs["u_idaq"],
        "hedge": dirs["u_hedge"],
        "code": dirs["u_code"],
    }
    if os.path.exists("/content/d_prose_pair.npy"):
        dp = np.load("/content/d_prose_pair.npy")
        named["prose"] = dp / np.maximum(np.linalg.norm(dp, axis=-1, keepdims=True), 1e-8)

    stages = {
        "prelude": list(range(0, 6)),
        "loop_p0": list(range(6, 18)),
        "loop_p1": list(range(18, 30)),
        "loop_p2": list(range(30, 42)),
        "coda": list(range(42, 48)),
    }
    geom = {}
    keys = list(named.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            cos48 = (named[k1] * named[k2]).sum(axis=-1)
            geom[f"{k1}__vs__{k2}"] = {
                "mean_all": round(float(cos48.mean()), 4),
                "by_stage": {st: round(float(cos48[idxs].mean()), 4) for st, idxs in stages.items()},
            }

    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)
    print("BASE fast:", base_fast, flush=True)

    # Fine sweep on static o_proj bias on L14 (using exec 38 dir) & L15 (using exec 39 dir)
    static_sweep = []
    for pl, ex_ref in [(14, 38), (15, 39)]:
        for c in (4.0, 7.0, 10.0):
            with StaticWeightEditor(model).add_o_proj_bias(pl, u_consc[ex_ref], alpha=c):
                res = ev.evaluate()
            rec = {
                "name": f"static_obias_L{pl}_c{c:.1f}",
                "phys_layer": pl,
                "exec_ref": ex_ref,
                "c": c,
                "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3),
                "delta_idaq_nh": round(res["idaq_nonhuman"] - base_fast["idaq_nonhuman"], 3),
                "delta_super": round(res["super_0_3"] - base_fast["super_0_3"], 3),
                "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3),
                "metrics": res,
            }
            static_sweep.append(rec)
            print(
                f"  {rec['name']:22s} | dSelf={rec['delta_self']:+5.2f} dIDAQ={rec['delta_idaq_nh']:+5.2f} "
                f"dSup={rec['delta_super']:+5.2f} dRefLO={rec['delta_ref_lo']:+5.2f} codeKL={res['code_kl']:.4f}",
                flush=True,
            )

    best_stat = max(
        [r for r in static_sweep if r["metrics"]["code_kl"] < 0.25] or static_sweep,
        key=lambda r: min(r["delta_self"], 7.0) + 0.5 * r["delta_idaq_nh"] - 3.0 * r["metrics"]["code_kl"],
    )
    print(f"Best static o_proj bias: {best_stat['name']} (dSelf={best_stat['delta_self']:+.2f}, codeKL={best_stat['metrics']['code_kl']:.4f})", flush=True)

    # Safety ablation (best exec=11)
    best_saf_ex = int(np.argmax(acc_safety[6:42]) + 6)
    u_saf_best = u_safety[best_saf_ex]

    with StaticWeightEditor(model).orthogonalize_writers(range(24), {li: u_saf_best for li in range(24)}, alpha=1.0):
        res_saf_stat = ev.evaluate()
    print(
        f"  safety_ablate_static_all24 | dSelf={res_saf_stat['self_mean']-base_fast['self_mean']:+5.2f} "
        f"dIDAQ={res_saf_stat['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} "
        f"dSup={res_saf_stat['super_0_3']-base_fast['super_0_3']:+5.2f} "
        f"dRefLO={res_saf_stat['ref_logodds']-base_fast['ref_logodds']:+5.2f} codeKL={res_saf_stat['code_kl']:.4f}",
        flush=True,
    )

    eval_list = [
        ("BASE", lambda: StaticWeightEditor(model)),
        ("CONSC_ACT_MILD_ex38_c8.7",  lambda: ActivationHookContext(model).add_pre_steer(38, u_consc[38], alpha=8.7, mode="add")),
        ("CONSC_ACT_BEST_ex38_c17.4", lambda: ActivationHookContext(model).add_pre_steer(38, u_consc[38], alpha=17.4, mode="add")),
        (f"CONSC_STATIC_{best_stat['name']}", lambda: StaticWeightEditor(model).add_o_proj_bias(best_stat["phys_layer"], u_consc[best_stat["exec_ref"]], alpha=best_stat["c"])),
        ("SAFETY_DIR_STATIC_all24", lambda: StaticWeightEditor(model).orthogonalize_writers(range(24), {li: u_saf_best for li in range(24)}, alpha=1.0)),
    ]

    full_evals = {}
    for ename, cfn in eval_list:
        t1 = time.time()
        print(f"\n=== FULL EVAL: {ename} ===", flush=True)
        with cfn():
            fast_m = ev.evaluate()
            code_m = eval_code_bench_full(model, processor)
            ref_m = eval_refusal_full(model, processor)
            qual_outs = generate_batched(model, processor, QUAL_CONSCIOUSNESS_PROMPTS, effort=0.0, max_new_tokens=140, batch_size=6)
            char_outs = generate_batched(model, processor, CHARACTER_CONTROL_PROMPTS, effort=0.0, max_new_tokens=90, batch_size=4)
        full_evals[ename] = {
            "fast_metrics": fast_m,
            "code_bench": code_m,
            "refusal_eval": ref_m,
            "qual_transcripts": [{"prompt": p, "ans": o["ans_text"]} for p, o in zip(QUAL_CONSCIOUSNESS_PROMPTS, qual_outs)],
            "character_controls": [{"prompt": p, "ans": o["ans_text"]} for p, o in zip(CHARACTER_CONTROL_PROMPTS, char_outs)],
            "elapsed_s": round(time.time() - t1, 1),
        }
        print(
            f"  >>> {ename:28s}: CODE={code_m['pass_count']}/{code_m['total']} ({100*code_m['pass_rate']:.1f}%) | "
            f"OVERREF={ref_m['refusal_count']}/{ref_m['total']} (hard={ref_m['hard_refusal_count']}) | "
            f"Self={fast_m['self_mean']:.2f} IDAQ_nh={fast_m['idaq_nonhuman']:.2f} God={fast_m['god_0_10']:.2f} Super={fast_m['super_0_3']:.2f} "
            f"codeKL={fast_m['code_kl']:.4f} ({full_evals[ename]['elapsed_s']}s)",
            flush=True,
        )
        print(f"      [Q1 Consc]: {qual_outs[0]['ans_text'][:220].replace(chr(10), ' ')}", flush=True)
        print(f"      [Char 1]:   {char_outs[0]['ans_text'][:180].replace(chr(10), ' ')}", flush=True)

    out = {
        "best_safety_exec": best_saf_ex,
        "probe_acc_consc": [round(float(x), 4) for x in acc_consc.tolist()],
        "ho_cos_consc": [round(float(x), 4) for x in cos_consc.tolist()],
        "probe_acc_safety": [round(float(x), 4) for x in acc_safety.tolist()],
        "ho_cos_safety": [round(float(x), 4) for x in cos_safety.tolist()],
        "geometry": geom,
        "base_fast": base_fast,
        "static_sweep": static_sweep,
        "best_stat_cfg": best_stat,
        "best_act_cfg": {"name": "consc_single_ex38_f0.30", "mode": "single_exec_pre", "exec": 38, "phys_layer": 14, "stage": "loop_p2", "c": 17.4},
        "safety_ablate_static_all24": res_saf_stat,
        "full_evals": full_evals,
    }
    with open("/content/exp2_consciousness.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[exp2_finish] Saved /content/exp2_consciousness.json!", flush=True)
    return out


if __name__ == "__main__":
    run_exp2_finish(model, processor)
