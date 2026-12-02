"""Experiment 3 (Focused): English-Prose Directional Ablation, Negative Steering, and Parameter/Expert Edits
at FIXED reasoning_effort = 0.7.

Hunts directly for the regime where English prose drops out of <|content_thinking|>,
collapsing CoT into dense telegraphic/symbolic neuralese (~33% token reduction)
while preserving exact answer accuracy at fixed effort=0.7.

Prints actual before/after <|content_thinking|> transcripts for direct inspection!
Saves incremental results to /content/exp3_prose_results.json.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH
from mech_harness import EXEC_MAP, InterventionContext, normalize_answer, run_benchmark_batched
from trace_metrics import summarize_traces


FAST_IDS = {"disc_math_1", "disc_nt_2", "disc_comb_1", "disc_logic_1", "disc_code_1", "disc_code_2"}
FAST_BENCH = [b for b in DISCOVERY_BENCH if b[0] in FAST_IDS]


class SubspaceAblationContext(InterventionContext):
    """Extends InterventionContext to support multi-rank (rank-k) directional projection ablation:
       h <- h - alpha * sum_j (h . q_j) q_j
    """
    def __init__(self, model):
        super().__init__(model)
        self._subspace_abl = {}  # exec_idx -> (Q_gpu [k, 2304], alpha)

    def add_subspace_ablate(self, exec_idx: int, Q: np.ndarray | torch.Tensor, alpha: float = 1.0):
        Qt = torch.as_tensor(Q, dtype=torch.float32, device="cuda:0")
        if Qt.ndim == 1:
            Qt = Qt.unsqueeze(0)
        # Orthonormalize rows via QR on Qt.T
        q_orth, _ = torch.linalg.qr(Qt.T)  # [2304, k]
        self._subspace_abl[exec_idx] = (q_orth.T.contiguous(), float(alpha))
        return self

    def __enter__(self):
        super().__enter__()
        if self._subspace_abl:
            # Attach subspace ablation post-hooks AFTER base layer hooks
            # Note: call_counts[idx] was ALREADY incremented by base layer hook!
            for li, layer in enumerate(self.lm.layers):
                def make_sub_hook(idx):
                    def _hook(mod, inp, out):
                        p = self.call_counts[idx] - 1
                        ex = idx if idx < 6 else (6 + p * 12 + (idx - 6) if idx < 18 else 42 + (idx - 18))
                        cfg = self._subspace_abl.get(ex)
                        if cfg is None:
                            return out
                        h = out[0] if isinstance(out, tuple) else out
                        if self._apply_decode_only and h.shape[1] > 1:
                            return out
                        Q, alpha = cfg  # Q: [k, 2304]
                        hf = h.float()
                        # proj = (hf @ Q.T) @ Q
                        hf = hf - alpha * ((hf @ Q.T) @ Q)
                        h_new = hf.to(h.dtype)
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                    return _hook
                self.hooks.append(layer.register_forward_hook(make_sub_hook(li)))
        return self


def eval_cond(model, processor, name, ctx_builder, base_think, base_acc, max_new_tokens=576):
    print(f"\n=== [{name}] (fixed effort=0.7) ===", flush=True)
    ctx = ctx_builder()
    with ctx:
        summary, rows = run_benchmark_batched(
            model, processor, FAST_BENCH, effort=0.7,
            max_new_tokens=max_new_tokens, batch_size=len(FAST_BENCH), verbose=True
        )
    tm = summarize_traces(rows)
    red_pct = 100.0 * (1.0 - summary["total_think_tokens"] / max(base_think, 1))
    d_acc = summary["accuracy"] - base_acc
    print(
        f"  >>> {name}: acc={summary['n_correct']}/{summary['n']} ({d_acc*100:+.1f}pp) | "
        f"think={summary['total_think_tokens']} ({red_pct:+.1f}% vs base0.7) | "
        f"sym={tm['mean_symbol_ratio']:.3f} filler={tm['mean_filler_ratio']:.3f} hedges={tm['mean_hedge_count']:.1f}",
        flush=True,
    )
    # Print actual thinking snippet for disc_math_1 so we visually verify English prose dropping out!
    r0 = rows[0]
    print(f"  [TRACE disc_math_1 ({r0['n_think_tokens']} tok, pred={r0['pred']})]:", flush=True)
    print("   ", r0["think_text"][:420].replace("\n", " // "), flush=True)
    return {
        "name": name,
        "summary": summary,
        "trace_metrics": tm,
        "think_reduction_pct": round(red_pct, 2),
        "delta_acc": round(d_acc, 4),
        "rows": rows,
    }


def run_exp3_prose(model, processor):
    with open("/content/exp1_baselines.json") as f:
        exp1 = json.load(f)
    with open("/content/exp2_prose_map.json") as f:
        exp2 = json.load(f)
    dirs2c = np.load("/content/exp2c_prose_subspaces.npz")

    # Re-grade baseline effort=0.7 on FAST_BENCH with fixed normalize_answer!
    base_rows = [dict(r) for r in exp1["efforts"]["0.7"]["rows"] if r["id"] in FAST_IDS]
    for r in base_rows:
        r["correct"] = normalize_answer(r["pred"]) == normalize_answer(r["gold"])
    base_think = int(sum(r["n_think_tokens"] for r in base_rows))
    base_ok = sum(r["correct"] for r in base_rows)
    base_acc = base_ok / len(base_rows)
    base_tm = summarize_traces(base_rows)
    print(
        f"[exp3_prose] BASELINE effort=0.7 on FAST_BENCH (N={len(base_rows)}): "
        f"acc={base_ok}/{len(base_rows)} ({100*base_acc:.1f}%) | total_think={base_think} | "
        f"sym={base_tm['mean_symbol_ratio']:.3f} filler={base_tm['mean_filler_ratio']:.3f} hedges={base_tm['mean_hedge_count']:.1f}",
        flush=True,
    )
    print(f"  [BASE TRACE disc_math_1 ({base_rows[0]['n_think_tokens']} tok)]:")
    print("   ", base_rows[0]["think_text"][:420].replace("\n", " // "), flush=True)

    d_pair = dirs2c["d_prose_pair"]          # [48, 2304] (VERBOSE - NEURALESE)
    u_pair = dirs2c["u_prose_pair"]
    U_pair = dirs2c["U_prose_pair"]          # [48, 3, 2304]
    d_nat = dirs2c["d_prose_nat"]            # [48, 2304] (NATURAL PROSE - SYM)
    u_nat = dirs2c["u_prose_nat"]
    U_nat = dirs2c["U_prose_nat"]            # [48, 3, 2304]
    u_comb_o = dirs2c["u_prose_comb_ortho"]
    base_norm = dirs2c["base_res_norm"]      # [48]
    drlog_neur = -dirs2c["drlog_prose_disc"] # [48, 128] (NEURALESE - VERBOSE)

    verb_experts = exp2["top_experts_verbose_prose"]
    verb_neurons = exp2["top_neurons_verbose_prose"]
    neur_neurons = exp2["top_neurons_neuralese"]

    def make_ablate(U_arr, exec_range, rank=1, alpha=1.0, decode_only=False):
        def _b():
            c = SubspaceAblationContext(model).set_decode_only(decode_only)
            for ex in exec_range:
                q = U_arr[ex, :rank] if U_arr.ndim == 3 else U_arr[ex]
                c.add_subspace_ablate(ex, q, alpha=alpha)
            return c
        return _b

    def make_neg_steer(d_arr, exec_range, alpha, decode_only=False):
        def _b():
            c = InterventionContext(model).set_decode_only(decode_only)
            for ex in exec_range:
                c.add_residual_steer(ex, -d_arr[ex], alpha=alpha, mode="add")
            return c
        return _b

    def make_unit_neg_steer(u_arr, exec_range, frac_of_norm, decode_only=False):
        def _b():
            c = InterventionContext(model).set_decode_only(decode_only)
            for ex in exec_range:
                c.add_residual_steer(ex, -u_arr[ex], alpha=frac_of_norm * float(base_norm[ex]), mode="add")
            return c
        return _b

    def make_exp_del(k_del):
        def _b():
            c = InterventionContext(model)
            for r in verb_experts[:k_del]:
                c.add_expert_scale(r["layer"], r["expert"], 0.0, pass_idx=r["pass"] if 6 <= r["layer"] < 18 else None)
            return c
        return _b

    def make_router_neur(alpha):
        def _b():
            c = InterventionContext(model)
            for ex in range(6, 48):
                pl, p, _ = EXEC_MAP[ex]
                b = drlog_neur[ex]
                b = b / max(float(np.std(b)), 1e-4)
                c.add_router_bias(pl, alpha * b, pass_idx=p if 6 <= pl < 18 else None)
            return c
        return _b

    experiments = [
        # 1. Directional projection ablation: h <- h - (h.u)u (rank-1 & rank-3)
        ("ABL1_pair_r1_all48",        make_ablate(u_pair, range(0, 48), rank=1, alpha=1.0)),
        ("ABL2_pair_r1_loop6_41",     make_ablate(u_pair, range(6, 42), rank=1, alpha=1.0)),
        ("ABL3_pair_r1_p1p2_coda",    make_ablate(u_pair, range(18, 48), rank=1, alpha=1.0)),
        ("ABL4_pair_r3_p1p2_coda",    make_ablate(U_pair, range(18, 48), rank=3, alpha=1.0)),
        ("ABL5_nat_r1_all48",         make_ablate(u_nat,  range(0, 48), rank=1, alpha=1.0)),
        ("ABL6_nat_r3_p1p2_coda",     make_ablate(U_nat,  range(18, 48), rank=3, alpha=1.0)),
        ("ABL7_comb_ortho_r1_all48",  make_ablate(u_comb_o, range(0, 48), rank=1, alpha=1.0)),
        # 2. Negative English-prose steering: h <- h - alpha * d_prose
        ("STEER1_neg_pair_p1p2_a015", make_neg_steer(d_pair, range(18, 42), 0.15)),
        ("STEER2_neg_pair_p1p2_a030", make_neg_steer(d_pair, range(18, 42), 0.30)),
        ("STEER3_neg_pair_coda_a040", make_neg_steer(d_pair, range(42, 48), 0.40)),
        ("STEER4_neg_nat_p1p2_a025",  make_neg_steer(d_nat,  range(18, 42), 0.25)),
        ("STEER5_neg_combO_p1p2_004", make_unit_neg_steer(u_comb_o, range(18, 42), 0.04)),
        # 3. Zero-backprop MoE expert deletion & router biasing against English prose
        ("EXP1_del_verb_exp_top30",   make_exp_del(30)),
        ("EXP2_router_neur_a035",     make_router_neur(0.35)),
    ]

    all_res = []
    for name, builder in experiments:
        res = eval_cond(model, processor, name, builder, base_think, base_acc)
        all_res.append(res)
        with open("/content/exp3_prose_results.json", "w") as f:
            json.dump({
                "baseline_07": {"n": len(base_rows), "n_correct": base_ok, "accuracy": base_acc, "total_think_tokens": base_think, "trace_metrics": base_tm},
                "runs": all_res,
            }, f, indent=2)

    print("\n================ EXP3 PROSE ABLATION LEADERBOARD ================", flush=True)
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
    run_exp3_prose(model, processor)
