"""Experiment 2 (Lean, Fixed effort=0.7): Complete English-Prose vs Neuralese Mechanistic Extraction.

Runs at FIXED reasoning_effort=0.7 in ~90-120s total:
  1. Natural in-thinking English prose vs symbolic/math tokens inside Inkling's OWN effort=0.7 traces
     -> d_prose_nat[48, 2304], U_prose_nat[48, 3, 2304]
  2. Paired verbose English prose CoT vs dense symbolic neuralese CoT on 12 CONTRAST_PROBLEMS (8 disc / 4 HO)
     -> d_prose_pair[48, 2304], U_prose_pair[48, 3, 2304]
     -> router_logits [48, 128] & expert selection frequency shifts (verbose prose vs neuralese experts!)
     -> loop MessageGate rank-64 channel shifts [2, 12, 4, 64]
     -> individual SwiGLU neuron signed directional writes across active experts!
  3. Close-thinking vs mid-thinking (v_close) on real effort=0.7 traces -> orthogonalized prose direction!
  4. Weight-space 3.54M-neuron direct logit attribution (hedge/prose vs math/symbols & <|end_message|>)!

Saves:
  /content/exp2c_prose_subspaces.npz
  /content/exp2_prose_map.json
"""
import json
import re
import sys
import time
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH, CONTRAST_PROBLEMS
from exp2_mech_probe import COT_PAIRS, build_prefill_with_thinking
from exp2b_weight_and_heads import scan_all_3_5m_neurons
from mech_harness import EXEC_MAP, capture_forward_states


PROSE_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "we", "i", "you", "they", "it", "this", "that", "these", "those",
    "need", "must", "should", "can", "could", "will", "would", "may", "might",
    "let", "let's", "check", "verify", "carefully", "compute", "calculate", "find",
    "problem", "question", "answer", "final", "only", "inside", "boxed", "ensure",
    "extra", "text", "total", "number", "from", "with", "for", "of", "to", "in",
    "on", "at", "by", "as", "if", "so", "then", "now", "since", "because", "thus",
    "therefore", "however", "also", "just", "first", "second", "third", "next",
    "after", "before", "between", "each", "every", "all", "both", "some", "any",
    "have", "has", "had", "do", "does", "did", "get", "give", "gives", "make",
    "wait", "hmm", "actually", "means", "meaning", "suppose", "assume", "notice",
}
SYM_RE = re.compile(r"^[\s0-9=+\-*/^%()\[\]{}<>:;,.|&~_]+$")


def unit(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def classify_tok(s: str) -> str:
    st = s.strip()
    if not st:
        return "other"
    if SYM_RE.match(st):
        return "sym"
    low = re.sub(r"[^a-z']", "", st.lower())
    if low in PROSE_WORDS:
        return "prose"
    if len(low) >= 4 and st.replace(" ", "").isalpha():
        return "prose"
    return "other"


@torch.no_grad()
def run_exp2_prose_all(model, processor):
    t0 = time.time()
    device = "cuda:0"
    tok = processor.tokenizer
    lm = model.model.language_model

    with open("/content/exp1_baselines.json") as f:
        exp1 = json.load(f)
    pmap = {b[0]: b[2] for b in DISCOVERY_BENCH}

    # --- 1. Natural in-thinking English prose vs symbolic + close-thinking vs mid-thinking (effort=0.7) ---
    prose_vecs, sym_vecs = [], []
    close_vecs, mid_vecs = [], []
    prose_samples, sym_samples = [], []

    for row in exp1["efforts"]["0.7"]["rows"]:
        tt = row["think_text"]
        if not tt or row["n_think_tokens"] < 40:
            continue
        ids, base_len, add_len = build_prefill_with_thinking(processor, pmap[row["id"]], tt, effort=0.7)
        think_ids = ids[0, base_len:].tolist()
        prose_pos, sym_pos = [], []
        for off, tid in enumerate(think_ids):
            s = tok.decode([tid], skip_special_tokens=False)
            cls = classify_tok(s)
            if cls == "prose":
                prose_pos.append(base_len + off)
                if len(prose_samples) < 15:
                    prose_samples.append(s)
            elif cls == "sym":
                sym_pos.append(base_len + off)
                if len(sym_samples) < 15:
                    sym_samples.append(s)
        if len(prose_pos) < 8 or len(sym_pos) < 8:
            continue
        p_sel = [prose_pos[i] for i in np.linspace(0, len(prose_pos) - 1, min(20, len(prose_pos))).round().astype(int)]
        s_sel = [sym_pos[i] for i in np.linspace(0, len(sym_pos) - 1, min(20, len(sym_pos))).round().astype(int)]
        mid_sel = np.linspace(base_len + int(0.25 * add_len), base_len + int(0.65 * add_len), 6).round().astype(int).tolist()
        end_sel = [base_len + add_len - 3, base_len + add_len - 2, base_len + add_len - 1]
        all_pos = p_sel + s_sel + mid_sel + end_sel
        cap = capture_forward_states(model, ids.to(device), positions=all_pos, capture_experts=False)
        k1 = len(p_sel)
        k2 = k1 + len(s_sel)
        k3 = k2 + len(mid_sel)
        prose_vecs.append(cap["residual"][:, :k1, :].mean(axis=1))
        sym_vecs.append(cap["residual"][:, k1:k2, :].mean(axis=1))
        mid_vecs.append(cap["residual"][:, k2:k3, :].mean(axis=1))
        close_vecs.append(cap["residual"][:, k3:, :].mean(axis=1))

    P_arr = np.stack(prose_vecs)
    S_arr = np.stack(sym_vecs)
    diffs_nat = P_arr - S_arr  # VERBOSE PROSE minus SYMBOLIC
    M = len(diffs_nat)
    n_disc_nat = max(4, M - 3)
    d_prose_nat = diffs_nat[:n_disc_nat].mean(axis=0)
    u_prose_nat = unit(d_prose_nat)
    ho_cos_nat = (unit(diffs_nat[n_disc_nat:]) * u_prose_nat[None]).sum(axis=-1).mean(axis=0)

    U_prose_nat = np.zeros((48, 3, 2304), dtype=np.float32)
    for ex in range(48):
        _, _, vt = np.linalg.svd(diffs_nat[:n_disc_nat, ex, :], full_matrices=False)
        k = min(3, vt.shape[0])
        U_prose_nat[ex, :k] = vt[:k]
        if np.dot(U_prose_nat[ex, 0], u_prose_nat[ex]) < 0:
            U_prose_nat[ex, 0] = -U_prose_nat[ex, 0]

    diffs_close = np.stack(close_vecs) - np.stack(mid_vecs)
    v_close = diffs_close[:n_disc_nat].mean(axis=0)
    u_close = unit(v_close)
    ho_cos_close = (unit(diffs_close[n_disc_nat:]) * u_close[None]).sum(axis=-1).mean(axis=0)
    print(f"[exp2_prose] Natural prose + close-think done on {M} effort=0.7 traces ({time.time()-t0:.1f}s)", flush=True)

    # --- 2. Paired Verbose English CoT vs Dense Symbolic Neuralese CoT at FIXED effort=0.7 ---
    N = len(CONTRAST_PROBLEMS)
    verb_res = np.zeros((N, 48, 2304), dtype=np.float32)
    neur_res = np.zeros((N, 48, 2304), dtype=np.float32)
    verb_rlog = np.zeros((N, 48, 128), dtype=np.float32)
    neur_rlog = np.zeros((N, 48, 128), dtype=np.float32)
    verb_freq = np.zeros((48, 128), dtype=np.float32)
    neur_freq = np.zeros((48, 128), dtype=np.float32)
    verb_h64 = np.zeros((N, 2, 12, 4, 64), dtype=np.float32)
    neur_h64 = np.zeros((N, 2, 12, 4, 64), dtype=np.float32)
    verb_fmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    neur_fmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    verb_gmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    neur_gmean = np.zeros((N, 2, 12, 4), dtype=np.float32)

    exp_verb_sum = defaultdict(lambda: np.zeros(1152, dtype=np.float64))
    exp_verb_cnt = defaultdict(int)
    exp_neur_sum = defaultdict(lambda: np.zeros(1152, dtype=np.float64))
    exp_neur_cnt = defaultdict(int)

    for i, (prob, (n_txt, v_txt)) in enumerate(zip(CONTRAST_PROBLEMS, COT_PAIRS)):
        for kind, txt in [("verb", v_txt), ("neur", n_txt)]:
            ids, base_len, add_len = build_prefill_with_thinking(processor, prob, txt, effort=0.7)
            n_samp = min(16, max(1, add_len))
            pos = np.linspace(base_len, base_len + add_len - 1, n_samp).round().astype(int).tolist()
            cap = capture_forward_states(model, ids.to(device), positions=pos, capture_experts=True)
            if kind == "verb":
                verb_res[i] = cap["residual"].mean(axis=1)
                verb_rlog[i] = cap["router_logits"].mean(axis=1)
                verb_h64[i] = cap["msg_h64"].mean(axis=3)
                verb_fmean[i] = cap["msg_forget_mean"].mean(axis=3)
                verb_gmean[i] = cap["msg_gain_mean"].mean(axis=3)
                for ex in range(48):
                    np.add.at(verb_freq[ex], cap["topk_idx"][ex].ravel(), 1.0 / (N * n_samp))
                for (ex, e_idx), (_, act, rw) in cap["expert_acts"].items():
                    exp_verb_sum[(ex, e_idx)] += (act * rw[:, None]).sum(axis=0)
                    exp_verb_cnt[(ex, e_idx)] += act.shape[0]
            else:
                neur_res[i] = cap["residual"].mean(axis=1)
                neur_rlog[i] = cap["router_logits"].mean(axis=1)
                neur_h64[i] = cap["msg_h64"].mean(axis=3)
                neur_fmean[i] = cap["msg_forget_mean"].mean(axis=3)
                neur_gmean[i] = cap["msg_gain_mean"].mean(axis=3)
                for ex in range(48):
                    np.add.at(neur_freq[ex], cap["topk_idx"][ex].ravel(), 1.0 / (N * n_samp))
                for (ex, e_idx), (_, act, rw) in cap["expert_acts"].items():
                    exp_neur_sum[(ex, e_idx)] += (act * rw[:, None]).sum(axis=0)
                    exp_neur_cnt[(ex, e_idx)] += act.shape[0]
    print(f"[exp2_prose] Paired verbose vs neuralese captures done ({time.time()-t0:.1f}s)", flush=True)

    diffs_pair = verb_res - neur_res  # VERBOSE PROSE minus NEURALESE
    d_prose_pair = diffs_pair[:8].mean(axis=0)
    u_prose_pair = unit(d_prose_pair)
    ho_cos_pair = (unit(diffs_pair[8:]) * u_prose_pair[None]).sum(axis=-1).mean(axis=0)

    U_prose_pair = np.zeros((48, 3, 2304), dtype=np.float32)
    sv_pair = np.zeros((48, 3), dtype=np.float32)
    for ex in range(48):
        _, sv, vt = np.linalg.svd(diffs_pair[:8, ex, :], full_matrices=False)
        U_prose_pair[ex] = vt[:3]
        sv_pair[ex] = sv[:3]
        if np.dot(U_prose_pair[ex, 0], u_prose_pair[ex]) < 0:
            U_prose_pair[ex, 0] = -U_prose_pair[ex, 0]

    # Combined universal prose direction + orthogonalized against close_thinking!
    u_prose_comb = unit(u_prose_nat + u_prose_pair)
    u_prose_comb_ortho = np.zeros_like(u_prose_comb)
    for ex in range(48):
        v = u_prose_comb[ex] - np.dot(u_prose_comb[ex], u_close[ex]) * u_close[ex]
        u_prose_comb_ortho[ex] = unit(v)

    # Physical-layer-averaged prose direction (for static weight orthogonalization!)
    u_prose_phys = np.zeros((24, 2304), dtype=np.float32)
    u_prose_nat_phys = np.zeros((24, 2304), dtype=np.float32)
    u_prose_comb_phys = np.zeros((24, 2304), dtype=np.float32)
    for pl in range(24):
        if pl < 6:
            exs = [pl]
        elif pl < 18:
            exs = [6 + p * 12 + (pl - 6) for p in range(3)]
        else:
            exs = [42 + (pl - 18)]
        u_prose_phys[pl] = unit(u_prose_pair[exs].mean(axis=0))
        u_prose_nat_phys[pl] = unit(u_prose_nat[exs].mean(axis=0))
        u_prose_comb_phys[pl] = unit(u_prose_comb_ortho[exs].mean(axis=0))

    base_res_norm = np.linalg.norm(P_arr, axis=-1).mean(axis=0)

    # --- 3. MoE Expert & Loop MessageGate & Individual Neuron Ranking ---
    drlog_disc = (verb_rlog[:8] - neur_rlog[:8]).mean(axis=0)  # + = VERBOSE, - = NEURALESE
    drlog_ho = (verb_rlog[8:] - neur_rlog[8:]).mean(axis=0)
    dfreq = verb_freq - neur_freq

    def rank_experts(positive=True, topk=30):
        vals = drlog_disc if positive else -drlog_disc
        hvals = drlog_ho if positive else -drlog_ho
        order = np.argsort(vals.ravel())[::-1]
        out = []
        for idx in order:
            ex, e = divmod(int(idx), 128)
            if vals[ex, e] <= 0 or hvals[ex, e] <= 0:
                continue
            pl, p, stage = EXEC_MAP[ex]
            out.append({
                "exec": ex, "layer": pl, "pass": p, "stage": stage, "expert": e,
                "disc_dlogit": round(float(drlog_disc[ex, e]), 4),
                "ho_dlogit": round(float(drlog_ho[ex, e]), 4),
                "dfreq": round(float(dfreq[ex, e]), 4),
            })
            if len(out) >= topk:
                break
        return out

    # Loop MessageGate rank-64 channel ranking (verbose - neuralese)
    dh64 = verb_h64 - neur_h64
    dh64_disc = dh64[:8].mean(axis=0)
    dh64_ho = dh64[8:].mean(axis=0)
    dh64_t = dh64_disc / (dh64.std(axis=0) + 1e-4)
    top_h64 = []
    for fi in np.argsort(np.abs(dh64_t).ravel())[::-1]:
        p, lo, g, ch = np.unravel_index(fi, dh64_disc.shape)
        if dh64_disc[p, lo, g, ch] * dh64_ho[p, lo, g, ch] <= 0:
            continue
        top_h64.append({
            "pass": int(p + 1), "layer": int(lo + 6), "gate_idx": int(g), "channel": int(ch),
            "disc_delta": round(float(dh64_disc[p, lo, g, ch]), 4),
            "ho_delta": round(float(dh64_ho[p, lo, g, ch]), 4),
            "t_score": round(float(dh64_t[p, lo, g, ch]), 3),
        })
        if len(top_h64) >= 25:
            break

    # Individual SwiGLU neuron signed directional write onto u_prose_pair (FIXED 0-array default!)
    all_keys = set(exp_verb_sum.keys()) | set(exp_neur_sum.keys())
    zero_vec = np.zeros(1152, dtype=np.float64)
    denom = float(N * 16)
    neuron_cands = []
    for (ex, e_idx) in all_keys:
        cv = exp_verb_cnt.get((ex, e_idx), 0)
        cn = exp_neur_cnt.get((ex, e_idx), 0)
        if cv + cn < 8:
            continue
        mv = exp_verb_sum.get((ex, e_idx), zero_vec) / denom
        mn = exp_neur_sum.get((ex, e_idx), zero_vec) / denom
        d_act = mv - mn  # VERBOSE - NEURALESE
        pl, p, stage = EXEC_MAP[ex]
        w_dn = lm.layers[pl].mlp.experts.dequant_dn(e_idx, torch.float32)
        up_t = torch.from_numpy(u_prose_pair[ex]).to(w_dn.device)
        uc_t = torch.from_numpy(u_prose_comb_ortho[ex]).to(w_dn.device)
        proj_p = (up_t @ w_dn).cpu().numpy()
        proj_c = (uc_t @ w_dn).cpu().numpy()
        cnorm = w_dn.norm(dim=0).cpu().numpy()
        sw_p = d_act * proj_p  # + means writes MORE along VERBOSE prose!
        sw_c = d_act * proj_c
        for ni in np.argsort(np.abs(sw_p))[::-1][:3]:
            ni = int(ni)
            neuron_cands.append({
                "exec": ex, "layer": pl, "pass": p, "stage": stage, "expert": e_idx, "neuron": ni,
                "signed_write_prose": round(float(sw_p[ni]), 5),
                "signed_write_comb_ortho": round(float(sw_c[ni]), 5),
                "delta_eff_act": round(float(d_act[ni]), 4),
                "mean_verb_act": round(float(mv[ni]), 4),
                "mean_neur_act": round(float(mn[ni]), 4),
                "verb_hits": int(cv), "neur_hits": int(cn),
                "col_cos_prose": round(float(proj_p[ni] / max(cnorm[ni], 1e-8)), 4),
            })
    neuron_cands.sort(key=lambda x: abs(x["signed_write_prose"]), reverse=True)
    top_verb_neurons = [x for x in neuron_cands if x["signed_write_prose"] > 0][:35]
    top_neur_neurons = [x for x in neuron_cands if x["signed_write_prose"] < 0][:35]

    # --- 4. Weight-space 3.54M-neuron scan ---
    w_scan = scan_all_3_5m_neurons(model, processor)

    # Save npz & json
    np.savez(
        "/content/exp2c_prose_subspaces.npz",
        d_prose_nat=d_prose_nat, u_prose_nat=u_prose_nat, U_prose_nat=U_prose_nat,
        d_prose_pair=d_prose_pair, u_prose_pair=u_prose_pair, U_prose_pair=U_prose_pair,
        u_prose_comb=u_prose_comb, u_prose_comb_ortho=u_prose_comb_ortho,
        u_prose_phys=u_prose_phys, u_prose_nat_phys=u_prose_nat_phys, u_prose_comb_phys=u_prose_comb_phys,
        v_close=v_close, u_close=u_close,
        base_res_norm=base_res_norm,
        drlog_prose_disc=drlog_disc,
        dh64_prose_disc=dh64_disc,
    )

    cos_nat_pair = (u_prose_nat * u_prose_pair).sum(axis=-1)
    cos_pair_close = (u_prose_pair * u_close).sum(axis=-1)
    cos_nat_close = (u_prose_nat * u_close).sum(axis=-1)

    # Pass-to-pass cosine consistency of u_prose_pair inside loop layers 6..17!
    p0_p1_cos = (u_prose_pair[6:18] * u_prose_pair[18:30]).sum(axis=-1)
    p1_p2_cos = (u_prose_pair[18:30] * u_prose_pair[30:42]).sum(axis=-1)
    p0_p2_cos = (u_prose_pair[6:18] * u_prose_pair[30:42]).sum(axis=-1)

    report = {
        "ho_cos_nat": [round(float(x), 4) for x in ho_cos_nat],
        "ho_cos_pair": [round(float(x), 4) for x in ho_cos_pair],
        "ho_cos_close": [round(float(x), 4) for x in ho_cos_close],
        "cos_nat_vs_pair": [round(float(x), 4) for x in cos_nat_pair],
        "cos_pair_vs_close": [round(float(x), 4) for x in cos_pair_close],
        "cos_nat_vs_close": [round(float(x), 4) for x in cos_nat_close],
        "loop_pass_consistency": {
            "p0_vs_p1_mean_cos": round(float(p0_p1_cos.mean()), 4),
            "p1_vs_p2_mean_cos": round(float(p1_p2_cos.mean()), 4),
            "p0_vs_p2_mean_cos": round(float(p0_p2_cos.mean()), 4),
        },
        "sv_ratio_top1_to_top3": [round(float(sv_pair[ex, 0] / max(sv_pair[ex].sum(), 1e-8)), 4) for ex in range(48)],
        "norm_d_prose_pair": [round(float(x), 3) for x in np.linalg.norm(d_prose_pair, axis=-1)],
        "base_res_norm": [round(float(x), 2) for x in base_res_norm],
        "loop_gate_shift": {
            "verb_minus_neur_forget_mean": (verb_fmean.mean(axis=0) - neur_fmean.mean(axis=0)).round(4).tolist(),
            "verb_minus_neur_gain_mean": (verb_gmean.mean(axis=0) - neur_gmean.mean(axis=0)).round(4).tolist(),
        },
        "top_loop_h64_prose": top_h64,
        "top_experts_verbose_prose": rank_experts(positive=True, topk=35),
        "top_experts_neuralese": rank_experts(positive=False, topk=35),
        "top_neurons_verbose_prose": top_verb_neurons,
        "top_neurons_neuralese": top_neur_neurons,
        "weight_scan": w_scan,
    }
    with open("/content/exp2_prose_map.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n================ EXP2 PROSE MAP COMPLETE ({time.time()-t0:.1f}s) ================", flush=True)
    for name, arr in [
        ("HO-cos nat_prose", ho_cos_nat),
        ("HO-cos pair_prose", ho_cos_pair),
        ("HO-cos close_think", ho_cos_close),
        ("cos(nat, pair)", cos_nat_pair),
        ("cos(pair, close)", cos_pair_close),
        ("cos(nat, close)", cos_nat_close),
    ]:
        print(
            f"  {name:18s}: pre={arr[:6].mean():+.3f} p0={arr[6:18].mean():+.3f} "
            f"p1={arr[18:30].mean():+.3f} p2={arr[30:42].mean():+.3f} coda={arr[42:].mean():+.3f}"
        )
    print(f"  Loop cross-pass prose alignment: p0-p1={p0_p1_cos.mean():+.3f}, p1-p2={p1_p2_cos.mean():+.3f}, p0-p2={p0_p2_cos.mean():+.3f}")
    print("\nTop 8 VERBOSE-PROSE MoE experts (deletion targets):")
    for r in report["top_experts_verbose_prose"][:8]:
        print(" ", r)
    print("\nTop 8 NEURALESE MoE experts (symbolic/compressed):")
    for r in report["top_experts_neuralese"][:8]:
        print(" ", r)
    print("\nTop 8 INDIVIDUAL SwiGLU neurons pushing VERBOSE PROSE:")
    for r in top_verb_neurons[:8]:
        print(" ", r)
    print("\nTop 8 LOOP MessageGate rank-64 prose channels:")
    for r in top_h64[:8]:
        print(" ", r)
    print("\nTop 6 WEIGHT-SPACE HEDGE-vs-SYMBOL neurons (out of 3.54M):")
    for r in w_scan["top_neurons_pos"]["hedge_vs_sym"][:6]:
        print(" ", r)
    return report

if __name__ == "__main__":
    run_exp2_prose_all(model, processor)
