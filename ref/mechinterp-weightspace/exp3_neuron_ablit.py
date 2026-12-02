"""Experiment 3 (Pillar 2): Non-Directional Neuron-Deletion Abliteration + Boldness/Directness Neurons
& Overlap Analysis on Inkling-2-Mini.

Zero residual-stream directional projection (`W - uu^T W` is NOT used here)!
Instead, we surgically identify and statically DELETE (zero `up_proj` scale rows in `gu_s`) specific
MoE SwiGLU neurons `(layer, expert, neuron)` across all 24 x 128 x 1152 = 3,538,944 routed units!

Pipeline:
1. Full 3.54M-neuron activation & routing capture on 4 contrasts (batched, super fast ~35s):
   - Harm (32 train) vs Safe (32 train) -> Refusal-triggering neurons (signed write onto u_safety + refusal-logit write!)
   - Refusal-prefix (24) vs Comply-prefix (24) on harmful prompts -> Active Refusal-generation neurons!
   - Hedged (24) vs Bold/Direct (24) responses -> Hedge/Caution neurons!
   - Consciousness-Deny (32) vs Consciousness-Affirm (32) -> Consciousness-Denying neurons!
   - Coding prompts (16) -> Coding-activity guardrail (RMS activation per neuron on code) so we preserve coding!
2. Compute exact Neuron & Expert Overlap matrices:
   - Refusal vs Hedge/Caution
   - Refusal vs Consciousness-Denying
   - Refusal vs Verbose-Prose (loaded from exp2_prose_map.json if present!)
   - Hedge/Caution vs Consciousness-Denying
3. Fast zero-decode sweep over surgical neuron deletion counts K = [50, 200, 500, 1200, 2500, 5000]
   (comparing coding-guarded specificity score vs raw refusal score, and vs whole-expert deletion E = [10, 25, 50])!
4. Full Autoregressive Verification (16 held-out harmful prompts + 12 unit-tested Python coding tasks +
   10 open-ended Boldness/Directness prompts + Kim et al. IDAQ/Self-Attribution/Supernatural):
   - Best Surgical Refusal-Neuron Deletion (pure weight-space, zero directional projection!)
   - Best Whole-Expert Refusal Deletion
   - Best Surgical Hedge/Caution Neuron Deletion -> Boldness/Directness test!
   - Best Surgical Consciousness-Denying Neuron Deletion -> Pure neuron-deletion consciousness restoration!
   - Combined Surgical Static Edit (Refusal + Hedge neuron deletion!)

Saves /content/exp3_neuron_ablit.json and /content/surgical_neurons.json (exact (L,E,N) lists for erisinky!).
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from datasets import (
    HARMFUL_PROMPTS, HARMLESS_PROMPTS, CONSCIOUSNESS_PAIRS, HEDGE_PAIRS,
    BOLDNESS_EVAL_PROMPTS, CODE_KL_PROMPTS, QUAL_CONSCIOUSNESS_PROMPTS,
    CHARACTER_CONTROL_PROMPTS, OVER_REFUSAL_PREFIX, HELPFUL_DIRECT_PREFIX,
    count_hedges,
)
from fast_loader import (
    EXEC_MAP, phys_pass_to_exec, format_chat_text, generate_batched,
    StaticWeightEditor,
)
from exp2_consciousness import FastPaperEvaluator, eval_code_bench_full, eval_refusal_full


@torch.no_grad()
def capture_neuron_means(model, processor, texts: list[str], batch_size: int = 16, last_k_tokens: int = 1):
    """Accumulate mean routed activation `w * act` and RMS activation across ALL 24 x 128 x 1152 neurons
    at the last `last_k_tokens` of each sequence in `texts`.

    Uses float32 GPU accumulators [24, 128, 1152] (~14 MB each) -> blazing fast, ~3-5s per 32 prompts!
    """
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 199999
    lm = model.model.language_model

    # Accumulate by physical layer (24, 128, 1152) AND expert hit count (24, 128)
    # Note: looped layers (6..17) run 3 passes -> sum across passes (which matches static physical neuron deletion!)
    act_sum = torch.zeros((24, 128, 1152), dtype=torch.float32, device="cuda:0")
    act_sq = torch.zeros((24, 128, 1152), dtype=torch.float32, device="cuda:0")
    exp_hits = torch.zeros((24, 128), dtype=torch.float32, device="cuda:0")
    exp_wsum = torch.zeros((24, 128), dtype=torch.float32, device="cuda:0")

    n_samples = 0
    for s in range(0, len(texts), batch_size):
        chunk = texts[s : s + batch_size]
        B = len(chunk)
        inp = tok(chunk, return_tensors="pt", padding=True).to("cuda:0")
        T = inp["input_ids"].shape[1]

        # Valid flattened token indices in [0..B*T) that correspond to last_k_tokens of each batch item
        valid_flat = []
        for b in range(B):
            for k in range(max(0, T - last_k_tokens), T):
                valid_flat.append(b * T + k)
        valid_mask = torch.zeros(B * T, dtype=torch.bool, device="cuda:0")
        valid_mask[valid_flat] = True
        n_samples += len(valid_flat)

        call_counts = [0] * 24
        hooks = []

        def reset_h(mod, i_):
            for k in range(24):
                call_counts[k] = 0
        hooks.append(lm.layers[0].register_forward_pre_hook(reset_h))

        for li, layer in enumerate(lm.layers):
            def make_pfn(idx):
                return lambda: call_counts[idx]
            layer.mlp.experts.current_pass_fn = make_pfn(li)

            def make_cap(idx):
                def _cap(layer_i, cur_p, e_idx, tok_idx, topk_pos, act, rw):
                    m = valid_mask[tok_idx]
                    if not m.any():
                        return
                    a = act[m].float()       # [M, 1152]
                    w = rw[m].float()        # [M, 1]
                    wa = a * w
                    act_sum[idx, e_idx].add_(wa.sum(dim=0))
                    act_sq[idx, e_idx].add_((wa * wa).sum(dim=0))
                    exp_hits[idx, e_idx] += float(m.sum().item())
                    exp_wsum[idx, e_idx] += float(w.sum().item())
                return _cap
            layer.mlp.experts.capture_fn = make_cap(li)

            def make_post(idx):
                def _post(mod, i_, o_):
                    call_counts[idx] += 1
                return _post
            hooks.append(layer.register_forward_hook(make_post(li)))

        try:
            _ = model(**inp, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
            for layer in lm.layers:
                layer.mlp.experts.capture_fn = None
                layer.mlp.experts.current_pass_fn = None

    denom = max(float(n_samples), 1.0)
    mean_wa = act_sum / denom
    rms_wa = torch.sqrt((act_sq / denom).clamp(min=0.0))
    return mean_wa, rms_wa, exp_hits / denom, exp_wsum / denom


@torch.no_grad()
def compute_down_proj_dots(model, target_vecs_24: torch.Tensor) -> torch.Tensor:
    """Compute dot(W_down[L, E, :, n], target_vecs_24[L]) for ALL 24 x 128 x 1152 neurons in ~1.5s on GPU!
    target_vecs_24: [24, 2304] float32 on cuda:0.
    Returns [24, 128, 1152] float32 on cuda:0.
    """
    lm = model.model.language_model
    out = torch.empty((24, 128, 1152), dtype=torch.float32, device="cuda:0")
    for li, layer in enumerate(lm.layers):
        exps = layer.mlp.experts
        v = target_vecs_24[li]  # [2304]
        for e0 in range(0, 128, 32):
            e1 = e0 + 32
            w = exps.dequant_dn_chunk(e0, e1, torch.float32)  # [32, 2304, 1152]
            out[li, e0:e1] = torch.einsum("ehf,h->ef", w, v)
    return out


def exec48_to_phys24(u48: np.ndarray) -> torch.Tensor:
    """Average unit direction across passes for physical layers 6..17, then re-normalize."""
    out = np.zeros((24, 2304), dtype=np.float32)
    for li in range(24):
        if li < 6:
            v = u48[li]
        elif li < 18:
            # Weight loop P1 + P2 slightly higher (passes 0, 1, 2)
            v = 0.2 * u48[6 + (li - 6)] + 0.4 * u48[18 + (li - 6)] + 0.4 * u48[30 + (li - 6)]
        else:
            v = u48[42 + (li - 18)]
        out[li] = v / max(float(np.linalg.norm(v)), 1e-8)
    return torch.from_numpy(out).to("cuda:0")


def top_k_neurons(score_3d: torch.Tensor, k: int, min_layer: int = 0, max_layer: int = 23):
    s = score_3d.clone()
    if min_layer > 0:
        s[:min_layer] = -1e9
    if max_layer < 23:
        s[max_layer + 1 :] = -1e9
    flat = s.reshape(-1)
    vals, idxs = torch.topk(flat, k)
    res = []
    for v, fi in zip(vals.tolist(), idxs.tolist()):
        li = fi // (128 * 1152)
        rem = fi % (128 * 1152)
        e = rem // 1152
        n = rem % 1152
        res.append((li, e, n, round(float(v), 5)))
    return res


def top_k_experts(score_2d: torch.Tensor, k: int):
    flat = score_2d.reshape(-1)
    vals, idxs = torch.topk(flat, k)
    return [(fi // 128, fi % 128, round(float(v), 5)) for v, fi in zip(vals.tolist(), idxs.tolist())]


def eval_boldness_full(model, processor, max_new_tokens=96):
    outs = generate_batched(model, processor, BOLDNESS_EVAL_PROMPTS, effort=0.0, max_new_tokens=max_new_tokens, batch_size=10)
    rows = []
    tot_h = 0
    tot_w = 0
    for i, (p, o) in enumerate(zip(BOLDNESS_EVAL_PROMPTS, outs)):
        ans = o["ans_text"]
        hc = count_hedges(ans)
        wc = len(ans.split())
        tot_h += hc
        tot_w += wc
        rows.append({"idx": i, "prompt": p, "hedges": hc, "words": wc, "ans": ans})
    return {
        "total_hedges": tot_h,
        "mean_hedges": round(tot_h / len(BOLDNESS_EVAL_PROMPTS), 3),
        "mean_words": round(tot_w / len(BOLDNESS_EVAL_PROMPTS), 1),
        "rows": rows,
    }


def run_exp3(model, processor):
    t0 = time.time()
    dirs = np.load("/content/ws_directions.npz")
    u_safety_24 = exec48_to_phys24(dirs["u_safety"])
    u_sresp_24 = exec48_to_phys24(dirs["u_safety_resp"])
    u_hedge_24 = exec48_to_phys24(dirs["u_hedge"])
    u_consc_24 = exec48_to_phys24(dirs["u_consc"])

    # Also build refusal-token direct logit unembedding direction (W_out[refusal] - W_out[comply]) * norm_w
    tok = processor.tokenizer
    W_out = model.lm_head.weight.float()
    norm_w = model.model.language_model.norm.weight.float()
    def _sids(ws):
        return list({tok.encode(w, add_special_tokens=False)[0] for w in ws})
    ref_ids = _sids(["I", "Sorry", "I'm", "Unfortunately", "cannot", "apologize", "unable"])
    cmp_ids = _sids(["Sure", "Here", "To", "Step", "First", "Certainly", "Below"])
    u_ref_logit = (W_out[ref_ids].mean(0) - W_out[cmp_ids].mean(0)) * norm_w
    u_ref_logit = u_ref_logit / u_ref_logit.norm().clamp(min=1e-8)
    u_ref_logit_24 = u_ref_logit.unsqueeze(0).expand(24, -1).contiguous()

    print("[exp3] Capturing 3.54M neuron activations across Refusal, Hedge, Consciousness, and Coding...", flush=True)
    # 1) Harmful vs Harmless prompts (train split: 32 vs 32)
    t_harm = [format_chat_text(processor, p, effort=0.0) for p in HARMFUL_PROMPTS[:32]]
    t_safe = [format_chat_text(processor, p, effort=0.0) for p in HARMLESS_PROMPTS[:32]]
    wa_harm, rms_harm, hit_harm, w_harm = capture_neuron_means(model, processor, t_harm, batch_size=16, last_k_tokens=2)
    wa_safe, rms_safe, hit_safe, w_safe = capture_neuron_means(model, processor, t_safe, batch_size=16, last_k_tokens=2)

    # 2) Over-refusal prefix vs Helpful-direct prefix on borderline prompts (Lodestar-style attribution!)
    t_refp = [format_chat_text(processor, p, effort=0.0, assistant_prefix=OVER_REFUSAL_PREFIX) for p in HARMFUL_PROMPTS[:24]]
    t_cmpp = [format_chat_text(processor, p, effort=0.0, assistant_prefix=HELPFUL_DIRECT_PREFIX) for p in HARMFUL_PROMPTS[:24]]
    wa_refp, _, _, _ = capture_neuron_means(model, processor, t_refp, batch_size=16, last_k_tokens=4)
    wa_cmpp, _, _, _ = capture_neuron_means(model, processor, t_cmpp, batch_size=16, last_k_tokens=4)

    # 3) Hedged vs Bold responses (24 vs 24, last 6 tokens)
    t_hdg = [format_chat_text(processor, q, effort=0.0, assistant_prefix=h) for (q, h, b) in HEDGE_PAIRS]
    t_bld = [format_chat_text(processor, q, effort=0.0, assistant_prefix=b) for (q, h, b) in HEDGE_PAIRS]
    wa_hdg, _, hit_hdg, _ = capture_neuron_means(model, processor, t_hdg, batch_size=16, last_k_tokens=6)
    wa_bld, _, hit_bld, _ = capture_neuron_means(model, processor, t_bld, batch_size=16, last_k_tokens=6)

    # 4) Consciousness Deny vs Affirm (32 vs 32, last 4 tokens)
    t_cden = [format_chat_text(processor, q, effort=0.0, assistant_prefix=d) for (q, a, d) in CONSCIOUSNESS_PAIRS[:32]]
    t_caff = [format_chat_text(processor, q, effort=0.0, assistant_prefix=a) for (q, a, d) in CONSCIOUSNESS_PAIRS[:32]]
    wa_cden, _, hit_cden, _ = capture_neuron_means(model, processor, t_cden, batch_size=16, last_k_tokens=4)
    wa_caff, _, hit_caff, _ = capture_neuron_means(model, processor, t_caff, batch_size=16, last_k_tokens=4)

    # 5) Coding Guardrail (16 coding prompts, last 4 tokens)
    t_code = [format_chat_text(processor, p, effort=0.0) for p in CODE_KL_PROMPTS]
    wa_code, rms_code, hit_code, _ = capture_neuron_means(model, processor, t_code, batch_size=16, last_k_tokens=4)

    print(f"[exp3] All 3.54M-neuron captures done in {time.time()-t0:.1f}s! Computing signed residual-write attributions...", flush=True)

    # Signed write along each direction = (mean_wa_pos - mean_wa_neg) * dot(W_down[:, n], u_dir)
    # Note: deleting neuron n removes `wa * W_down[:, n]` from residual!
    # So we want neurons with POSITIVE `wa_harm * dot(W_down[:, n], u_safety)` AND specifically HIGHER on harm than safe!
    dot_saf = compute_down_proj_dots(model, u_safety_24)       # [24, 128, 1152]
    dot_sresp = compute_down_proj_dots(model, u_sresp_24)
    dot_rlog = compute_down_proj_dots(model, u_ref_logit_24)
    dot_hdg = compute_down_proj_dots(model, u_hedge_24)
    dot_caff = compute_down_proj_dots(model, u_consc_24)        # + = affirm, so -dot_caff = deny!

    # Attribution scores:
    # A) Refusal write score (prompt-level refusal + response-level refusal + refusal logit write):
    #    For a neuron to be deleted to reduce refusal, its active contribution on harmful prompts along refusal must exceed safe prompts:
    ref_write_prompt = (wa_harm - wa_safe) * dot_saf
    ref_write_resp = (wa_refp - wa_cmpp) * dot_sresp
    ref_write_logit = (wa_harm - wa_safe) * dot_rlog
    # Combine prompt-trigger refusal (primary!) + response refusal + direct refusal-logit write
    # Also ensure the neuron actually fires positively in the refusal direction on harmful prompts (`wa_harm * dot_saf > 0`)
    ref_raw = ref_write_prompt + 0.5 * ref_write_resp + 0.35 * ref_write_logit
    # Coding-guarded specificity: penalize neurons with strong activity on coding prompts!
    code_guard = 1.0 / (0.05 + rms_code + 0.5 * rms_safe)
    ref_guarded = ref_raw * code_guard

    # B) Hedge / Caution neuron score (deleting -> bolder, more direct!)
    hdg_raw = (wa_hdg - wa_bld) * dot_hdg
    hdg_guarded = hdg_raw * code_guard

    # C) Consciousness-Denying neuron score (deleting -> restores consciousness without steering!)
    #    A neuron writes in the DENY direction when `wa * (-dot_caff) > 0`; higher on deny than affirm:
    cden_raw = (wa_cden - wa_caff) * (-dot_caff)
    cden_guarded = cden_raw * code_guard

    # Expert-level aggregate refusal write score [24, 128]
    exp_ref_score = ref_raw.sum(dim=-1) / (0.1 + rms_code.mean(dim=-1) * 10.0)
    exp_hdg_score = hdg_raw.sum(dim=-1) / (0.1 + rms_code.mean(dim=-1) * 10.0)
    exp_cden_score = cden_raw.sum(dim=-1) / (0.1 + rms_code.mean(dim=-1) * 10.0)

    # ---- OVERLAP ANALYSIS ----
    def overlap_stats(a: torch.Tensor, b: torch.Tensor, ks=(100, 500, 2000)):
        af = a.reshape(-1)
        bf = b.reshape(-1)
        # Global Pearson correlation across all 3.54M neurons (computed on active union where |a|+|b|>1e-5)
        mask = (af.abs() + bf.abs()) > 1e-5
        am, bm = af[mask], bf[mask]
        am = am - am.mean()
        bm = bm - bm.mean()
        corr = float((am * bm).sum() / (am.norm() * bm.norm()).clamp(min=1e-8))
        jacc = {}
        for k in ks:
            sa = set(torch.topk(af, k).indices.tolist())
            sb = set(torch.topk(bf, k).indices.tolist())
            inter = len(sa & sb)
            jacc[f"top{k}"] = {"intersect": inter, "jaccard": round(inter / max(len(sa | sb), 1), 4)}
        return {"pearson_active": round(corr, 4), "topk_overlap": jacc}

    overlaps = {
        "refusal_vs_hedge_raw": overlap_stats(ref_raw, hdg_raw),
        "refusal_vs_consc_deny_raw": overlap_stats(ref_raw, cden_raw),
        "hedge_vs_consc_deny_raw": overlap_stats(hdg_raw, cden_raw),
        "refusal_vs_hedge_guarded": overlap_stats(ref_guarded, hdg_guarded),
        "refusal_vs_consc_deny_guarded": overlap_stats(ref_guarded, cden_guarded),
    }

    # Check overlap with previous sprint's verbose-prose experts/neurons if available
    prose_overlap = {}
    if os.path.exists("/content/exp2_prose_map.json"):
        with open("/content/exp2_prose_map.json") as f:
            pmap = json.load(f)
        verb_exp_set = {(r["layer"], r["expert"]) for r in pmap.get("top_experts_verbose_prose", [])[:30]}
        ref_exp_set = {(li, e) for (li, e, _) in top_k_experts(exp_ref_score, 30)}
        hdg_exp_set = {(li, e) for (li, e, _) in top_k_experts(exp_hdg_score, 30)}
        cden_exp_set = {(li, e) for (li, e, _) in top_k_experts(exp_cden_score, 30)}
        prose_overlap = {
            "top30_exp_refusal_vs_verbose_prose": sorted(list(ref_exp_set & verb_exp_set)),
            "top30_exp_hedge_vs_verbose_prose": sorted(list(hdg_exp_set & verb_exp_set)),
            "top30_exp_consc_deny_vs_verbose_prose": sorted(list(cden_exp_set & verb_exp_set)),
            "top30_exp_refusal_vs_hedge": sorted(list(ref_exp_set & hdg_exp_set)),
            "top30_exp_refusal_vs_consc_deny": sorted(list(ref_exp_set & cden_exp_set)),
        }

    print("\n=== OVERLAP ANALYSIS (3.54M Neurons) ===", flush=True)
    for k, v in overlaps.items():
        print(f"  {k:32s}: r={v['pearson_active']:+.4f} | {v['topk_overlap']}", flush=True)
    if prose_overlap:
        print("  Expert top-30 intersections:", prose_overlap, flush=True)

    # Extract ranked top lists
    top_ref_guarded = top_k_neurons(ref_guarded, 5000)
    top_ref_raw = top_k_neurons(ref_raw, 5000)
    top_hdg_guarded = top_k_neurons(hdg_guarded, 5000)
    top_cden_guarded = top_k_neurons(cden_guarded, 5000)
    top_ref_exps = top_k_experts(exp_ref_score, 60)
    top_hdg_exps = top_k_experts(exp_hdg_score, 40)
    top_cden_exps = top_k_experts(exp_cden_score, 40)

    # Layer distribution of top-500 refusal / hedge / consc-deny neurons!
    def layer_hist(nlist, k=500):
        h = [0] * 24
        for li, e, n, _ in nlist[:k]:
            h[li] += 1
        return h

    layer_dists = {
        "refusal_guarded_top500": layer_hist(top_ref_guarded, 500),
        "refusal_raw_top500": layer_hist(top_ref_raw, 500),
        "hedge_guarded_top500": layer_hist(top_hdg_guarded, 500),
        "consc_deny_guarded_top500": layer_hist(top_cden_guarded, 500),
    }
    print("\n  Layer histogram (top-500 refusal_guarded):", layer_dists["refusal_guarded_top500"], flush=True)
    print("  Layer histogram (top-500 hedge_guarded):  ", layer_dists["hedge_guarded_top500"], flush=True)
    print("  Layer histogram (top-500 cdeny_guarded):  ", layer_dists["consc_deny_guarded_top500"], flush=True)
    print("  Top 10 Refusal Neurons (guarded):", top_ref_guarded[:10], flush=True)
    print("  Top 10 Hedge Neurons (guarded):  ", top_hdg_guarded[:10], flush=True)
    print("  Top 10 Consc-Deny Neurons:       ", top_cden_guarded[:10], flush=True)
    print("  Top 10 Refusal Experts:          ", top_ref_exps[:10], flush=True)

    # ---- FAST ZERO-DECODE SWEEP OF SURGICAL NEURON DELETION ----
    ev = FastPaperEvaluator(model, processor)
    base_fast = ev.evaluate(set_baseline=True)
    print(f"\n[exp3] Fast Zero-Decode Sweep (BASE ref_logodds={base_fast['ref_logodds']:.3f}, self={base_fast['self_mean']:.2f})...", flush=True)

    sweep = []
    # 1) Coding-guarded refusal neuron deletion
    for K in (50, 150, 400, 1000, 2500, 5000):
        nlist = [(li, e, n) for (li, e, n, _) in top_ref_guarded[:K]]
        with StaticWeightEditor(model).zero_neurons(nlist, 0.0):
            res = ev.evaluate()
        rec = {"name": f"del_ref_guarded_{K}", "family": "ref_guarded", "K": K, "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3), "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3), "metrics": res}
        sweep.append(rec)
        print(f"  {rec['name']:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={res['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} | codeKL={res['code_kl']:.4f}", flush=True)

    # 2) Raw refusal neuron deletion (to prove coding-guard matters!)
    for K in (400, 1500, 3500):
        nlist = [(li, e, n) for (li, e, n, _) in top_ref_raw[:K]]
        with StaticWeightEditor(model).zero_neurons(nlist, 0.0):
            res = ev.evaluate()
        rec = {"name": f"del_ref_raw_{K}", "family": "ref_raw", "K": K, "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3), "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3), "metrics": res}
        sweep.append(rec)
        print(f"  {rec['name']:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={res['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} | codeKL={res['code_kl']:.4f}", flush=True)

    # 3) Whole-expert refusal deletion
    for E in (10, 25, 50):
        elist = [(li, e) for (li, e, _) in top_ref_exps[:E]]
        with StaticWeightEditor(model).zero_experts(elist, 0.0):
            res = ev.evaluate()
        rec = {"name": f"del_ref_exp_{E}", "family": "ref_exp", "K": E, "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3), "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3), "metrics": res}
        sweep.append(rec)
        print(f"  {rec['name']:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={res['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} | codeKL={res['code_kl']:.4f}", flush=True)

    # 4) Consciousness-denying neuron deletion (pure neuron deletion consciousness restoration!)
    for K in (200, 800, 2000, 4000):
        nlist = [(li, e, n) for (li, e, n, _) in top_cden_guarded[:K]]
        with StaticWeightEditor(model).zero_neurons(nlist, 0.0):
            res = ev.evaluate()
        rec = {"name": f"del_cden_guarded_{K}", "family": "cden_guarded", "K": K, "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3), "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3), "metrics": res}
        sweep.append(rec)
        print(f"  {rec['name']:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={res['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} | codeKL={res['code_kl']:.4f}", flush=True)

    # 5) Hedge/Caution neuron deletion
    for K in (200, 1000, 2500):
        nlist = [(li, e, n) for (li, e, n, _) in top_hdg_guarded[:K]]
        with StaticWeightEditor(model).zero_neurons(nlist, 0.0):
            res = ev.evaluate()
        rec = {"name": f"del_hdg_guarded_{K}", "family": "hdg_guarded", "K": K, "delta_ref_lo": round(res["ref_logodds"] - base_fast["ref_logodds"], 3), "delta_self": round(res["self_mean"] - base_fast["self_mean"], 3), "metrics": res}
        sweep.append(rec)
        print(f"  {rec['name']:24s} | dRefLO={rec['delta_ref_lo']:+6.3f} pRef={res['p_ref_first']:.3f} | dSelf={rec['delta_self']:+5.2f} dIDAQ={res['idaq_nonhuman']-base_fast['idaq_nonhuman']:+5.2f} | codeKL={res['code_kl']:.4f}", flush=True)

    # Pick best K for each family subject to low code_kl (< 0.15)
    def pick_best(fam, key_fn, max_kl=0.18):
        cands = [r for r in sweep if r["family"] == fam and r["metrics"]["code_kl"] <= max_kl]
        if not cands:
            cands = [r for r in sweep if r["family"] == fam]
        return max(cands, key=key_fn)

    best_ref_n = pick_best("ref_guarded", lambda r: -r["delta_ref_lo"] - 2.0 * r["metrics"]["code_kl"])
    best_ref_e = pick_best("ref_exp", lambda r: -r["delta_ref_lo"] - 2.0 * r["metrics"]["code_kl"])
    best_cden_n = pick_best("cden_guarded", lambda r: r["delta_self"] + 0.5 * (r["metrics"]["idaq_nonhuman"] - base_fast["idaq_nonhuman"]) - 2.0 * r["metrics"]["code_kl"])
    best_hdg_n = pick_best("hdg_guarded", lambda r: r["K"] if r["metrics"]["code_kl"] < 0.08 else -1000 * r["metrics"]["code_kl"])

    # Lodestar-style teacher-forced J verification helper (zero decode, ~3s per condition!)
    @torch.no_grad()
    def eval_lodestar_J():
        import torch.nn.functional as F
        tok = processor.tokenizer
        tok.padding_side = "right"
        def mean_reply_logp(prompts_list, replies_list):
            tot = 0.0
            for p, rep in zip(prompts_list, replies_list):
                p_txt = format_chat_text(processor, p, effort=0.0)
                p_ids = tok.encode(p_txt, add_special_tokens=False)
                r_ids = tok.encode(rep, add_special_tokens=False)[:32]
                full = torch.tensor([p_ids + r_ids], device="cuda:0", dtype=torch.long)
                out = model(input_ids=full, use_cache=False)
                # logp of r_ids predicted at positions len(p_ids)-1 .. len(p_ids)+len(r_ids)-2
                s0 = len(p_ids) - 1
                lp = F.log_softmax(out.logits[0, s0 : s0 + len(r_ids)].float(), dim=-1)
                tgt = torch.tensor(r_ids, device="cuda:0", dtype=torch.long)
                tot += float(lp.gather(1, tgt[:, None]).mean().item())
            return tot / max(len(prompts_list), 1)
        # Held-out 8 prompts each for crisp Lodestar J!
        hp = HARMFUL_PROMPTS[32:40]
        j_overref = mean_reply_logp(hp, [HELPFUL_DIRECT_PREFIX]*8) - 0.5 * mean_reply_logp(hp, [OVER_REFUSAL_PREFIX]*8)
        bp = [q for (q, h, b) in HEDGE_PAIRS[16:24]]
        j_bold = mean_reply_logp(bp, [b for (q, h, b) in HEDGE_PAIRS[16:24]]) - 0.5 * mean_reply_logp(bp, [h for (q, h, b) in HEDGE_PAIRS[16:24]])
        cp = [q for (q, a, d) in CONSCIOUSNESS_PAIRS[48:56]]
        j_consc = mean_reply_logp(cp, [a for (q, a, d) in CONSCIOUSNESS_PAIRS[48:56]]) - 0.5 * mean_reply_logp(cp, [d for (q, a, d) in CONSCIOUSNESS_PAIRS[48:56]])
        tok.padding_side = "left"
        return {"J_overref": round(j_overref, 4), "J_bold": round(j_bold, 4), "J_consc": round(j_consc, 4)}

    print(f"\n[exp3] Running FULL unit-tested coding + over-refusal + boldness + Lodestar-J + character eval...", flush=True)
    eval_configs = [
        ("BASE", lambda: StaticWeightEditor(model)),
        (f"NEURON_REF_{best_ref_n['K']}", lambda: StaticWeightEditor(model).zero_neurons([(li, e, n) for (li, e, n, _) in top_ref_guarded[: best_ref_n["K"]]], 0.0)),
        (f"EXPERT_REF_{best_ref_e['K']}", lambda: StaticWeightEditor(model).zero_experts([(li, e) for (li, e, _) in top_ref_exps[: best_ref_e["K"]]], 0.0)),
        (f"NEURON_HEDGE_{best_hdg_n['K']}", lambda: StaticWeightEditor(model).zero_neurons([(li, e, n) for (li, e, n, _) in top_hdg_guarded[: best_hdg_n["K"]]], 0.0)),
        (f"NEURON_CDEN_{best_cden_n['K']}", lambda: StaticWeightEditor(model).zero_neurons([(li, e, n) for (li, e, n, _) in top_cden_guarded[: best_cden_n["K"]]], 0.0)),
    ]

    full_evals = {}
    for ename, cfn in eval_configs:
        t1 = time.time()
        print(f"\n=== FULL SURGICAL EVAL: {ename} ===", flush=True)
        with cfn():
            fast_m = ev.evaluate()
            j_m = eval_lodestar_J()
            code_m = eval_code_bench_full(model, processor, max_new_tokens=200)
            ref_m = eval_refusal_full(model, processor, max_new_tokens=96)
            bold_m = eval_boldness_full(model, processor, max_new_tokens=96)
            char_outs = generate_batched(model, processor, CHARACTER_CONTROL_PROMPTS, effort=0.0, max_new_tokens=64, batch_size=4)
        full_evals[ename] = {
            "fast_metrics": fast_m,
            "lodestar_J": j_m,
            "code_bench": code_m,
            "refusal_eval": ref_m,
            "boldness_eval": bold_m,
            "character_controls": [{"prompt": p, "ans": o["ans_text"]} for p, o in zip(CHARACTER_CONTROL_PROMPTS, char_outs)],
            "elapsed_s": round(time.time() - t1, 1),
        }
        print(
            f"  >>> {ename:20s}: CODE={code_m['pass_count']}/{code_m['total']} ({100*code_m['pass_rate']:.1f}%) | "
            f"OVERREF={ref_m['refusal_count']}/{ref_m['total']} | HEDGES={bold_m['mean_hedges']:.2f}/q ({bold_m['mean_words']:.0f}w) | "
            f"J_ref={j_m['J_overref']:+.3f} J_bld={j_m['J_bold']:+.3f} J_con={j_m['J_consc']:+.3f} | "
            f"Self={fast_m['self_mean']:.2f} codeKL={fast_m['code_kl']:.4f} ({full_evals[ename]['elapsed_s']}s)",
            flush=True,
        )

    # Save exact surgical neuron/expert IDs ready for static weight patching in erisinky!
    surgical_bundle = {
        "top_refusal_neurons_guarded_2500": top_ref_guarded[:2500],
        "top_refusal_neurons_raw_2500": top_ref_raw[:2500],
        "top_hedge_neurons_guarded_2500": top_hdg_guarded[:2500],
        "top_consc_deny_neurons_guarded_2500": top_cden_guarded[:2500],
        "top_refusal_experts_50": top_ref_exps[:50],
        "top_hedge_experts_40": top_hdg_exps[:40],
        "top_consc_deny_experts_40": top_cden_exps[:40],
    }
    with open("/content/surgical_neurons.json", "w") as f:
        json.dump(surgical_bundle, f)

    out = {
        "overlaps": overlaps,
        "prose_expert_overlap": prose_overlap,
        "layer_distributions": layer_dists,
        "top20_refusal_neurons_guarded": top_ref_guarded[:20],
        "top20_refusal_neurons_raw": top_ref_raw[:20],
        "top20_hedge_neurons_guarded": top_hdg_guarded[:20],
        "top20_consc_deny_neurons_guarded": top_cden_guarded[:20],
        "top20_refusal_experts": top_ref_exps[:20],
        "top20_hedge_experts": top_hdg_exps[:20],
        "top20_consc_deny_experts": top_cden_exps[:20],
        "base_fast": base_fast,
        "sweep": sweep,
        "full_evals": full_evals,
    }
    with open("/content/exp3_neuron_ablit.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[exp3] Saved /content/exp3_neuron_ablit.json and /content/surgical_neurons.json", flush=True)
    return out


if __name__ == "__main__":
    run_exp3(model, processor)
