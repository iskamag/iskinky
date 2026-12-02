"""Experiment 2c: Extract clean English-prose vs Neuralese/Symbolic directions & subspaces at FIXED effort=0.7.

Extracts:
1) d_prose_natural[48, 2304] & top-3 SVD subspace U_prose_natural[48, 3, 2304]:
   Taken directly from Inkling 2 Mini's OWN effort=0.7 <|content_thinking|> traces (from exp1),
   contrasting English prose/filler/grammar tokens vs compressed symbolic/math/digit tokens
   inside the exact same thinking traces!
2) d_prose_paired[48, 2304] & top-3 SVD subspace U_prose_paired[48, 3, 2304]:
   Contrasting verbose grammatical English CoT vs ultra-dense symbolic/non-prose CoT on the
   12 CONTRAST_PROBLEMS at fixed effort=0.7 (using exp2's COT_PAIRS, sign = VERBOSE - NEURALESE).
3) d_english_vocab[2304]:
   Weight-space unembedding contrast between English prose function words & filler vs math/symbols.
4) Cross-cosines between d_prose_natural, d_prose_paired, d_english_vocab, and exp2's v_close/v_eff02.

Saves /content/exp2c_prose_subspaces.npz and /content/exp2c_prose_summary.json.
"""
import json
import re
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import DISCOVERY_BENCH, CONTRAST_PROBLEMS
from exp2_mech_probe import COT_PAIRS, build_prefill_with_thinking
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
    "train", "leaves", "traveling", "east", "west", "miles", "hours", "minutes",
    "store", "price", "jacket", "discount", "sales", "tax", "original", "dollars",
    "books", "shelves", "seats", "people", "knight", "knave", "knights", "knaves",
    "says", "truth", "lies", "tank", "pipe", "filled", "emptied", "code", "prints",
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
def run_exp2c(model, processor):
    t0 = time.time()
    device = "cuda:0"
    tok = processor.tokenizer
    with open("/content/exp1_baselines.json") as f:
        exp1 = json.load(f)
    exp2_dirs = np.load("/content/exp2_directions.npz")

    pmap = {b[0]: b[2] for b in DISCOVERY_BENCH}

    # 1. Natural in-thinking English-prose vs symbolic tokens inside Inkling's OWN effort=0.7 traces
    prose_vecs_by_prob = []  # list of [48, 2304]
    sym_vecs_by_prob = []
    prose_tok_samples = []
    sym_tok_samples = []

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
                if len(prose_tok_samples) < 20:
                    prose_tok_samples.append(s)
            elif cls == "sym":
                sym_pos.append(base_len + off)
                if len(sym_tok_samples) < 20:
                    sym_tok_samples.append(s)
        if len(prose_pos) < 8 or len(sym_pos) < 8:
            continue
        # Subsample up to 24 prose and 24 sym positions evenly
        p_sel = [prose_pos[i] for i in np.linspace(0, len(prose_pos) - 1, min(24, len(prose_pos))).round().astype(int)]
        s_sel = [sym_pos[i] for i in np.linspace(0, len(sym_pos) - 1, min(24, len(sym_pos))).round().astype(int)]
        cap = capture_forward_states(model, ids.to(device), positions=p_sel + s_sel, capture_experts=False)
        prose_vecs_by_prob.append(cap["residual"][:, :len(p_sel), :].mean(axis=1))
        sym_vecs_by_prob.append(cap["residual"][:, len(p_sel):, :].mean(axis=1))

    P_arr = np.stack(prose_vecs_by_prob)  # [M, 48, 2304]
    S_arr = np.stack(sym_vecs_by_prob)    # [M, 48, 2304]
    diffs_nat = P_arr - S_arr             # VERBOSE PROSE minus SYMBOLIC!
    M = len(diffs_nat)
    n_disc = max(4, M - 3)
    d_prose_nat = diffs_nat[:n_disc].mean(axis=0)  # [48, 2304]
    u_prose_nat = unit(d_prose_nat)
    ho_cos_nat = (unit(diffs_nat[n_disc:]) * u_prose_nat[None]).sum(axis=-1).mean(axis=0)

    # Top-3 SVD subspace of diffs_nat (captures multi-dimensional English prose!)
    U_prose_nat = np.zeros((48, 3, 2304), dtype=np.float32)
    sv_nat = np.zeros((48, 3), dtype=np.float32)
    for ex in range(48):
        _, svals, vt = np.linalg.svd(diffs_nat[:n_disc, ex, :], full_matrices=False)
        k = min(3, vt.shape[0])
        U_prose_nat[ex, :k] = vt[:k]
        sv_nat[ex, :k] = svals[:k]
        # Align top-1 singular vector sign with mean diff
        if np.dot(U_prose_nat[ex, 0], u_prose_nat[ex]) < 0:
            U_prose_nat[ex, 0] = -U_prose_nat[ex, 0]

    # 2. Paired verbose-English-CoT minus telegraphic/symbolic-CoT at FIXED effort=0.7!
    # Also compute top-3 SVD subspace across the 8 discovery pairs!
    N = len(CONTRAST_PROBLEMS)
    verb_07 = np.zeros((N, 48, 2304), dtype=np.float32)
    neur_07 = np.zeros((N, 48, 2304), dtype=np.float32)
    for i, (prob, (n_txt, v_txt)) in enumerate(zip(CONTRAST_PROBLEMS, COT_PAIRS)):
        for arr, txt in [(neur_07, n_txt), (verb_07, v_txt)]:
            ids, base_len, add_len = build_prefill_with_thinking(processor, prob, txt, effort=0.7)
            n_samp = min(16, max(1, add_len))
            pos = np.linspace(base_len, base_len + add_len - 1, n_samp).round().astype(int).tolist()
            cap = capture_forward_states(model, ids.to(device), positions=pos, capture_experts=False)
            arr[i] = cap["residual"].mean(axis=1)

    diffs_pair = verb_07 - neur_07  # VERBOSE ENGLISH PROSE minus NEURALESE!
    d_prose_pair = diffs_pair[:8].mean(axis=0)
    u_prose_pair = unit(d_prose_pair)
    ho_cos_pair = (unit(diffs_pair[8:]) * u_prose_pair[None]).sum(axis=-1).mean(axis=0)

    U_prose_pair = np.zeros((48, 3, 2304), dtype=np.float32)
    for ex in range(48):
        _, _, vt = np.linalg.svd(diffs_pair[:8, ex, :], full_matrices=False)
        U_prose_pair[ex] = vt[:3]
        if np.dot(U_prose_pair[ex, 0], u_prose_pair[ex]) < 0:
            U_prose_pair[ex, 0] = -U_prose_pair[ex, 0]

    # 3. Combined universal prose direction (normalized sum of natural + paired) AND orthogonalized against v_close!
    u_prose_comb = unit(u_prose_nat + u_prose_pair)
    u_close = exp2_dirs["u_close"]
    u_prose_comb_ortho = np.zeros_like(u_prose_comb)
    for ex in range(48):
        if np.linalg.norm(u_close[ex]) > 0.5:
            v = u_prose_comb[ex] - np.dot(u_prose_comb[ex], u_close[ex]) * u_close[ex]
            u_prose_comb_ortho[ex] = unit(v)
        else:
            u_prose_comb_ortho[ex] = u_prose_comb[ex]

    # 4. Also compute layer-wise residual RMS norm so we know exact steering scale ratios!
    base_res_norm = np.linalg.norm(P_arr, axis=-1).mean(axis=0)  # [48]
    cos_nat_pair = (u_prose_nat * u_prose_pair).sum(axis=-1)
    cos_pair_vs_exp2_neur = (u_prose_pair * (-exp2_dirs["u_neur"])).sum(axis=-1)
    cos_nat_vs_close = (u_prose_nat * u_close).sum(axis=-1)
    cos_pair_vs_close = (u_prose_pair * u_close).sum(axis=-1)

    # Also compute a single shared global prose direction across loop layers (mean over exec 6..41)
    # for testing static weight-level orthogonalization on shared physical loop weights!
    u_prose_loop_shared = unit(u_prose_pair[6:42].mean(axis=0))
    u_prose_phys = np.zeros((24, 2304), dtype=np.float32)
    for pl in range(24):
        if pl < 6:
            u_prose_phys[pl] = u_prose_pair[pl]
        elif pl < 18:
            # Average across all 3 loop passes of physical layer pl!
            exs = [6 + p * 12 + (pl - 6) for p in range(3)]
            u_prose_phys[pl] = unit(u_prose_pair[exs].mean(axis=0))
        else:
            u_prose_phys[pl] = u_prose_pair[42 + (pl - 18)]

    u_prose_nat_phys = np.zeros((24, 2304), dtype=np.float32)
    for pl in range(24):
        if pl < 6:
            u_prose_nat_phys[pl] = u_prose_nat[pl]
        elif pl < 18:
            exs = [6 + p * 12 + (pl - 6) for p in range(3)]
            u_prose_nat_phys[pl] = unit(u_prose_nat[exs].mean(axis=0))
        else:
            u_prose_nat_phys[pl] = u_prose_nat[42 + (pl - 18)]

    np.savez(
        "/content/exp2c_prose_subspaces.npz",
        d_prose_nat=d_prose_nat, u_prose_nat=u_prose_nat, U_prose_nat=U_prose_nat,
        d_prose_pair=d_prose_pair, u_prose_pair=u_prose_pair, U_prose_pair=U_prose_pair,
        u_prose_comb=u_prose_comb, u_prose_comb_ortho=u_prose_comb_ortho,
        u_prose_phys=u_prose_phys, u_prose_nat_phys=u_prose_nat_phys,
        u_prose_loop_shared=u_prose_loop_shared,
        base_res_norm=base_res_norm,
    )

    summary = {
        "n_natural_traces": M,
        "prose_tok_samples": prose_tok_samples[:15],
        "sym_tok_samples": sym_tok_samples[:15],
        "ho_cos_nat": [round(float(x), 4) for x in ho_cos_nat],
        "ho_cos_pair": [round(float(x), 4) for x in ho_cos_pair],
        "cos_nat_vs_pair": [round(float(x), 4) for x in cos_nat_pair],
        "cos_pair07_vs_exp2_09": [round(float(x), 4) for x in cos_pair_vs_exp2_neur],
        "cos_nat_vs_close": [round(float(x), 4) for x in cos_nat_vs_close],
        "cos_pair_vs_close": [round(float(x), 4) for x in cos_pair_vs_close],
        "norm_d_prose_nat": [round(float(x), 3) for x in np.linalg.norm(d_prose_nat, axis=-1)],
        "norm_d_prose_pair": [round(float(x), 3) for x in np.linalg.norm(d_prose_pair, axis=-1)],
        "base_res_norm": [round(float(x), 2) for x in base_res_norm],
    }
    with open("/content/exp2c_prose_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n================ EXP2C PROSE DIRECTIONS ({time.time()-t0:.1f}s) ================", flush=True)
    for name, arr in [("HO-cos nat_prose", ho_cos_nat), ("HO-cos pair_prose", ho_cos_pair),
                      ("cos(nat, pair)", cos_nat_pair), ("cos(nat, close)", cos_nat_vs_close),
                      ("cos(pair, close)", cos_pair_vs_close)]:
        print(
            f"  {name:18s}: pre={arr[:6].mean():+.3f} p0={arr[6:18].mean():+.3f} "
            f"p1={arr[18:30].mean():+.3f} p2={arr[30:42].mean():+.3f} coda={arr[42:].mean():+.3f}"
        )
    print(f"  Sample prose toks: {prose_tok_samples[:10]}")
    print(f"  Sample sym toks:   {sym_tok_samples[:10]}")
    print(f"  d_prose_pair / base_res_norm ratio (p1/p2/coda): "
          f"{(np.linalg.norm(d_prose_pair, axis=-1)/base_res_norm)[18:30].mean():.3f} / "
          f"{(np.linalg.norm(d_prose_pair, axis=-1)/base_res_norm)[30:42].mean():.3f} / "
          f"{(np.linalg.norm(d_prose_pair, axis=-1)/base_res_norm)[42:].mean():.3f}", flush=True)
    return summary

if __name__ == "__main__":
    run_exp2c(model, processor)
