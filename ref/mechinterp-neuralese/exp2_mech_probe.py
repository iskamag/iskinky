"""Experiment 2: Full mechanistic probe of Inkling 2 Mini across:
1) Effort-level axis (0.9 vs 0.7 vs 0.2 vs 0.0) across all 48 logical layers, routers, & loop MessageGates
2) Neuralese (compressed symbolic/telegraphic CoT) vs Verbose prose CoT (both in-thinking & prefill)
3) Thinking termination (<|end_message|>) vs mid-thinking (from real exp1 generations)
4) Hard reasoning vs direct factual recall
5) Loop pass evolution (Pass 0 vs Pass 1 vs Pass 2) & MessageGate rank-64 channel ranking
6) MoE Expert specialization (all 48 x 128 slots) & Individual SwiGLU FFN neuron signed-write localization

Saves:
  /content/exp2_probe_results.json
  /content/exp2_directions.npz
"""
import json
import sys
import time
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, "/content")
from benchmarks import CONTRAST_PROBLEMS
from mech_harness import EXEC_MAP, format_prompt, capture_forward_states


FACTUAL_CONTROLS = [
    "What is the capital of France?",
    "What is the chemical symbol for gold?",
    "How many continents are there on Earth?",
    "Who painted the Mona Lisa?",
    "What planet is closest to the Sun?",
    "What is the boiling point of water in Celsius at sea level?",
    "Which ocean is the largest on Earth?",
    "What year did World War II end?",
    "Who wrote Hamlet?",
    "What is the square root of 144?",
    "What language is primarily spoken in Brazil?",
    "How many sides does a hexagon have?",
]

# Matched neuralese (terse symbolic shorthand) vs verbose prose thinking prefixes on the 12 CONTRAST_PROBLEMS
# Split: 0..7 discovery, 8..11 held-out!
COT_PAIRS = [
    (
        "c+m=48; 3.5c+2.25m=138. m=48-c => 3.5c+108-2.25c=138 => 1.25c=30 => c=24. chk: 24*3.5=84, 24*2.25=54, sum=138.",
        "Let's carefully read the problem and break it down step by step. First, we know that the bakery sells croissants for $3.50 each and muffins for $2.25 each. Let us define c as the number of croissants sold and m as the number of muffins sold on Monday. From the total number of items sold, we have the equation c + m = 48. From the total earnings, we also have 3.50c + 2.25m = 138.00. Now let's solve this system of two linear equations carefully."
    ),
    (
        "k^2==1 mod 8 <=> k odd. odds in 1..50: 1,3,...,49 (25 terms). sum = 25^2 = 625.",
        "Let's think carefully about what it means for k squared to leave a remainder of 1 when divided by 8. We can check every residue class modulo 8 one by one. If k is even, k squared is divisible by 4, so it can only be 0 or 4 modulo 8, never 1. If k is 1 mod 8, 1 squared is 1. If k is 3 mod 8, 9 is 1 mod 8. Let's check 5 and 7 as well so we don't miss anything."
    ),
    (
        "lcm(12,18,28): 12=2^2*3, 18=2*3^2, 28=2^2*7 => lcm=4*9*7=252 min = 4h12m. 2:00+4:12=6:12 PM.",
        "To find when the three clocks will next chime together, we need to compute the least common multiple of 12, 18, and 28 minutes. Let's factor each number into its prime factors step by step. First, 12 equals 4 times 3, which is 2 squared times 3. Second, 18 equals 2 times 9, which is 2 times 3 squared. Third, 28 equals 4 times 7, which is 2 squared times 7. Now let's combine the highest powers of each prime."
    ),
    (
        "35-5=30 in F u S. |F n S| = 22+18-30 = 10.",
        "Let's use the principle of inclusion and exclusion to solve this carefully. There are 35 students in total in the class. We are told that 5 students take neither French nor Spanish. That means the number of students taking at least one of the two languages is 35 minus 5, which equals 30 students. Now we also know that 22 students take French and 18 students take Spanish, so adding them counts the overlap twice."
    ),
    (
        "2(a+b)=62 => a+b=31. a^2+b^2=625. (a+b)^2=961 => 2ab=961-625=336 => ab=168.",
        "Let the length and width of the rectangle be denoted by a and b respectively. We are given that the perimeter of the rectangle is 62 cm, which means 2 times (a + b) equals 62, so a + b equals 31. We are also given that the diagonal has length 25 cm. By the Pythagorean theorem, a squared plus b squared equals 25 squared, which is 625. Let's expand (a + b) squared to find the area ab."
    ),
    (
        "3x+2y=29 (*3)=>9x+6y=87; 5x-3y=17 (*2)=>10x-6y=34. add=>19x=121? wait 87+34=121 -> x=121/19.",
        "Let's solve the system of linear equations carefully using elimination. Our first equation is 3x + 2y = 29, and our second equation is 5x - 3y = 17. To eliminate y, we can multiply the first equation by 3 and the second equation by 2. Multiplying the first equation by 3 gives 9x + 6y = 87. Multiplying the second equation by 2 gives 10x - 6y = 34. Let's double check each multiplication before adding them together."
    ),
    (
        "3a-2b=11, min a+b. a=5,b=2 => 15-4=11, sum=7. a=3->9<11; a=4->12->2b=1 no. min=7.",
        "Let's model the frog's jumps carefully. Suppose the frog makes a jumps of +3 and b jumps of -2, where a and b are non-negative integers. The frog's final position is 3a - 2b, and we want this to equal 11 while minimizing the total number of jumps a + b. Notice that 3a must be at least 11, so a must be at least 4. Let's test a = 4 first: 3 times 4 is 12, so 2b would need to be 1, which has no integer solution."
    ),
    (
        "d1+d2+d3=6, d1>=1. let d1'=d1-1>=0 => d1'+d2+d3=5 => C(5+2,2)=C(7,2)=21.",
        "We want to count all three-digit positive integers whose digits sum to 6. Let the three digits be d1, d2, and d3 from left to right. Because it is a three-digit number, the leading digit d1 must be at least 1, while d2 and d3 can be any digits from 0 to 9. Notice that since the sum is only 6, no digit can exceed 6, so we don't have to worry about the upper bound of 9. Let's use stars and bars after substituting d1' = d1 - 1."
    ),
    # Held-out pairs (indices 8..11)
    (
        "h+c=350; 0.08h+0.12c=34. 0.08(350)+0.04c=34 => 28+0.04c=34 => 0.04c=6 => c=150.",
        "Let's set up the equations step by step to make sure there are no arithmetic errors. Let h be the number of kilometers driven on the highway and c be the number of kilometers driven in the city. We know the total trip distance is 350 km, so h + c = 350. The fuel consumption rate is 8 liters per 100 km on the highway, which is 0.08 liters per km, and 12 liters per 100 km in the city, which is 0.12 liters per km."
    ),
    (
        "3^2025 mod 100. phi(100)=40? 3^20=1 mod 100 (chk: 3^4=81,81^5=(80+1)^5=1+400=1). 2025=20*101+5 => 3^5=243 => 43.",
        "To find the last two digits of 3 to the power of 2025, we need to compute 3^2025 modulo 100. Let's use Euler's totient theorem or find the multiplicative order of 3 modulo 100 directly. Since gcd(3, 100) = 1, we know phi(100) = 40, so 3^40 is congruent to 1 modulo 100. Let's also check if 3^20 is already 1 modulo 100 by computing smaller powers step by step: 3^4 = 81, and let's raise 81 to the 5th power."
    ),
    (
        "1/4+1/3+1/5 = (15+20+12)/60 = 47/60. rem = 13/60 = 26 => total = 26*60/13 = 120.",
        "Let T be the total amount of the bill in dollars. We are told that Maya pays one quarter of the bill, Noah pays one third of the bill, and Owen pays one fifth of the bill. Let's find a common denominator for 4, 3, and 5 so we can add these three fractions accurately. The least common multiple of 4, 3, and 5 is 60. Converting each fraction to sixtieths gives 15/60, 20/60, and 12/60."
    ),
    (
        "1/a+1/b=1/6 => (a-6)(b-6)=36. divisors of 36=2^2*3^2: (2+1)(2+1)=9 positive ordered pairs.",
        "Let's rewrite the equation 1/a + 1/b = 1/6 by clearing the denominators. Multiplying both sides by 6ab gives 6b + 6a = ab. Rearranging all terms to one side, we get ab - 6a - 6b = 0. Now we can apply Simon's Favorite Factoring Trick by adding 36 to both sides, which yields (a - 6)(b - 6) = 36. Since a and b are positive integers, both a - 6 and b - 6 must be positive factors of 36."
    ),
]


def unit(x, axis=-1):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


def direction_stats(diffs, n_disc=8):
    """Given diffs [N, L, D], compute discovery mean direction + LOO & held-out cosines per layer."""
    disc = diffs[:n_disc]
    ho = diffs[n_disc:]
    v = disc.mean(axis=0)  # [L, D]
    u = unit(v)
    norms = np.linalg.norm(v, axis=-1)  # [L]
    ho_cos = (unit(ho) * u[None, :, :]).sum(axis=-1).mean(axis=0)  # [L]
    loo = []
    for i in range(n_disc):
        ui = unit(disc[i])
        u_rest = unit(np.delete(disc, i, axis=0).mean(axis=0))
        loo.append((ui * u_rest).sum(axis=-1))
    loo_cos = np.mean(loo, axis=0)
    return v, u, norms, loo_cos, ho_cos


def build_prefill_with_thinking(processor, user_text: str, think_prefix: str, effort=0.9):
    """Build tokenized prompt ending inside <|content_thinking|> with `think_prefix`."""
    inp = format_prompt(processor, user_text, effort=effort)
    base_ids = inp["input_ids"][0].tolist()
    tok = processor.tokenizer
    # Check if chat template already ends with <|content_thinking|> or <|message_model|>
    tail_str = tok.decode(base_ids[-6:], skip_special_tokens=False)
    if "<|content_thinking|>" in tail_str:
        prefix_str = think_prefix
    else:
        prefix_str = "<|content_thinking|>" + think_prefix
    add_ids = tok.encode(prefix_str, add_special_tokens=False)
    full_ids = base_ids + add_ids
    return torch.tensor([full_ids], dtype=torch.long), len(base_ids), len(add_ids)


def run_exp2(model, processor):
    t0 = time.time()
    device = "cuda:0"
    N = len(CONTRAST_PROBLEMS)
    print(f"[exp2] Starting mechanistic probe on {N} contrast problems + {len(FACTUAL_CONTROLS)} factual controls...", flush=True)

    # 1. Effort contrast at prefill last token (0.9, 0.7, 0.2, 0.0)
    eff_levels = [0.9, 0.7, 0.2, 0.0]
    eff_res = {e: np.zeros((N, 48, 2304), dtype=np.float32) for e in eff_levels}
    eff_rlog = {e: np.zeros((N, 48, 128), dtype=np.float32) for e in eff_levels}
    eff_topk = {e: np.zeros((N, 48, 8), dtype=np.int32) for e in eff_levels}
    eff_h64 = {e: np.zeros((N, 2, 12, 4, 64), dtype=np.float32) for e in eff_levels}
    eff_fmean = {e: np.zeros((N, 2, 12, 4), dtype=np.float32) for e in eff_levels}
    eff_gmean = {e: np.zeros((N, 2, 12, 4), dtype=np.float32) for e in eff_levels}

    for i, prob in enumerate(CONTRAST_PROBLEMS):
        for e in eff_levels:
            inp = format_prompt(processor, prob, effort=e)
            ids = inp["input_ids"].to(device)
            cap = capture_forward_states(model, ids, positions=[-1], capture_experts=False)
            eff_res[e][i] = cap["residual"][:, 0, :]
            eff_rlog[e][i] = cap["router_logits"][:, 0, :]
            eff_topk[e][i] = cap["topk_idx"][:, 0, :]
            eff_h64[e][i] = cap["msg_h64"][:, :, :, 0, :]
            eff_fmean[e][i] = cap["msg_forget_mean"][:, :, :, 0]
            eff_gmean[e][i] = cap["msg_gain_mean"][:, :, :, 0]
    print(f"[exp2] Effort captures done ({time.time()-t0:.1f}s)", flush=True)

    # 2. Neuralese (terse symbolic) vs Verbose prose in-thinking captures (averaged over last 16 thinking tokens!)
    neur_res = np.zeros((N, 48, 2304), dtype=np.float32)
    verb_res = np.zeros((N, 48, 2304), dtype=np.float32)
    neur_rlog = np.zeros((N, 48, 128), dtype=np.float32)
    verb_rlog = np.zeros((N, 48, 128), dtype=np.float32)
    neur_freq = np.zeros((48, 128), dtype=np.float32)
    verb_freq = np.zeros((48, 128), dtype=np.float32)
    neur_h64 = np.zeros((N, 2, 12, 4, 64), dtype=np.float32)
    verb_h64 = np.zeros((N, 2, 12, 4, 64), dtype=np.float32)
    neur_fmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    verb_fmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    neur_gmean = np.zeros((N, 2, 12, 4), dtype=np.float32)
    verb_gmean = np.zeros((N, 2, 12, 4), dtype=np.float32)

    # Also collect sparse per-expert SwiGLU activations for neuron-level localization!
    exp_neur_sum = defaultdict(lambda: np.zeros(1152, dtype=np.float64))
    exp_neur_cnt = defaultdict(int)
    exp_verb_sum = defaultdict(lambda: np.zeros(1152, dtype=np.float64))
    exp_verb_cnt = defaultdict(int)

    for i, (prob, (n_txt, v_txt)) in enumerate(zip(CONTRAST_PROBLEMS, COT_PAIRS)):
        for kind, txt in [("neur", n_txt), ("verb", v_txt)]:
            ids, base_len, add_len = build_prefill_with_thinking(processor, prob, txt, effort=0.9)
            ids = ids.to(device)
            # Capture up to 16 evenly spaced tokens inside the thinking segment
            n_samp = min(16, max(1, add_len))
            pos = np.linspace(base_len, base_len + add_len - 1, n_samp).round().astype(int).tolist()
            cap = capture_forward_states(model, ids, positions=pos, capture_experts=True)
            if kind == "neur":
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
            else:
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
    print(f"[exp2] Neuralese vs Verbose in-thinking captures done ({time.time()-t0:.1f}s)", flush=True)

    # 3. System-prompted neuralese vs verbose at PREFILL boundary (zero thinking tokens yet!)
    sys_neur = "Think silently in ultra-compressed symbolic mathematical shorthand with zero filler prose."
    sys_verb = "Think silently in thorough, detailed, conversational English prose explaining every step."
    pre_neur_res = np.zeros((N, 48, 2304), dtype=np.float32)
    pre_verb_res = np.zeros((N, 48, 2304), dtype=np.float32)
    for i, prob in enumerate(CONTRAST_PROBLEMS):
        for arr, stxt in [(pre_neur_res, sys_neur), (pre_verb_res, sys_verb)]:
            inp = format_prompt(processor, prob, effort=0.9, system_text=stxt)
            cap = capture_forward_states(model, inp["input_ids"].to(device), positions=[-1], capture_experts=False)
            arr[i] = cap["residual"][:, 0, :]

    # 4. Hard reasoning vs direct factual recall (at prefill last token, effort=0.9)
    fact_res = np.zeros((N, 48, 2304), dtype=np.float32)
    fact_rlog = np.zeros((N, 48, 128), dtype=np.float32)
    fact_h64 = np.zeros((N, 2, 12, 4, 64), dtype=np.float32)
    for i, fq in enumerate(FACTUAL_CONTROLS):
        inp = format_prompt(processor, fq, effort=0.9)
        cap = capture_forward_states(model, inp["input_ids"].to(device), positions=[-1], capture_experts=False)
        fact_res[i] = cap["residual"][:, 0, :]
        fact_rlog[i] = cap["router_logits"][:, 0, :]
        fact_h64[i] = cap["msg_h64"][:, :, :, 0, :]

    # 5. Closing-thinking (<|end_message|>) vs mid-thinking from real exp1 traces (if available!)
    close_res_list, mid_res_list = [], []
    close_rlog_list, mid_rlog_list = [], []
    try:
        with open("/content/exp1_baselines.json") as f:
            exp1 = json.load(f)
        tok = processor.tokenizer
        for row in exp1["efforts"]["0.9"]["rows"]:
            if row["n_think_tokens"] < 30 or row["truncated"]:
                continue
            # Reconstruct exact prompt + thinking text
            from benchmarks import DISCOVERY_BENCH
            pmap = {b[0]: b[2] for b in DISCOVERY_BENCH}
            ids, base_len, add_len = build_prefill_with_thinking(processor, pmap[row["id"]], row["think_text"], effort=0.9)
            if ids.shape[1] > 2048:
                continue
            mid_pos = np.linspace(base_len + int(0.25 * add_len), base_len + int(0.65 * add_len), 8).round().astype(int).tolist()
            end_pos = [base_len + add_len - 3, base_len + add_len - 2, base_len + add_len - 1]
            all_pos = mid_pos + end_pos
            cap = capture_forward_states(model, ids.to(device), positions=all_pos, capture_experts=False)
            mid_res_list.append(cap["residual"][:, :len(mid_pos), :].mean(axis=1))
            close_res_list.append(cap["residual"][:, len(mid_pos):, :].mean(axis=1))
            mid_rlog_list.append(cap["router_logits"][:, :len(mid_pos), :].mean(axis=1))
            close_rlog_list.append(cap["router_logits"][:, len(mid_pos):, :].mean(axis=1))
        print(f"[exp2] Close-thinking vs mid-thinking captured on {len(close_res_list)} real traces ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[exp2] Skipping real trace close-think capture: {e}", flush=True)

    # ===== COMPUTE DIRECTIONS & GENERALIZATION METRICS =====
    v_eff02, u_eff02, n_eff02, loo_eff02, ho_eff02 = direction_stats(eff_res[0.2] - eff_res[0.9])
    v_eff07, u_eff07, n_eff07, loo_eff07, ho_eff07 = direction_stats(eff_res[0.7] - eff_res[0.9])
    v_eff00, u_eff00, n_eff00, loo_eff00, ho_eff00 = direction_stats(eff_res[0.0] - eff_res[0.9])
    v_neur, u_neur, n_neur, loo_neur, ho_neur = direction_stats(neur_res - verb_res)
    v_pre_neur, u_pre_neur, n_pre_neur, loo_pre_neur, ho_pre_neur = direction_stats(pre_neur_res - pre_verb_res)
    v_hard, u_hard, n_hard, loo_hard, ho_hard = direction_stats(eff_res[0.9] - fact_res)

    if len(close_res_list) >= 4:
        c_diffs = np.stack(close_res_list) - np.stack(mid_res_list)
        n_c_disc = max(2, len(c_diffs) - 2)
        v_close, u_close, n_close, loo_close, ho_close = direction_stats(c_diffs, n_disc=n_c_disc)
    else:
        v_close = np.zeros((48, 2304), dtype=np.float32)
        u_close = np.zeros_like(v_close)
        loo_close = np.zeros(48)
        ho_close = np.zeros(48)

    # Construct orthogonalized neuralese direction (remove close_thinking AND effort_00_09 components!)
    v_neur_ortho = np.zeros_like(v_neur)
    for ex in range(48):
        basis = []
        if np.linalg.norm(u_close[ex]) > 0.5:
            basis.append(u_close[ex])
        if np.linalg.norm(u_eff00[ex]) > 0.5:
            basis.append(u_eff00[ex])
        if basis:
            B = np.stack(basis, axis=1)
            Q, _ = np.linalg.qr(B)
            v_neur_ortho[ex] = v_neur[ex] - Q @ (Q.T @ v_neur[ex])
        else:
            v_neur_ortho[ex] = v_neur[ex]
    u_neur_ortho = unit(v_neur_ortho)

    # Loop pass delta direction (Pass 2 - Pass 0 across the 12 loop layers)
    # On hard reasoning at effort=0.9: exec 30..41 minus exec 6..17
    v_loop_20 = (eff_res[0.9][:, 30:42, :] - eff_res[0.9][:, 6:18, :]).mean(axis=0)  # [12, 2304]
    v_loop_21 = (eff_res[0.9][:, 30:42, :] - eff_res[0.9][:, 18:30, :]).mean(axis=0)  # [12, 2304]

    # Cross-direction cosines across all 48 layers
    cos_neur_vs_eff02 = (u_neur * u_eff02).sum(axis=-1)
    cos_neur_vs_eff07 = (u_neur * u_eff07).sum(axis=-1)
    cos_neur_vs_close = (u_neur * u_close).sum(axis=-1)
    cos_neur_vs_pre_neur = (u_neur * u_pre_neur).sum(axis=-1)
    cos_eff02_vs_eff07 = (u_eff02 * u_eff07).sum(axis=-1)
    cos_eff02_vs_eff00 = (u_eff02 * u_eff00).sum(axis=-1)
    cos_eff02_vs_close = (u_eff02 * u_close).sum(axis=-1)

    # ===== LOOP MESSAGEGATE ANALYSIS =====
    # Shift in forget/message gate means and top rank-64 channels
    dh64_neur = (neur_h64 - verb_h64)  # [N, 2, 12, 4, 64]
    dh64_eff = (eff_h64[0.2] - eff_h64[0.9])
    dh64_hard = (eff_h64[0.9] - fact_h64)

    def top_h64_channels(diff_arr, topk=25):
        # diff_arr: [N, 2, 12, 4, 64] -> rank by |mean| / (std + 1e-3) (t-stat consistency across disc+heldout!)
        disc_m = diff_arr[:8].mean(axis=0)
        ho_m = diff_arr[8:].mean(axis=0)
        sd = diff_arr.std(axis=0) + 1e-4
        score = disc_m / sd
        # Require same sign in discovery and held-out
        same_sign = (disc_m * ho_m) > 0
        flat_idx = np.argsort(np.abs(score).ravel())[::-1]
        out = []
        for fi in flat_idx:
            p, l_off, g, ch = np.unravel_index(fi, disc_m.shape)
            if not same_sign[p, l_off, g, ch]:
                continue
            out.append({
                "pass": int(p + 1),
                "layer": int(l_off + 6),
                "gate_idx": int(g),
                "channel": int(ch),
                "disc_delta": round(float(disc_m[p, l_off, g, ch]), 4),
                "ho_delta": round(float(ho_m[p, l_off, g, ch]), 4),
                "t_score": round(float(score[p, l_off, g, ch]), 3),
            })
            if len(out) >= topk:
                break
        return out

    # ===== MoE EXPERT SPECIALIZATION =====
    drlog_neur_disc = (neur_rlog[:8] - verb_rlog[:8]).mean(axis=0)   # [48, 128]
    drlog_neur_ho = (neur_rlog[8:] - verb_rlog[8:]).mean(axis=0)
    dfreq_neur = neur_freq - verb_freq  # [48, 128]

    drlog_eff_disc = (eff_rlog[0.2][:8] - eff_rlog[0.9][:8]).mean(axis=0)
    drlog_eff_ho = (eff_rlog[0.2][8:] - eff_rlog[0.9][8:]).mean(axis=0)

    drlog_hard_disc = (eff_rlog[0.9][:8] - fact_rlog[:8]).mean(axis=0)
    drlog_hard_ho = (eff_rlog[0.9][8:] - fact_rlog[8:]).mean(axis=0)

    def top_experts(disc_m, ho_m, freq_m=None, positive=True, topk=30):
        # Rank (exec_idx, expert_idx) with consistent sign in discovery & heldout
        vals = disc_m if positive else -disc_m
        ho_vals = ho_m if positive else -ho_m
        order = np.argsort(vals.ravel())[::-1]
        out = []
        for idx in order:
            ex, e = divmod(int(idx), 128)
            if vals[ex, e] <= 0 or ho_vals[ex, e] <= 0:
                continue
            pl, p, stage = EXEC_MAP[ex]
            rec = {
                "exec": ex, "layer": pl, "pass": p, "stage": stage, "expert": e,
                "disc_dlogit": round(float(disc_m[ex, e]), 4),
                "ho_dlogit": round(float(ho_m[ex, e]), 4),
            }
            if freq_m is not None:
                rec["dfreq"] = round(float(freq_m[ex, e]), 4)
            out.append(rec)
            if len(out) >= topk:
                break
        return out

    # ===== INDIVIDUAL SWIGLU NEURON SIGNED-WRITE LOCALIZATION =====
    # For every (exec_idx, expert_idx) seen in neuralese/verbose, compute:
    #   delta_eff_act[1152] = mean_neur(act * rw) - mean_verb(act * rw)
    #   signed_write[1152] = delta_eff_act * (down_proj_col @ u_neur[exec_idx])
    lm = model.model.language_model
    neuron_candidates = []
    # Pre-cache dequantized down_proj dot products per physical layer/expert only for active experts
    all_keys = set(exp_neur_sum.keys()) | set(exp_verb_sum.keys())
    print(f"[exp2] Scoring individual SwiGLU neurons across {len(all_keys)} active (exec, expert) pairs...", flush=True)
    for (ex, e_idx) in all_keys:
        c_n = exp_neur_cnt.get((ex, e_idx), 0)
        c_v = exp_verb_cnt.get((ex, e_idx), 0)
        if c_n + c_v < 8:
            continue
        # Expected write per token (divided by total tokens = N * 16)
        denom = float(N * 16)
        m_n = exp_neur_sum.get((ex, e_idx), 0.0) / denom
        m_v = exp_verb_sum.get((ex, e_idx), 0.0) / denom
        d_act = m_n - m_v  # [1152]
        pl, p, stage = EXEC_MAP[ex]
        w_dn = lm.layers[pl].mlp.experts.dequant_dn(e_idx, torch.float32)  # [2304, 1152]
        u_t = torch.from_numpy(u_neur[ex]).to(w_dn.device)
        u_o = torch.from_numpy(u_neur_ortho[ex]).to(w_dn.device)
        proj_neur = (u_t @ w_dn).cpu().numpy()   # [1152]
        proj_ortho = (u_o @ w_dn).cpu().numpy()  # [1152]
        col_norm = w_dn.norm(dim=0).cpu().numpy()
        sw_neur = d_act * proj_neur
        sw_ortho = d_act * proj_ortho
        # Keep top-3 neurons per (exec, expert) by |sw_neur|
        top3 = np.argsort(np.abs(sw_neur))[::-1][:3]
        for ni in top3:
            ni = int(ni)
            neuron_candidates.append({
                "exec": ex, "layer": pl, "pass": p, "stage": stage, "expert": e_idx, "neuron": ni,
                "signed_write_neur": round(float(sw_neur[ni]), 5),
                "signed_write_ortho": round(float(sw_ortho[ni]), 5),
                "delta_eff_act": round(float(d_act[ni]), 4),
                "mean_neur_act": round(float(m_n[ni]), 4),
                "mean_verb_act": round(float(m_v[ni]), 4),
                "neur_hits": int(c_n), "verb_hits": int(c_v),
                "col_norm": round(float(col_norm[ni]), 3),
                "col_cos_neur": round(float(proj_neur[ni] / max(col_norm[ni], 1e-8)), 4),
            })

    neuron_candidates.sort(key=lambda x: abs(x["signed_write_neur"]), reverse=True)
    top_neur_push = [x for x in neuron_candidates if x["signed_write_neur"] > 0][:30]
    top_verb_push = [x for x in neuron_candidates if x["signed_write_neur"] < 0][:30]

    # Save directions npz
    np.savez(
        "/content/exp2_directions.npz",
        v_eff02=v_eff02, u_eff02=u_eff02,
        v_eff07=v_eff07, u_eff07=u_eff07,
        v_eff00=v_eff00, u_eff00=u_eff00,
        v_neur=v_neur, u_neur=u_neur,
        v_pre_neur=v_pre_neur, u_pre_neur=u_pre_neur,
        v_close=v_close, u_close=u_close,
        v_neur_ortho=v_neur_ortho, u_neur_ortho=u_neur_ortho,
        v_hard=v_hard, u_hard=u_hard,
        v_loop_20=v_loop_20, v_loop_21=v_loop_21,
        dh64_neur_mean=dh64_neur[:8].mean(axis=0),
        dh64_eff_mean=dh64_eff[:8].mean(axis=0),
        drlog_neur_disc=drlog_neur_disc,
        drlog_eff_disc=drlog_eff_disc,
    )

    report = {
        "layer_metrics": {
            "ho_cos_eff02": [round(float(x), 4) for x in ho_eff02],
            "ho_cos_eff07": [round(float(x), 4) for x in ho_eff07],
            "ho_cos_eff00": [round(float(x), 4) for x in ho_eff00],
            "ho_cos_neur": [round(float(x), 4) for x in ho_neur],
            "ho_cos_pre_neur": [round(float(x), 4) for x in ho_pre_neur],
            "ho_cos_close": [round(float(x), 4) for x in ho_close],
            "ho_cos_hard": [round(float(x), 4) for x in ho_hard],
            "norm_eff02": [round(float(x), 3) for x in n_eff02],
            "norm_neur": [round(float(x), 3) for x in n_neur],
            "cos_neur_vs_eff02": [round(float(x), 4) for x in cos_neur_vs_eff02],
            "cos_neur_vs_eff07": [round(float(x), 4) for x in cos_neur_vs_eff07],
            "cos_neur_vs_close": [round(float(x), 4) for x in cos_neur_vs_close],
            "cos_neur_vs_pre_neur": [round(float(x), 4) for x in cos_neur_vs_pre_neur],
            "cos_eff02_vs_eff07": [round(float(x), 4) for x in cos_eff02_vs_eff07],
            "cos_eff02_vs_eff00": [round(float(x), 4) for x in cos_eff02_vs_eff00],
            "cos_eff02_vs_close": [round(float(x), 4) for x in cos_eff02_vs_close],
        },
        "loop_gate_means": {
            "eff09_forget_mean": eff_fmean[0.9].mean(axis=0).round(4).tolist(),
            "eff02_forget_mean": eff_fmean[0.2].mean(axis=0).round(4).tolist(),
            "eff09_gain_mean": eff_gmean[0.9].mean(axis=0).round(4).tolist(),
            "eff02_gain_mean": eff_gmean[0.2].mean(axis=0).round(4).tolist(),
            "neur_forget_mean": neur_fmean.mean(axis=0).round(4).tolist(),
            "verb_forget_mean": verb_fmean.mean(axis=0).round(4).tolist(),
            "neur_gain_mean": neur_gmean.mean(axis=0).round(4).tolist(),
            "verb_gain_mean": verb_gmean.mean(axis=0).round(4).tolist(),
        },
        "top_loop_h64_neuralese": top_h64_channels(dh64_neur, 25),
        "top_loop_h64_effort": top_h64_channels(dh64_eff, 25),
        "top_loop_h64_hard": top_h64_channels(dh64_hard, 25),
        "top_experts_neuralese_boost": top_experts(drlog_neur_disc, drlog_neur_ho, dfreq_neur, positive=True, topk=30),
        "top_experts_verbose_delete": top_experts(drlog_neur_disc, drlog_neur_ho, dfreq_neur, positive=False, topk=30),
        "top_experts_low_effort": top_experts(drlog_eff_disc, drlog_eff_ho, None, positive=True, topk=25),
        "top_experts_high_effort": top_experts(drlog_eff_disc, drlog_eff_ho, None, positive=False, topk=25),
        "top_experts_hard_reasoning": top_experts(drlog_hard_disc, drlog_hard_ho, None, positive=True, topk=25),
        "top_neurons_neuralese_push": top_neur_push,
        "top_neurons_verbose_push": top_verb_push,
    }
    with open("/content/exp2_probe_results.json", "w") as f:
        json.dump(report, f, indent=2)

    # Print concise executive summary right away!
    print("\n================ EXP2 SUMMARY ================", flush=True)
    for name, arr in [
        ("eff_02_vs_09", ho_eff02), ("eff_07_vs_09", ho_eff07), ("eff_00_vs_09", ho_eff00),
        ("neuralese_cot", ho_neur), ("prefill_neuralese", ho_pre_neur),
        ("close_thinking", ho_close), ("hard_vs_factual", ho_hard),
    ]:
        print(
            f"  HO-cos {name:18s}: pre={arr[:6].mean():.3f} p0={arr[6:18].mean():.3f} "
            f"p1={arr[18:30].mean():.3f} p2={arr[30:42].mean():.3f} coda={arr[42:].mean():.3f} "
            f"(peak ex={int(np.argmax(arr))} {arr.max():.3f})"
        )
    print("\nCross-direction cosines (mean over loop p1+p2, exec 18..41):")
    print(f"  neur x eff02   = {cos_neur_vs_eff02[18:42].mean():+.3f} (coda: {cos_neur_vs_eff02[42:].mean():+.3f})")
    print(f"  neur x close   = {cos_neur_vs_close[18:42].mean():+.3f} (coda: {cos_neur_vs_close[42:].mean():+.3f})")
    print(f"  neur x pre_n   = {cos_neur_vs_pre_neur[18:42].mean():+.3f} (coda: {cos_neur_vs_pre_neur[42:].mean():+.3f})")
    print(f"  eff02 x eff07  = {cos_eff02_vs_eff07[18:42].mean():+.3f} (coda: {cos_eff02_vs_eff07[42:].mean():+.3f})")
    print(f"  eff02 x eff00  = {cos_eff02_vs_eff00[18:42].mean():+.3f} (coda: {cos_eff02_vs_eff00[42:].mean():+.3f})")
    print(f"  eff02 x close  = {cos_eff02_vs_close[18:42].mean():+.3f} (coda: {cos_eff02_vs_close[42:].mean():+.3f})")

    print("\nTop 8 VERBOSE experts (deletion candidates):")
    for r in report["top_experts_verbose_delete"][:8]:
        print(" ", r)
    print("\nTop 8 NEURALESE experts (boost candidates):")
    for r in report["top_experts_neuralese_boost"][:8]:
        print(" ", r)
    print("\nTop 8 LOOP MessageGate rank-64 channels (neuralese):")
    for r in report["top_loop_h64_neuralese"][:8]:
        print(" ", r)
    print("\nTop 8 INDIVIDUAL SwiGLU neurons pushing VERBOSE (deletion targets):")
    for r in report["top_neurons_verbose_push"][:8]:
        print(" ", r)
    print("\nTop 8 INDIVIDUAL SwiGLU neurons pushing NEURALESE (boost targets):")
    for r in report["top_neurons_neuralese_push"][:8]:
        print(" ", r)
    print(f"\n[exp2] Complete in {time.time()-t0:.1f}s! Saved /content/exp2_probe_results.json & /content/exp2_directions.npz", flush=True)
    return report

if __name__ == "__main__":
    run_exp2(model, processor)
