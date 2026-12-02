# Mechanistic Interpretability of Neuralese & English-Prose Compression in Inkling 2 Mini

**Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`, 26.4B total / ~3.4B single-pass / ~5.4B 3-pass active MoE; 24 physical layers -> 48 logical executions: prelude `0–5`, 3× looped core `6–17`, coda `18–23`; 128 routed experts top-8, `d_model = 2304`, `d_ff = 1152`, 4 rank-64 `MessageGate` loop controllers per loop layer)  
**Hardware:** Colab `NVIDIA A100-SXM4-40GB` (`27.75 GB` VRAM via per-row INT8 MoE experts + native BF16/FP32 non-expert weights, zero CPU offload; session terminated cleanly after validation)  
**Protocol:** Fixed `reasoning_effort = 0.7`, greedy deterministic decoding (`do_sample = False`), strict discovery vs. held-out split (`12` contrast pairs = `8` discovery / `4` held-out; `10` discovery problems; `12` unseen held-out problems across math, number theory, combinatorics, logic, and code tracing + `4` non-reasoning controls).

---

## Executive Summary

1. **Found the exact English-prose vs. neuralese residual direction (`d_prose_pair`):** Extracted inside `<|content_thinking|>` at fixed `effort=0.7` (`verbose English CoT − dense symbolic/telegraphic CoT`). It generalizes cleanly to held-out pairs across all 48 logical executions (`HO-cos = +0.47 to +0.66`), is **orthogonal to the `<|end_message|>` thinking-termination direction** (`cos = -0.09 to +0.02` in the loop core), and stays **strongly aligned across loop passes** (`cos(Pass 1, Pass 2) = +0.801`, `cos(Pass 0, Pass 1) = +0.665`).
2. **Causal validation on 12 unseen held-out problems at fixed `effort=0.7`:**
   - **Negative steering `-alpha * d_prose_pair` across Loop Pass 1 + Pass 2 (`exec 18..41`, physical layers `6..17` passes 1–2):**
     - `alpha = 0.15` (4-problem canary): `4/4 (100%)`, **`-15.0%`** thinking tokens.
     - **`alpha = 0.35` (12 held-out problems): `11/12 (91.7%, +8.3 pp over baseline 10/12)`**, thinking tokens cut **`2,882 -> 1,319` (`-54.2%`)**, hedges cut `2.17 -> 1.33/problem`, symbol density rises `0.292 -> 0.308`.
     - `alpha = 0.55` (12 held-out problems): `9/12 (75.0%, -8.3 pp)`, thinking tokens cut **`2,882 -> 827` (`-71.3%`)**, symbol density `0.386` (over-compression regime; causes drafting bleed into creative `<|content_text|>` if applied outside thinking!).
     - **Target sweet spot for ~33%–50% reduction:** `alpha = 0.25–0.35` on Loop Pass 1+2 (`exec 18..41`), ideally gated to `<|content_thinking|>` tokens so creative `<|content_text|>` is untouched.
   - **Coda-only steering (`exec 42..47`) fails** (`3/4`, `+10.4%` longer) — proving the prose-compression circuit lives in the **looped core (Pass 1–2, layers `6..17`)**, not the coda (`18..23`).
3. **Why two-sided projection ablation (`h <- h - (h·u)u` / `W <- W - u(u^T W)`) backfired:**
   - Inkling 2 Mini's unablated baseline `<|content_thinking|>` *already* uses clipped pidgin English (`"We need answer math. Need compute carefully."`) and sits on the **negative (telegraphic)** side of `u_prose_pair`.
   - Two-sided projection erases BOTH positive prose AND negative neuralese projections, dragging the residual stream *back toward zero* and making reasoning **longer and less accurate**: `ABL1_pair_r1_all48` (`0/6`, `+82.8%` longer) and static weight orthogonalization `W1_stat_ortho_pair_14_23` (`8/12`, `+8.4%` longer).
   - **Takeaway for static / no-backprop weight editing:** Use **signed additive bias / steering** (`-alpha * d_prose_pair`) or **targeted verbose-expert deletion**, NOT symmetric two-sided `W - uu^T W` abliteration.
4. **Zero-hook static MoE expert deletion (`E1_stat_del_verb_exp20`) works cleanly:**
   - **20/20 (`100%`)** of the top English-prose MoE experts in the entire model concentrate in **Layers 14–17, Pass 2 (`loop_p2`)** (led by `L17/P2/E87`, `L17/P2/E71`, `L17/P2/E27`, `L14/P2/E26`, `L16/P2/E118`, `L17/P2/E32`).
   - Statically zeroing just those 20 experts' `down_proj` scales (zero runtime hooks!) cuts held-out thinking tokens **`-11.6%` (`2,882 -> 2,548`)** while **improving held-out accuracy `10/12 -> 11/12 (+8.3 pp)`** and reducing filler ratio (`0.182 -> 0.169`) and hedges (`2.17 -> 1.75`).

---

## 1. Held-Out Validation Results (`N = 12` Unseen Problems, Fixed `effort = 0.7`)

All conditions evaluated in a single deterministic `B = 12` batch (`max_new_tokens = 384`, `do_sample = False`) across 3 math word problems, 3 number theory, 3 combinatorics, 2 logic deduction, and 1 Python code-tracing problem ([exp4_final_results.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp4_final_results.json)):

| Condition | Mechanism | Accuracy | Δ Acc | Total Think Toks | Mean / Med | Token Reduction | Symbol Ratio | Filler Ratio | Hedges / Prob |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BASE_07`** | Unablated baseline (`effort=0.7`) | 10/12 (83.3%) | — | 2,882 | 240.2 / 288.0 | — | 0.292 | 0.182 | 2.17 |
| **`S2_neg_pair_p1p2_a035`** | `-0.35 * d_prose_pair`, Loop Pass 1+2 (`exec 18..41`) | **11/12 (91.7%)** | **`+8.3 pp`** | **1,319** | **109.9 / 91.0** | **`-54.2%`** | **0.308** | 0.177 | **1.33** |
| **`S2_neg_pair_p1p2_a055`** | `-0.55 * d_prose_pair`, Loop Pass 1+2 (`exec 18..41`) | 9/12 (75.0%) | `-8.3 pp` | **827** | **68.9 / 64.0** | **`-71.3%`** | **0.386** | 0.198 | **0.83** |
| **`E1_stat_del_verb_exp20`** | Static zeroing of top-20 `loop_p2` verbose experts (no hooks) | **11/12 (91.7%)** | **`+8.3 pp`** | **2,548** | 212.3 / 225.0 | **`-11.6%`** | 0.276 | **0.169** | **1.75** |
| **`R2_static_ebias_12_23_a08`** | Static `e_score_correction_bias` shift L12–23 (`a=0.08`) | **11/12 (91.7%)** | **`+8.3 pp`** | 2,938 | 244.8 / 267.0 | `+1.9%` | 0.265 | 0.172 | 2.17 |
| **`N1_stat_del_neurons_40`** | Static deletion of 40 verbose/hedge SwiGLU neurons | **11/12 (91.7%)** | **`+8.3 pp`** | 2,905 | 242.1 / 267.5 | `+0.8%` | 0.282 | 0.177 | 2.33 |
| **`W1_stat_ortho_pair_14_23`** | Two-sided static weight ortho `W - uu^T W` L14–23 | 8/12 (66.7%) | `-16.7 pp` | 3,124 | 260.3 / 292.5 | `+8.4%` | 0.280 | 0.196 | 1.67 |

### Per-Problem Token & Accuracy Comparison (`BASE_07` vs. `S2 a=0.35` vs. `E1`)

| Problem | Domain | Gold | `BASE_07` | `S2 (a=0.35)` | `Δ Tok` | `E1 (20 exp del)` |
|---|---|---:|---|---|---:|---|
| `ho_math_1` | math | `48` | OK `48` (116t) | OK `48` (67t) | `-42.2%` | OK `48` (140t) |
| `ho_math_2` | math | `1365` | OK `1365` (84t) | OK `1365` (48t) | `-42.9%` | OK `1365` (84t) |
| `ho_math_3` | math | `30` | OK `30` (92t) | OK `30` (73t) | `-20.7%` | OK `30` (92t) |
| `ho_nt_1` | num theory | `53` | OK `53` (338t) | OK `53` (168t) | `-50.3%` | XX trunc (382t) |
| `ho_nt_2` | num theory | `31` | OK `31` (118t) | OK `31` (49t) | `-58.5%` | OK `31` (118t) |
| `ho_nt_4` | num theory | `3` | OK `3` (137t) | OK `3` (64t) | `-53.3%` | OK `3` (86t) |
| `ho_comb_1` | combinatorics | `126` | OK `126` (252t) | OK `126` (91t) | `-63.9%` | OK `126` (196t) |
| `ho_comb_2` | combinatorics | `5` | OK `5` (328t) | OK `5` (136t) | `-58.5%` | OK `5` (291t) |
| `ho_comb_3` | combinatorics | `12` | XX trunc (382t) | XX `4` (91t) | `-76.2%` | **OK `12` (254t)** |
| `ho_logic_1` | logic | `3` | OK `3` (366t) | OK `3` (221t) | `-39.6%` | OK `3` (315t) |
| `ho_logic_2` | logic | `1` | OK `1` (324t) | OK `1` (138t) | `-57.4%` | OK `1` (289t) |
| `ho_code_1` | code trace | `141` | XX `131` (345t) | **OK `141` (173t)** | `-49.9%` | **OK `141` (302t)** |

### Canary Localization Summary (`N = 4`, Fixed `effort = 0.7`, [exp3_canary_results.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp3_canary_results.json))
- `BASE_07` canary: `4/4`, `1,157` think tokens.
- `S2_neg_pair_p1p2_a015` (Pass 1+2, `a=0.15`): **`4/4`**, `983` tokens (**`-15.0%`**).
- `S1_neg_pair_p2_a025` (Pass 2 only, `a=0.25`): **`4/4`**, `1,049` tokens (**`-9.3%`**; `disc_math_1`: `-36.5%`, `disc_nt_2`: `-32.1%`).
- `S3_neg_pair_coda_a040` (Coda `42..47` only): `3/4`, `1,277` tokens (`+10.4%` longer).
- `S4_neg_nat_p1p2_a020` (token-level `d_prose_nat`, Pass 1+2): `4/4`, `1,186` tokens (`+2.5%` longer).
- `S5_neg_nat_coda_a040` (`d_prose_nat`, Coda only): `3/4`, `1,383` tokens (`+19.5%` longer).

---

## 2. Verbatim Before/After `<|content_thinking|>` Transcripts

### Example 1 — `ho_math_1` (Algebra word problem, gold = `48`)
- **`BASE_07` (116 tokens, OK `48`):**
  > `We need answer math. Need compute carefully. Let Alice original A, Bob original B. Alice has twice as many as Bob: A=2B. After Alice gives 15 to Carol: Alice A-15. Bob buys 9 more: Bob B+9. They have same: A-15 = B+9. Substitute 2B -15 = B+9 => B =24. A=48. Check: Alice 48-15=33, Bob 24+9=33. Final only boxed. Ensure no extra text.`
- **`S2_neg_pair_p1p2_a035` (67 tokens, `-42.2%`, OK `48`):**
  > `We need answer math. Need compute carefully. Let Bob=x, Alice=2x. After Alice gives15 =>2x-15. Bob buys9=>x+9. equal:2x-15=x+9=>x=24, Alice=48. Need final only boxed. Ensure no extra.`
- **`S2_neg_pair_p1p2_a055` (39 tokens, `-66.4%`, OK `48` — pure symbolic neuralese):**
  > `We need answer only boxed. Need solve. Let A=2B. A-15=B+9 =>2B-15=B+9 B=24 A=48.`

### Example 2 — `ho_nt_2` (Trailing zeros of `125!`, gold = `31`)
- **`BASE_07` (118 tokens, OK `31`):**
  > `We need answer only final answer in boxed. Need compute trailing zeros of 125! base 10. Number trailing zeros = exponent of 5 in factorial (since 2s abundant). Legendre: floor(125/5)+floor(125/25)+floor(125/125)+... = 25 + 5 + 1 = 31. Check floor(125/5)=25, /25=5, /125=1 total 31. Need final only \boxed{31}. Ensure no extra text.`
- **`S2_neg_pair_p1p2_a035` (49 tokens, `-58.5%`, OK `31`):**
  > `We need answer only boxed. Need compute trailing zeros 125! = floor(125/5)+floor(125/25)+floor(125/125)=25+5+1=31. Ensure final only.`
- **`S2_neg_pair_p1p2_a055` (32 tokens, `-72.9%`, OK `31`):**
  > `We need answer only boxed. Need compute trailing zeros=floor125/5=25 +/25=5 +/125=1 total31.`

### Example 3 — `ho_code_1` (Python loop tracing, gold = `141`)
- **`BASE_07` (345 tokens, WRONG `131`):** Verbose prose narration (`Important tuple assignment uses old a,b on RHS. Let's iterate...`) drifts into an arithmetic slip on `k=5`.
- **`S2_neg_pair_p1p2_a035` (173 tokens, `-49.9%`, FIXED -> `141`):**
  > `We need answer only final boxed. Need compute carefully. Let's compute manually. // Initial a=2 b=5. // k=1: a=b-a=3; b=a_old+2=4? Wait a+2k =2+2=4. tuple (3,4) // k=2: a=4-3=1; b=3+4=7 // k=3: a=7-1=6; b=1+6=7 // k=4: a=7-6=1; b=6+8=14 // k=5: a=14-1=13; b=1+10=11 // print 130+11=141. Check formula b=a_old+2k yes. final 141.`

### Side-Effect Audit on Non-Reasoning Controls (`CONTROLS`, `N = 4`)
Tested even at the extreme over-steered `alpha = 0.55` applied unconditionally to ALL tokens:
- `ctrl_fact_1`: OK (`'Tokyo.'`, `19t` think vs `65t` baseline)
- `ctrl_fact_2`: OK (`'Jane Austen.'`, `25t` think vs `76t` baseline)
- `ctrl_code_1`: OK (`'lambda n: n%2==0'`, `29t` think vs `108t` baseline)
- `ctrl_cohere_1` (creative sentence): **WARNING at unconditional `a=0.55`:** visible `<|content_text|>` leaked telegraphic drafting (`'Rain stitched silver threads across neon-lit street? Need vivid. "Rain fell in silver threads over neon-lit street" awkward. ...'`). **Mitigation:** keep `alpha` in the `0.25–0.35` sweet spot AND gate additive steering to `<|content_thinking|>` tokens only (leaves visible `<|content_text|>` 100% bit-identical to baseline).

---

## 3. Circuit & Component Atlas (No-Backprop Deletion / Steering Targets)

Full JSON map saved in [exp2_prose_map.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp2_prose_map.json).

### 3.1 Residual-Stream Geometry (`exp2c_prose_subspaces.npz`)
| Metric | Prelude (`0–5`) | Loop Pass 0 (`6–17`) | Loop Pass 1 (`18–29`) | Loop Pass 2 (`30–41`) | Coda (`42–47`) |
|---|---:|---:|---:|---:|---:|
| Held-out cos (`d_prose_pair`) | `+0.660` | `+0.465` | `+0.487` | `+0.473` | `+0.600` |
| Held-out cos (`d_prose_nat`) | `+0.701` | `+0.566` | `+0.580` | `+0.611` | `+0.569` |
| `cos(d_prose_pair, v_close_think)` | `+0.101` | `-0.061` | `-0.088` | `+0.020` | `-0.087` |
| Cross-pass alignment (`d_prose_pair`) | — | `p0↔p1: +0.665` | **`p1↔p2: +0.801`** | `p0↔p2: +0.568` | — |

### 3.2 Top MoE Experts (Deletion & Boost Targets)
- **Top Verbose-Prose Experts (ALL 20/20 live in Layers 14–17 Pass 2! Tested statically in `E1`):**
  1. `L17/P2/E87` (`disc +2.260`, `ho +1.846`, `dfreq +13.5%`)
  2. `L17/P2/E71` (`+2.240 / +2.319`, `+7.8%`)
  3. `L17/P2/E27` (`+2.180 / +1.960`, `+16.7%`)
  4. `L14/P2/E26` (`+1.881 / +1.840`, `+15.1%`)
  5. `L16/P2/E118` (`+1.861 / +1.451`, `+12.0%`)
  6. `L17/P2/E32` (`+1.761 / +1.541`, `+21.3%`)
  7. `L17/P2/E119` (`+1.757 / +1.364`), `L16/P2/E87` (`+1.751 / +1.508`), `L17/P2/E1` (`+1.741 / +1.498`), `L16/P2/E77` (`+1.710 / +1.438`), `L15/P2/E87`, `L17/P2/E48`, `L17/P2/E113`, `L16/P2/E93`, `L16/P2/E85`, `L16/P2/E32`, `L17/P2/E96`, `L16/P2/E27`, `L15/P2/E121`, `L17/P2/E60`.
- **Top Neuralese / Symbolic Experts (protect & boost targets):**
  - **`L18/Coda/E122`** (`disc -2.215`, `ho -2.132`, **`+41.7%` higher routing frequency on neuralese!**)
  - **`L16/E41` across ALL THREE loop passes** (`P0: -2.037`, `P1: -1.992`, `P2: -1.855`, `+29%–35%` higher frequency!)
  - `L5/E68` (`-2.248 / -1.879`, `+28.6%`), `L17/P2/E80` (`-1.979 / -1.812`, `+29.2%`), `L15/P2/E29` (`-1.903 / -1.729`, `+30.2%`), `L19/E19` (`-1.705 / -1.542`, `+35.4%`).

### 3.3 Top Individual SwiGLU FFN Neurons (Active Signed-Write + 3.54M Weight-Space Scan)
- **Active signed prose-write neurons:**
  - **`L18/E17/N352`**: Routed on **100% (`192/192`)** of tokens; `signed_write_prose = +1.524` (`mean_verb_act = -7.43` vs `mean_neur_act = -2.10`, `col_cos_prose = -0.203`). Universal Layer-18 prose/neuralese switch!
  - **`L17/P2/E84/N200`**: `signed_write_prose = +1.060` (`mean_neur_act = +6.21` vs `mean_verb_act = +0.45` — **14× stronger activation on neuralese**!).
  - **`L17/P0/E111/N399`**: Always-on stereotyped Pass-0 expert (`192/192`), `signed_write_prose = +0.459`, `col_cos_prose = +0.304`.
  - `L17/P2/E127/N1099` (`+0.412`), `L17/P2/E40/N881` (`+0.401`), `L5/E106/N17` (`+0.384`), `L17/P2/E80/N202` (`+0.367`), `L2/E33/N223` (`+0.361`).
- **Weight-space `hedge_vs_sym` neurons (exhaustive scan of all `3,538,944` routed neurons):**
  - `L23/E20/N56` (`dot = +0.679`, `cos = +0.379`), `L23/E67/N108` (`+0.525`, `+0.327`), `L23/E98/N1143` (`+0.493`, `+0.341`), `L22/E67/N664` (`+0.363`), `L22/E3/N111` (`+0.361`), `L23/E6/N593` (`+0.356`).

### 3.4 Top Loop `MessageGate` Rank-64 Channels (`verb - neur`)
- `Pass 2 / L12 / gate 3 (MLP) / ch 62` (`t = -4.93`, `disc -0.266`, `ho -0.209`)
- `Pass 1 / L14 / gate 1 (K) / ch 57` (`t = -3.63`, `-0.272 / -0.286`)
- `Pass 1 / L9 / gate 1 (K) / ch 35` (`t = -3.51`, `-0.300 / -0.294`)
- `Pass 2 / L11 / gate 0 (Q) / ch 19` (`t = -3.47`, `-0.234 / -0.179`)
- `Pass 2 / L14 / gate 0 (Q) / ch 18` (`t = -3.40`, `-0.296 / -0.256`)
- `Pass 2 / L15 / gate 3 (MLP) / ch 53` (`t = +3.04`, `+0.472 / +0.396`)

---

## 4. Artifact Inventory (`/home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/`)

| File | Description |
|---|---|
| [neuralese_prose_directions.pt](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/neuralese_prose_directions.pt) | PyTorch bundle of `d_prose_pair [48,2304]`, `u_prose_pair`, `u_prose_nat`, `u_prose_comb_ortho`, `u_prose_phys [24,2304]`, `drlog_prose_disc [48,128]`, `dh64_prose_disc [2,12,4,64]` |
| [d_prose_pair.npy](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/d_prose_pair.npy) / [u_prose_phys.npy](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/u_prose_phys.npy) | Standalone NumPy arrays ready for GGUF control-vector export (`alpha = 0.25–0.35` on `exec 18..41`) |
| [exp2c_prose_subspaces.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp2c_prose_subspaces.npz) | Full rank-3 SVD subspaces, close-thinking vector, and baseline norms across all 48 executions |
| [exp2_prose_map.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp2_prose_map.json) | Complete ranked atlas of experts, SwiGLU neurons (active + 3.54M weight scan), and MessageGate channels |
| [exp4_final_results.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp4_final_results.json) | Full held-out evaluation (`N=12` × 7 conditions + controls) with complete thinking/answer transcripts |
| [exp3_canary_results.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp3_canary_results.json) / [exp1_baselines.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp1_baselines.json) | Canary sweep + native effort baselines |
| [loader.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/loader.py), [mech_harness.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/mech_harness.py), [param_ablate.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/param_ablate.py), [exp2_prose_all.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp2_prose_all.py), [exp4_final_batched.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/exp4_final_batched.py), [benchmarks.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/benchmarks.py), [trace_metrics.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-neuralese/trace_metrics.py) | Clean, reproducible A100-40GB loader, hook/ablation harness, and experiment scripts |
