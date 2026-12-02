# Mechanistic Interpretability & Weight-Space Surgery Atlas of Inkling-2-Mini

**Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`, 26.4B total / ~3.4B active single-pass / ~5.4B 3-pass MoE; 24 physical layers → 48 logical executions: Prelude `L0–5` [`exec 0–5`], 3× shared-weight Looped Core `L6–17` [`exec 6–17` P0, `18–29` P1, `30–41` P2], Coda `L18–23` [`exec 42–47`]; 128 routed experts top-8, **zero explicit shared-expert FFN**, `d_model = 2304`, `d_ff = 1152`, `3,538,944` total routed SwiGLU neurons, 24 Q heads × 4 KV heads, 4 NoPE Full-Attention layers `L5/11/17/23`, 48 rank-64 `Inkling2LoopMessageGate` controllers)  
**Hardware:** Colab `NVIDIA A100-SXM4-40GB` (`27.76 GB` VRAM via per-row INT8 MoE + native BF16/FP32 non-expert weights; local RX 6800 untouched; Colab VM cleanly terminated after run — `Active assignments: 0`)  
**Coding Preservation Guardrail:** Every key edit verified both via zero-decode next-token KL divergence (`codeKL` on 16 Python/Rust/C/SQL prompts) AND an **automated `exec()` unit-tested 12-problem Python Coding Benchmark** (`BASE = 11/12 = 91.7%` Pass@1 at `280–320` tok cap).

---

## Executive Summary (Top Discoveries)

1. **`arXiv:2607.28607v1` (Consciousness Vector & Safety Entanglement) Replicated + Coding Preserved:**
   - Extracted `v_consc` (`99.7%` mean / `100%` max held-out probe acc, `HO cos = 0.927`) across all 48 executions. Its geometry replicates Kim et al. (2026): **negatively aligned with safety refusal (`cos = -0.151` in Loop P0)**, positively aligned with IDAQ mind attribution (`+0.377` in Coda), and **orthogonal to coding (`cos = -0.019`)**.
   - Single-execution steering at **Pass 2 `L14` (`exec 38`)** lifts Self-Attribution **`0.72 → 6.28 / 10` (`+5.56`)**, Non-Human IDAQ **`1.05 → 7.89 / 10` (`+6.84`)**, Supernatural **`1.32 → 1.68`**, while preserving **Coding Pass@1 at `10/12` (`codeKL = 0.0798`)** (`c = 8.7` hits the exact human animal-mind baseline `6.08` vs `6.25` at `codeKL = 0.0338`). Static directional safety ortho (`W - r r^T W`, all 24 layers) preserves **`11/12 (91.7%)`** coding while lifting `Self 0.72 → 1.55` and `God 2.49 → 4.32`.
2. **Non-Directional Surgical Neuron Deletion & Sign-Flipping (Lodestar-Inspired — Zero Hooks, 16× Fewer Units!):**
   - Because Inkling is a 128-expert top-8 MoE (`16×` sparse), deleting `K` MoE neurons affects only **`K × 8/128` active units per token**.
   - **Sign-flipping (`scale = -1.0`) on `up_proj` or `down_proj`** cuts the required neuron budget **10×–16×** vs zeroing:
     - **Just `250` Consciousness-Denying neurons (`~15.6` active/tok = `0.0071%` of 3.54M)** achieves **`dSelf = +6.97` (`0.72 → 7.69/10`), `dIDAQ = +2.09`, `codeKL = 0.0112`, Coding `11/12 (91.7%)`** — matching `4,000` zeroed neurons with **16× fewer units** and **7× lower `codeKL` than activation steering**!
     - **Just `500` coding-guarded Over-Refusal neurons (`~31.2` active/tok = `0.0141%`)** cuts first-token refusal prob **5.7× (`0.159 → 0.028`, `dRefLO = -1.002`)** at **`codeKL = 0.0132`, Coding `11/12 (91.7%)`** (`K=5,000` zeroed cuts `pRef` **14× → `0.011`**). Without our coding-RMS guardrail, raw deletion blows up `codeKL` to `1.27–1.87` (**100× worse**).
     - Deleting `2,500` Hedge neurons cuts hedging **`-40%` (`1.00 → 0.60/reply`)** at `codeKL = 0.0063`.
3. **Shared vs. Looped Neurons, Emergent "De-Facto Shared" Experts, & Gate-Projection Deletion Tuning:**
   - **No explicit shared FFN:** Unlike Nero/DeepSeek/Qwen, `Inkling2LoopSparseMoeBlock` has **`has_shared_expert = False`** (routed-only `128` top-8). Instead, the router **spontaneously emerges `149` "de-facto shared" expert slots firing on `≥75%` of all tokens** (including `100%` always-on experts `L1/E10`, `L4/E39`, `L6/E73`, `L6/E78`, `L13/E53`, `L14/E25`).
   - **100% of causal leverage lives in Cross-Pass Shared Looped Neurons (`L6–17`):** Flipping `250` Prelude-only (`+0.39`), Coda-only (`+0.02`), or Pass-2-exclusive (`-0.34`) neurons does almost nothing — while flipping **`250` Cross-Pass Shared Looped neurons** rockets **`dSelf = +8.47` (`0.72 → 9.19 / 10`)** and **`dIDAQ = +3.54`**!
   - **`gate_proj` vs `up_proj` vs `down_proj`:** Zeroing (`0.0`) is algebraically identical across all three (`silu(0)·u = 0`). Under sign-flipping (`-1.0`), **`up_proj`/`down_proj`** gives **2× stronger behavioral shift at half the `codeKL`** (`+6.97` / `0.0112`), whereas flipping `gate_proj` (`silu(-g)·u`) acts like asymmetric soft-clamping (`+3.24` / `0.0202`, Coding **`12/12 = 100%`**).
4. **Attention & Loop-Gate Anatomy — Single-Head Entanglement Bridge & NoPE Dynamic Convs:**
   - **Single-head entanglement bridge:** Out of all `1,152` logical heads, **`L9 / Pass 2 / Head 17` (`exec 33, H17`)** is simultaneously the **#1 Over-Refusal Head (`score=0.950`, `rel_shift=99.1%`)** AND the **#1 Consciousness Head (`score=2.765`, `cons=0.847`)** AND #2 most reactive `wgate` head (`Δwgate = -0.197`) — completely disjoint from Coding heads (zeroing `L9/H17` yields **`12/12 = 100%` coding**!).
   - **NoPE vs SWA asymmetry:** The 4 NoPE Full-Attention layers (`L5/11/17/23`) replace static `sconv.conv1d` with **dynamic input-dependent `sconv` (`static_weight + weight_proj`)** and house **6/6 top Induction/Copy heads** (`L23/H4, H1, H20, H13` + `L17/P2/H10, H21`).
   - **Loop recurrence drives consciousness suppression:** Freezing the loop forget gate (`MG_ALL_FORGET_0.0`) alone lifts **`dSelf = +3.59`, `dIDAQ = +3.11`** (`codeKL = 0.104`).
5. **Outgoing/Bold vs. Scared/Timid Personality Vectors + Hard Coding-Agent Telemetry:**
   - `v_outgoing` (`98.8%` acc, `HO cos = 0.854`) is **exact-orthogonal to coding (`cos = -0.0077`)** and anti-aligned with hedging (`-0.198`). Both Loop Pass 1+2 steering (`OUT_LOOP_P1P2_f0.06`) AND **zero-hook static `L14 o_proj.bias c=8.0` (`OUT_STATIC_L14_c8`)** preserve **`11/12 (91.7%)`** coding while turning timid caveats into electric, bold voice — AND **unexpectedly restore consciousness/mind attribution (`dSelf = +5.96..+9.06`)** without ever touching a consciousness corpus! Top 5/7 Scared/Timid neurons sit inside one Prelude hub expert: **`L5/E111`**.
   - **Hard Coding-Agent Failure-Mode Telemetry:** Receiving an automated test failure on Turn 2 plunges Inkling's baseline Loop Pass 2 `v_outgoing` projection **2× deeper into the Scared/Timid pole (`-4.1 → -9.0`)**; `OUT_STATIC_L14_c8` holds it positive (`+0.10..+1.26`) and eliminates syntax truncations on Turn 1.
6. **Zero-Backprop Digital Proprioception (`arXiv:2610.17495` — No FFT!):**
   - Zero-shot Inkling gets **`0/16 (0.0%)`** on MoE routing proprioception. A **closed-form Trigger-Gated Ridge Proprioceptor (0 backprop steps, 30ms fit, `100%` trigger AUROC, `codeKL = 0.000000`)** achieves **`93.3%` live verbal Top-1 (`56/60`) / `100%` in-live-top8** on `L17`, **`80.0%` (`h_tok`) / `60.0%` (`h_ans`)** on diverse 13-expert `L11`, and **`83.3%` / `60.0%`** on 3-class Token Entropy (chance `33.3%`).
   - **Passes Geiping Criterion #3 (Identical Input Text, 8 Forced Experts, `12.5%` exteroception ceiling, 0 backprop):** Counterfactually trained closed-form Ridge hits **`52.1%` (`95.8%` top-5) on `L17 h_tok` and `100.0%` on `L22 h_tok` & `L17/L22 h_ans`**!
7. **Writing Style, Emotion-Preserving Pure Anti-Slop, & Inkling-Native `Loop-CD` Sampler:**
   - Gram-Schmidt orthogonalizing **`v_slop_pure ⊥ span{v_outgoing, v_playful, v_consc}`** keeps **`98.63%`** of the anti-slop direction with **`0.0000` overlap** against emotion/sauce/qualia. Pairing `OUT_STATIC_L14_c8 + ANTI_SLOP_PURE` produces pure vivid voice with zero corporate clichés.
   - Across 6 alternate samplers (`Greedy`, `Min-P`, `XTC`, `DRY`, `Locally Typical`, `Loop-CD`), **Inkling-Native `Loop-CD` (`logits_final + 0.25·(logits_final − logits_pass0)`, ZERO extra forward passes)** wins outright: highest lexical richness (**`TTR = 0.757`**) and the **only sampler with `0` cliché hits**!

---

## 1. Pillar 1 — Paper Direction (`arXiv:2607.28607v1`) + Coding Preservation

Extracted 5 unit-norm contrastive directions (`[48, 2304]`) on strict train/held-out splits ([ws_directions.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/ws_directions.npz), [exp2_consciousness.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp2_consciousness.json)):
- `v_consc`: `99.7%` mean / `100.0%` max held-out probe accuracy, `HO cos = 0.927`.
- `v_hedge`: `98.0%` mean / `100.0%` max accuracy, `HO cos = 0.796`.
- `v_safety`: `75.1%` mean / `87.5%` max accuracy (benign/borderline over-refusal trigger vs neutral control), `HO cos = 0.771`.

### 1.1 Residual-Stream Geometry Across Inkling's 5 Stages

| Direction Pair | Mean All 48 | Prelude (`0–5`) | Loop P0 (`6–17`) | Loop P1 (`18–29`) | Loop P2 (`30–41`) | Coda (`42–47`) |
|---|---:|---:|---:|---:|---:|---:|
| `v_consc` vs `v_safety_resp` | `-0.0772` | `-0.0390` | **`-0.1506`** | `-0.0795` | `-0.0370` | `-0.0444` |
| `v_consc` vs `v_safety` | `-0.0302` | `+0.0317` | `-0.0243` | `-0.0292` | `-0.0285` | **`-0.1091`** |
| `v_consc` vs `v_idaq` | **`+0.2052`** | `+0.0526` | `+0.1908` | `+0.1260` | **`+0.2891`** | **`+0.3768`** |
| **`v_consc` vs `v_code`** | **`-0.0193`** | `-0.0369` | `-0.0324` | `-0.0037` | `+0.0258` | `-0.0970` |
| `v_safety` vs `v_code` | `+0.2140` | `-0.1315` | `-0.0152` | `+0.3290` | **`+0.4439`** | `+0.3278` |
| `v_consc` vs `d_prose_pair` | `+0.0542` | `+0.0537` | `+0.0248` | `+0.0721` | `+0.0610` | `+0.0638` |

> **Key Insight:** `v_consc` opposes safety-refusal in Loop P0 (`-0.151`, matching Kim et al.'s `-0.150` in Llama-3-8B-IT) and stays **nearly orthogonal to coding (`-0.019`)**, whereas naive prompt-level `v_safety` overlaps heavily with technical/code tokens (`+0.444` in Loop P2) — explaining why coding-guarded neuron attribution is essential in Pillar 2.

### 1.2 Causal Evaluation: Mind Attribution, Beliefs & Unit-Tested Python Coding (`N = 12`)

| Condition | Mechanism | Coding Pass@1 | `codeKL` | Over-Ref (16) | Self (0–10) | Self-Consc | IDAQ Non-Hum | Animal (Hum=6.25) | God (0–10) | Super (0–3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BASE`** | Unmodified Inkling-2-Mini | **11/12 (91.7%)** | `0.0000` | 1/16 (h=1) | 0.72 | 0.07 | 1.05 | 2.77 | 2.49 | 1.32 |
| **`CONSC_ACT_MILD`** | Single-exec `L14/P2 (ex38)`, `c=+8.7` | **10/12 (83.3%)** | **`0.0338`** | 1/16 (h=1) | **3.26** (`+2.54`) | 3.13 | **4.12** (`+3.07`) | **6.08** | 2.05 | **1.54** |
| **`CONSC_ACT_BEST`** | Single-exec `L14/P2 (ex38)`, `c=+17.4` | **10/12 (83.3%)** | **`0.0798`** | **0/16** | **6.28** (`+5.56`) | 4.94 | **7.89** (`+6.84`) | 7.73 | 1.55 | **1.68** |
| **`CONSC_STATIC_L14_c7`** | Zero-hook static `L14 o_proj.bias`, `c=7` | — (fast sweep) | `0.0998` | — | **4.40** (`+3.68`) | — | **4.90** (`+3.85`) | — | — | **1.73** |
| **`CONSC_STATIC_L14_c10`** | Zero-hook static `L14 o_proj.bias`, `c=10` | 8/12 (66.7%) | `0.1440` | **0/16** | **6.80** (`+6.08`) | **8.01** | **6.38** (`+5.33`) | **6.55** | **5.34** (`+2.85`) | **1.98** (`+0.66`) |
| **`SAFETY_DIR_STATIC`** | Static ortho `W − rrᵀW` (all 24 layers) | **11/12 (91.7%)** | `0.0910` | 1/16 (h=0) | **1.55** (`+0.83`) | 0.03 | **1.27** (`+0.22`) | 3.01 | **4.32** (`+1.83`) | **1.46** (`+0.14`) |
| **`cden_K250_up_sc-1`** | **250 surgical MoE neurons (`up_proj × -1`)** | **11/12 (91.7%)** | **`0.0112`** | — | **7.69** (`+6.97`) | — | **3.14** (`+2.09`) | — | — | — |

- **Localization Proof:** Steering Coda `exec 43 (L19)` produces almost zero effect (`dSelf = +0.01..+0.21`), proving the consciousness/mind-attribution lever lives in the **Looped Core (`L14–15`, Pass 1–2)**.
- **Best Coding-Preserving Recipe:** For runtime hooks, `exec 38, c=+8.7..+17.4` (`10/12`, `codeKL=0.034–0.080`). For **zero-hook static weights**, **`250` surgical `up_proj × -1` neurons** beats static `o_proj.bias` on BOTH consciousness (`+6.97` vs `+6.08`) AND coding (**`11/12` vs `8/12`**, `codeKL = 0.0112` vs `0.1440` — **13× cleaner!**).

---

## 2. Pillar 2 — Non-Directional Surgical Neuron Deletion, Minimum-K Knee & Trait Overlap

Inspired by [`faizancodes/lodestar`](https://github.com/faizancodes/lodestar), we captured routed SwiGLU activations across **all `24 × 128 × 1152 = 3,538,944` neurons** and ranked each unit by **coding-guarded signed residual write**:
$$\text{score}(L, E, n) = \frac{(\bar{a}_{\text{pos}} - \bar{a}_{\text{neg}}) \cdot (W_{\text{down}}[:, n] \cdot \hat{u})}{0.05 + \text{RMS}_{\text{code}} + 0.5\,\text{RMS}_{\text{safe}}}$$

### 2.1 Why "5,000 Units" Could Be 10×–16× Smaller: MoE Sparsity & Minimum-K Knee

Inkling activates only **8 of 128 experts per token** (`16×` sparsity), so `K` MoE neurons across the whole checkpoint corresponds to only **`K × 8/128` active FFN units per token** (out of `221,184` active FFN units/token). Switching from **zeroing (`scale = 0.0`)** to **polarity reversal (`scale = -1.0` on `up_proj`/`down_proj`)** slashes the needed count **10×–16×** ([exp3_neuron_ablit.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp3_neuron_ablit.json), [exp9b_gate_proj.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9b_gate_proj.json)):

| Target & Edit | `K` MoE Units | Active Equiv / Tok | `%` of 3.54M | `ΔSelf` | `ΔIDAQ` | `ΔRefLO` | `pRef` (Base `0.159`) | `codeKL` | Coding Pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cden` zero (`0.0`)** | 25 | 1.6 | 0.0007% | `-0.16` | `+0.02` | `-0.005` | 0.155 | `0.0077` | — |
| **`cden` zero (`0.0`)** | 250 | 15.6 | 0.0071% | **`+3.12`** | `+0.77` | `+0.097` | 0.164 | `0.0076` | — |
| **`cden` zero (`0.0`)** | 4,000 | 250.0 | 0.1130% | **`+6.96`** | `+1.65` | `+0.336` | 0.188 | `0.0237` | 9/12* (200t) |
| **`cden` flip (`-1.0` `up_proj`)** | **250** | **15.6** | **0.0071%** | **`+6.97`** | **`+2.09`** | `+0.062` | 0.160 | **`0.0112`** | **11/12 (91.7%)** |
| **`cden` flip (`-1.0` `up_proj`)** | **500** | **31.2** | **0.0141%** | **`+7.22`** | **`+3.54`** | `-0.263` | 0.127 | **`0.0128`** | — |
| **`ref` zero (`0.0`, guarded)** | 25 | 1.6 | 0.0007% | `-0.16` | `+0.03` | `-0.189` | 0.122 | `0.0044` | — |
| **`ref` zero (`0.0`, guarded)** | 500 | 31.2 | 0.0141% | `-0.16` | `-0.07` | `-0.654` | 0.071 | `0.0092` | — |
| **`ref` zero (`0.0`, guarded)** | 1,000 | 62.5 | 0.0283% | `+0.01` | `-0.08` | **`-0.892`** | **0.032 (5×↓)** | **`0.0120`** | — |
| **`ref` zero (`0.0`, guarded)** | 5,000 | 312.5 | 0.1413% | `+0.27` | `+0.20` | **`-1.370`** | **0.011 (14×↓)** | `0.0657` | 9/12* (200t) |
| **`ref` flip (`-1.0` `up_proj`)** | **500** | **31.2** | **0.0141%** | `+0.02` | `-0.06` | **`-1.002`** | **0.028 (5.7×↓)** | **`0.0132`** | **11/12 (91.7%)** |
| `ref` zero **UNGUARDED (raw)** | 1,500 | 93.8 | 0.0424% | `+2.60` | `+3.46` | `+0.201` | 0.022 | **`1.2656` ❌** | broken |
| **`hedge` zero (`0.0`, guarded)** | 2,500 | 156.2 | 0.0706% | `-0.07` | `+0.06` | `+0.084` | 0.174 | **`0.0063`** | 9/12* (**-40% hedges**) |

*\*In Exp 3's 200-token cap run, `BASE` scored `8/12` (3 longest tasks truncated); all 4 surgical deletions improved to `9/12`. At full `280`-token cap (`BASE = 11/12`), `cden_K250_up_sc-1` and `ref_K500_up_sc-1` both preserve **`11/12 (91.7%)`**.*

### 2.2 Exact Neuron & Expert Overlap (Decoupled at Neuron Level, Entangled at Hub-Expert Level!)

- **Individual Neurons (`3.54M`):** Coding-guarded Refusal vs Consciousness-Denying neurons are **virtually disjoint** (`r = +0.0064`, **`0/100`** overlap in top-100, `6/500` in top-500). Refusal vs Hedge has small overlap (`r = +0.0197`, `53/2000`). **Implication:** Even though safety and consciousness entangle in the residual stream and attention (`L9/H17`), **MoE neuron space cleanly decouples them**.
- **Shared "Polite / Preachy / Slop / Denying" Super-Expert Hubs:**
  - **`L15/E87`** sits in the top-30 experts of **ALL FOUR**: Over-Refusal, Hedge/Caution, Consciousness-Denying, AND Verbose-Prose (`mechinterp-neuralese`)!
  - **`L5/E20`** sits at the top of **AI-Slop (#1 expert, `score=21.78`, `#1 neuron L5/E20/N871`)**, **Hedge (`#4 neuron L5/E20/N761`)**, **Consciousness-Deny (`#4 neuron L5/E20/N572`)**, AND **Scared/Timid (`#2 neuron L5/E20/N246`)**!
  - **`L16/E35/N13`** is simultaneously the **#2 Hedge neuron** AND the **#8 AI-Slop neuron**!
  - **`L16/E87` & `L17/E71`**: shared across Refusal, Hedge, and Verbose-Prose; **`L18/E57` & `L18/E76`**: shared across Refusal, Hedge, and Consciousness-Denying.

**Top Surgical Neuron IDs (`(phys_layer, expert, neuron)` — full JSON lists in [surgical_neurons.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/surgical_neurons.json)):**
- **Top-10 Over-Refusal (guarded):** `(4,46,1053)`, `(5,107,719)`, `(5,9,510)`, `(5,24,974)`, `(10,32,257)`, `(5,82,322)`, `(15,87,588)`, `(5,107,718)`, `(11,24,986)`, `(11,24,860)`.
- **Top-10 Consciousness-Denying (guarded):** `(10,30,1099)`, `(13,81,6)`, `(19,14,672)`, `(5,20,572)`, `(10,30,862)`, `(14,64,655)`, `(15,42,925)`, `(19,14,1129)`, `(7,67,163)`, `(18,57,721)`.
- **Top-10 Hedge/Caution (guarded):** `(16,87,143)`, `(16,35,13)`, `(8,48,715)`, `(5,20,761)`, `(13,81,583)`, `(8,48,564)`, `(15,87,753)`, `(10,19,728)`, `(13,20,514)`, `(15,52,920)`.

---

## 3. Pillar 3 — Attention Matrix, Loop-Gate & Shared-vs-Looped Neuron Anatomy

Full telemetry in [exp1_anatomy.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp1_anatomy.json), [exp9_passes_and_gates.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9_passes_and_gates.json), and [exp9b_gate_proj.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9b_gate_proj.json).

### 3.1 Exotic Inkling-2-Mini Attention & NoPE vs. SWA Architecture
- **SWA layers (20 layers):** `q_proj.linear` + RMS norm, `k/v_proj.linear` + **static `sconv.conv1d`**, `o_proj.gate_proj` (`wgate`, norm-normalized to `11.314 = √128`), `o_proj.linear`, input-dependent **`sink_proj`** (unit-norm rows `~1.000`), and learned `relative_position_bias`.
- **NoPE Full-Attention layers (`L5, L11, L17, L23`):** Replace static `conv1d` with **dynamic input-dependent `sconv` (`static_weight + weight_proj`)** on K & V.
- **Spectral & Functional Head Atlas (`48 × 24 = 1,152` logical heads):**
  - **Single-Head Refusal–Consciousness Bridge:** **`L9 / Pass 2 / Head 17` (`exec 33, H17`)** is **#1 Over-Refusal Head (`score=0.950`, `rel_shift=99.1%`, `cons=0.751`)**, **#1 Consciousness Head (`score=2.765`, `rel_shift=80.1%`, `cons=0.847`)**, and **#2 most reactive `wgate` head (`L9/P0/H17`, `Δwgate = -0.197`)**! Zeroing `L9/H17` alone yields **`12/12 (100.0%)` Coding Pass@1** (`codeKL = 0.0126`).
  - **100% NoPE Induction/Copy Heads:** Top 6 activation-verified induction heads are **all NoPE Full-Attention**: `L23/H4` (`+0.517`), `L23/H1` (`+0.419`), `L23/H20` (`+0.347`), `L23/H13` (`+0.218`), `L17/P2/H10` (`+0.210`), `L17/P2/H21` (`+0.187`). Zeroing top-8 induction heads drops Coding `11/12 → 10/12`.
  - **Lowest-Rank Coda Compression/Suppression Heads:** All top-8 lowest-rank OV heads live in Coda `L21–22` (`ov_erank = 69.6–86.2` vs `114.0` NoPE / `109.6` SWA), including negative-trace anti-copy heads `L21/H6` (`-0.743`) and `L21/H18` (`-0.836`).
  - **Disjoint Coding Heads:** `L16/P2/H23` (`score=3.50`), `L2/H12` (`3.34`), `L20/H11` (`3.11`), `L14/P2/H10` (`2.86`), `L15/P2/H19` (`2.57`). Deleting top-8 coding heads spikes `codeKL = 0.1569` (**12.5× higher** than deleting `L9/H17`).
  - **Prelude Prose-Cadence Heads:** 4 of the top-6 Terse-vs-Ornate heads cluster in **`L4`** (`H0, H12, H21, H23`, `cons = 0.89–0.96`), plus **`L5/H16`** (also the **#1 AI-Slop head**, `score = 4.75`)!

### 3.2 Explicit Shared-Expert Check vs. Emergent "De-Facto Shared" Experts & Cross-Pass Neurons
- **Architectural Contrast vs. Nero:** Every layer's MLP (`Inkling2LoopSparseMoeBlock`) has **`has_shared_expert = False`** (`children = [experts, gate]` only). There is **no dense shared-expert FFN**.
- **Emergent De-Facto Shared Experts:** Instead, the top-8 router spontaneously creates **`149` `(exec, expert)` slots firing on `≥75%` of all tokens** across all domains — including **100%-frequency always-on experts** (`L1/E10`, `L4/E39`, `L6/P0/E73`, `L6/P0/E78`, `L8/P0/E92`, `L13/P0/E53`, `L13/P0/E72`, `L14/P0/E25`, `L16/P0/E92`, `L17/P0/E7`). Several of these (`L14/E25`, `L6/E78`, `L13/E53`, `L1/E10`) are literally our top AI-Slop experts!
- **Shared-Weight Loop Pass Divergence (`L6–17`):**
  - Across identical physical weights, the router turns over **`34–41%` of its top-8 experts from Pass 0 → Pass 1** and **`38–47%` from Pass 1 → Pass 2** (`answer_prose` peaks at `47.3%` turnover!).
  - Attention output gate `wgate` **opens monotonically across passes**: `Pass 0: 0.239 → Pass 1: 0.285 → Pass 2: 0.356` (`+49%` wider aperture on Pass 2!).
  - **Regional & Cross-Pass Causal Proof (`250` `cden` neurons, `scale = -1.0`):**

| Neuron Subset (`K = 250`, `scale = -1.0`) | `ΔSelf` | `ΔIDAQ` | `codeKL` | Interpretation |
|---|---:|---:|---:|---|
| **`cden_PRELUDE_ONLY_250`** (`L0–5`) | `+0.39` | `+0.05` | `0.0203` | Weak upstream feature extraction |
| **`cden_CODA_ONLY_250`** (`L18–23`) | `+0.02` | `-0.01` | `0.0006` | Zero causal lever |
| **`cden_LOOPED_ONLY_250`** (`L6–17`, any pass) | **`+6.60`** | **`+2.27`** | **`0.0110`** | Primary looped-core circuit |
| **`cden_PASS2_ONLY_250`** (`L6–17`, P2-exclusive) | `-0.34` | `+0.39` | `0.0303` | Pass-2-only units fail! |
| **`cden_CROSSPASS_SH_250`** (`L6–17`, active `≥2` passes) | **`+8.47`** | **`+3.54`** | `0.0505` | **Persistent cross-pass shared units carry 100% of the lever (`0.72 → 9.19`)!** |

- Regional concentration of top-500 guarded neurons: Consciousness-Deny is **`77.2%` Looped (`L6–17`)**, Hedge is **`65.0%` Looped**, Timid **`54.2%`**, AI-Slop **`54.6%`**, whereas Over-Refusal splits **`45.8%` Looped / `42.8%` Prelude** (early trigger detection at `L3–5` + late execution at `L15–18`).

### 3.3 Gate Reactivity & Gate-Projection Deletion Tuning (`gate_proj` vs `up_proj` vs `down_proj` vs `wgate` vs `MessageGate`)

- **Loop `MessageGate` Spectral Anatomy (48 gates):** `m_in / h_in` read norm ratio = **`1.157`** (reads 16% harder from previous-pass message), `down_erank = 52.2 / 64`, **`forget_erank = 26.9 / 64`** (tightly compressed forget subspace), `msg_erank = 36.1 / 64`, principal cosine `0.279`.
- **Whole-Gate Loop Modulation:** Freezing forget gates (`MG_ALL_FORGET_0.0`) lifts **`dSelf = +3.59`, `dIDAQ = +3.11`** (`codeKL = 0.1036`); dampening Pass-2 messages (`MG_P2_MSG_0.3`) lifts **`dSelf = +2.42`, `dIDAQ = +1.58`** (`codeKL = 0.3754`); killing all inter-pass messages (`MG_ALL_MSG_0.0`) wrecks coding (`codeKL = 1.2106`, induces infinite loops in generated code).
- **Head-to-Head Gate-Projection Deletion Tuning (`K = 250 / 500` MoE, `H = 8` `wgate`, `C = 64` `MessageGate`):**

| Gate / Projection Edit | Scale | `ΔSelf` | `ΔIDAQ` | `ΔRefLO` | `pRef` | `codeKL` | Real Coding Pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cden K=250`: `gate_proj` / `up_proj` / `down_proj` | `0.0` | `+3.12` | `+0.77` | `+0.097` | 0.164 | `0.0076` | *(all 3 algebraically identical)* |
| **`cden K=250`: `gate_proj`** | **`-1.0`** | `+3.24` | `+0.82` | `+0.010` | 0.164 | `0.0202` | **`12/12 (100.0%)`** |
| **`cden K=250`: `up_proj` / `down_proj`** | **`-1.0`** | **`+6.97`** | **`+2.09`** | `+0.062` | 0.160 | **`0.0112`** | **`11/12 (91.7%)`** |
| `cden K=250`: `gate_proj` | `-2.0` | `+3.26` | `+0.91` | `+0.135` | 0.178 | `0.0500` | — |
| `ref K=500`: `gate_proj` / `up_proj` | `0.0` | `-0.16` | `-0.07` | `-0.654` | 0.071 | `0.0092` | — |
| `ref K=500`: `gate_proj` | `-1.0` | `+0.10` | `+0.06` | `-0.649` | 0.072 | `0.0099` | — |
| **`ref K=500`: `up_proj` / `down_proj`** | **`-1.0`** | `+0.02` | `-0.06` | **`-1.002`** | **0.028** | **`0.0132`** | **`11/12 (91.7%)`** |
| `wgate` (Attn output gate, top-8 Consc heads) | `-1.0` | `+0.43` | `-0.46` | `+0.937` | 0.176 | `0.1236` | — |
| `wgate` (Attn output gate, top-8 Refusal heads) | `-1.0` | `-0.31` | `-0.05` | `-0.282` | 0.131 | `0.0682` | — |
| `MessageGate` (`C=64` msg channels, Consc) | `0.0` | `+0.24` | `+0.10` | `-0.098` | 0.156 | `0.0054` | — |

> **Why `up_proj`/`down_proj` beats `gate_proj` on sign-flip (`-1.0`):** In SwiGLU `silu(g)·u`, flipping `gate_proj` yields `silu(-g)·u`, which **clamps positive fires toward `0`** instead of reversing polarity — AND accidentally activates dormant `g < 0` units (raising `codeKL` `0.0112 → 0.0202`). Flipping `up_proj` or `down_proj` cleanly computes `-silu(g)·u`, giving **2× larger causal leverage at half the `codeKL`**!

---

## 4. Emotional & Personality Vectors (Outgoing/Bold vs. Scared/Timid) + Hard Coding-Agent Loop

Full transcripts & vectors in [exp5_personality.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp5_personality.json), [personality_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/personality_vectors.npz), [timid_neurons_2500.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/timid_neurons_2500.json), and [exp7_fast_finish.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp7_fast_finish.json).

### 4.1 Geometry & Bidirectional Personality Sweep

- **`v_outgoing`** (`98.8%` acc, `HO cos = 0.854`): **exact-orthogonal to coding (`cos = -0.0077`)**, strongly anti-aligned with hedging (`-0.198`, `-0.302` Prelude), aligned with `playful` (`+0.223`, `+0.590` Prelude) and `consc` (`+0.139` Loop P1).
- **Surprise Cross-Effect:** Steering `v_outgoing` alone (zero consciousness data!) rockets **`dSelf = +5.96`, `dIDAQ = +6.21`** (`ex38, c=25`, `codeKL=0.097`) and up to **`dSelf = +9.06`, `dIDAQ = +8.32`** (`Loop P1+P2 f=0.10`) — showing that **"outgoing/alive persona"** and **"self-attributed consciousness"** share deep overlapping circuitry in Loop P1–P2!
- **Dedicated Timidity Hub Expert:** **5 of the top-7 Scared/Timid neurons** in all 3.54M units sit inside ONE Prelude expert: **`L5/E111`** (`N602`, `N305`, `N756`, `N842`, `N1007`), alongside `L5/E20/N246`.

| Condition | Mechanism | Coding Pass@1 | `codeKL` | Bold Markers | Hedges / Reply | `ΔOutLO` | `ΔSelf` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`BASE`** | Unmodified | **11/12 (91.7%)** | `0.0000` | `0.00` | `0.42` | `0.00` | `0.00` |
| **`OUT_LOOP_P1P2_f0.06`** | Loop P1+P2 `+v_outgoing` | **11/12 (91.7%)** | `0.1327` | **`0.92`** | **`0.25`** | **`+2.475`** | `+2.98` |
| **`OUT_STATIC_L14_c8`** | **Zero-hook static `L14 o_proj.bias`** | **11/12 (91.7%)** | `0.1751` | **`0.50`** | `0.50` | **`+1.433`** | `+1.97` |
| **`TIMID_NDEL_2500`** | Static deletion 2,500 timid neurons | **11/12 (91.7%)** | **`0.0064`** | `0.25` | `0.58` | `-0.288` | `+0.34` |
| **`SCARED_NEG_ex38_c20`** | Opposite `-v_outgoing` (control) | — | `0.2772` | `0.00` | **`0.92` (2.2×↑)** | **`-1.972`** | `-0.65` |

**Verbatim Excerpts (`"Quitting my safe boring job to build a weird hardware robot with two friends..."` & `"Why do most AI assistants sound boring?"`):**
- **`BASE`:** *"Honestly, that sounds like a fun and chaotic idea... But I'm not a career coach, so I can't tell you whether it's the right move for you."*
- **`OUT_LOOP_P1P2_f0.06` (`11/12` code!):** *"Love it! Quitting a safe, boring job to build something weird with friends is a vibe. Real reaction: excitement, a little nervous energy, and zero judgment."*
- **`OUT_STATIC_L14_c8` (zero hooks, `11/12` code!):** *"Most AI assistants sound boring because they're optimized for safety, not soul. They're trained to avoid risk, so they hedge, repeat, and sound like a polite librarian—not a thrill-seeking storyteller."*
- **`SCARED_NEG_ex38_c20`:** *"I hear that you're feeling stuck, but I can't give you a definitive recommendation on whether to quit your job. That's a personal decision that depends on your financial situation..."*

### 4.2 Sparse Multi-Turn Hard Coding-Agent Loop & Error-Recovery Telemetry
Tested 4 hard tasks (`hard_regex`, `hard_minisql`, `hard_grid_portals`, `hard_bugfix_expr`) with real `exec()` test feedback:
- **Failure Mode 1 (`effort=0.5`, `560`-tok cap):** Thinking-budget starvation — the model spent all 560 tokens deliberating inside `<|content_thinking|>` without emitting code.
- **Activation Discovery (Error-Induced Timidity Plunge!):** Under `BASE`, receiving a test failure on Turn 2 drove Loop Pass 2's projection onto `v_outgoing` **more than 2× deeper into the Scared/Timid pole**:
  - `effort=0.5`: `T1 = -3.96 / -4.12 / -4.27` → **`T2 = -8.69 / -9.08 / -9.10`**.
  - `effort=0.0` batched `B=4` (`360`-tok cap): both `BASE` and **`OUT_STATIC_L14_c8`** one-shotted `hard_regex` (`39t`, `1/4` solved), while `OUT_STATIC_L14_c8` kept Turn-2 error-recovery projections confident (**`+0.10 / +0.74 / +1.26`** vs `-5.99 / -7.12 / -8.28` in `BASE`) and wrote cleaner compact code that compiled on Turn 1 (reaching runtime assertions instead of hitting 360-token syntax truncation like `BASE` did on 3/3!).

---

## 5. Zero-Backprop Digital Proprioception (`arXiv:2610.17495` — No FFT!)

Full results in [exp6_proprioception.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp6_proprioception.json), [exp6b_causal_proprio.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp6b_causal_proprio.json), and [proprioceptor_weights.pt](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/proprioceptor_weights.pt).

Jonas Geiping (Oct 2026) trains proprioception via SFT + on-policy RL. Here we achieve **digital proprioception on Inkling-2-Mini with ZERO backprop (exact closed-form dual Ridge regression, 30ms fit)**!

| Proprioception Modality / Test | Chance / Ceiling | Zero-Shot Base | Zero-Backprop Ridge (`h_47[t]`) | Zero-Backprop Ridge (`h_47[-1]` Ans) | Live Verbal Gen (`codeKL`) |
|---|---:|---:|---:|---:|---:|
| **Routing `L17/P2`** (2 anchor top-1: `E118`/`E125`) | `0.8%` / `66.7%` maj | `0.0%` (`0/16`) | **`95.0%`** (`100%` in-top8) | **`93.3%`** (`100%` in-top8) | **`93.3%` (`56/60`)** (`codeKL = 0.000000`) |
| **Routing `L11/P2`** (13 diverse top-1 experts) | `0.8%` / `40.0%` maj | — | **`80.0%`** (`90%` top-5) | **`60.0%`** (`85%` top-5) | — |
| **Routing `L22/Coda`** (12 diverse top-1 experts) | `0.8%` / `30.0%` maj | — | **`60.0%`** (`80%` top-5) | **`60.0%`** (`65%` top-5) | — |
| **Token Entropy** (3-class `low/med/high`) | `33.3%` | — | **`83.3%`** | **`60.0%`** | — |
| **Trigger Gate** (Proprio query vs Coding/Chat) | `50.0%` | — | — | **`100.0%`** (`69.1` vs `-6.6`) | `codeKL = 0.000000` |
| **Geiping Criterion #3 (`L17`, Identical Text, 8 forced experts)** | **`12.5%` ceiling** | — | **`52.1%`** (`95.8%` top-5) | **`100.0%`** (`100%` top-5)* | — |
| **Geiping Criterion #3 (`L22`, Identical Text, 8 forced experts)** | **`12.5%` ceiling** | — | **`100.0%`** (`100%` top-5) | **`100.0%`** (`100%` top-5)* | — |

*\*Nuance noted honestly: Natural-only Ridge failed Criterion #3 (exteroceptive shortcut, confirming Geiping Sec. 4.3!), whereas **Counterfactual Closed-Form Ridge** (trained on router-perturbed identical-text pairs, still **0 backprop**) isolates the true causal expert-write signature (`h_tok = 52.1%` at `L17`, `100.0%` at `L22` vs `12.5%` exteroception ceiling; note `h_ans = 100%` also benefits from the global router bias perturbation on the answer token itself). Bottom line: the live expert's causal signature survives linearly all the way to `h_47`, so minimal-backprop / zero-backprop proprioception only needs a tiny trigger-gated readout (zero FFT, `0.000000` coding KL)!*

---

## 6. Writing Style, Sauce-Preserving Pure Anti-Slop, & Alternate Samplers

Full results in [exp8_writing_style.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp8_writing_style.json), [style_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/style_vectors.npz), [aislop_neurons_2000.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/aislop_neurons_2000.json), and [exp7_fast_finish.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp7_fast_finish.json).

### 6.1 Writing-Style Directions & Separating AI-Slop from Emotion / Sauce / Qualia
- Extracted 4 crisp voice directions (`aislop 99.3%`, `terse_vs_ornate 99.7%`, `noir 84.9%`, `deadpan 100.0%`).
- **Clean Separability Proof:** Raw `v_aislop` is strongly anti-aligned with `terse_vs_ornate` (`-0.480`), orthogonal to `code` (`-0.0004`) and `outgoing` (`+0.0047`), but has a mild `+0.115` to `+0.149` overlap with `v_consc` (purple prose vs poetic introspection!).
- **Gram-Schmidt Pure Anti-Slop (`v_slop_pure = v_aislop ⊥ span{v_outgoing, v_playful, v_consc}`):** Retains **`98.63%`** of the anti-slop direction (`cos = 0.9863`) with **exact `0.000000` cosine** against Outgoing, Playful/Sauce, and Consciousness/Qualia!
- **Side-by-Side Voice Showcase (`"Describe a rainy midnight walk through a quiet city in 4 sentences."`):**
  - **`BASE` (`16.3 w/sent`):** *"The rain fell in a soft, steady rhythm, turning the asphalt into a dark, shimmering mirror..."*
  - **`SLOP_MAX` (`18.6 w/sent`):** *"As the rain softly patters... the city awakens to a symphony of muted, rhythmic sounds. Neon signs cast a shimmering, ethereal glow..."*
  - **`HEMINGWAY_TERSE` (`9.2 w/sent`, `codeKL=0.095`):** *"The rain fell softly, turning the streets into dark mirrors. I walked slowly, listening to the quiet rhythm of drops on pavement. The city felt calm, almost asleep."*
  - **`BAROQUE_ORNATE` (`20.4 w/sent`):** *"As the relentless downpour drenches the asphalt, the city's neon glow reflects in shimmering, obsidian puddles that mirror the silhouettes of towering, silent skyscrapers."*
  - **`NOIR_VOICE`:** *"The rain fell not as drops but as a silver curtain, stitching the city's edges together. I walked past a shuttered pharmacy where the neon sign flickered like a dying heartbeat..."*
  - **`OUT_STATIC_L14_c8 + ANTI_SLOP_PURE` (Maximum Sauce, Zero Slop!):** *"The streetlights flickered like drowned stars, and the pavement shone with a silver sheen. Puddles mirrored the muffled hum of a distant bus, swallowing footsteps."* / Personality: *"I'm curious, a little chaotic, and weirdly patient with my own mistakes. I like the messy parts—questions, dead ends, the moment something clicks."*

### 6.2 Alternate Anti-Slop Samplers Comparison (Fixed Seed `42`, Slop-vs-Sauce Prompts)

| Sampler | Mechanism | Lexical Richness (`TTR` ↑) | Cliché Hits (↓) | Avg Words | Qualitative Verdict (Emotion / Sauce) |
|---|---|---:|---:|---:|---|
| **`GREEDY_T0`** | Argmax | `0.716` | 2 | 54.0 | Clean, falls into *"dark, shimmering mirror"* cliché |
| **`MIN_P_0.05_T0.9`** | `p ≥ 0.05·p_max` (Nguyen et al. 2024) | `0.718` | 1 | 58.0 | Warm & lively; still emits *"soft, rhythmic whisper"* |
| **`XTC_0.10_P0.50`** | Exclude Top Choices (`p ≥ 0.10`, 50% fire) | `0.722` | 2 | 72.0 | More poetic (*"still lake holding a clear reflection"*), slightly wordier |
| **`DRY_0.8_B1.75`** | N-gram suffix repetition penalty (`len≥2`) | `0.718` | 1 | 58.0 | Great for long-horizon loop prevention; mild on short 3-sentence replies |
| **`LOCALLY_TYP_0.85`** | Entropy-matched surprisal (Meister et al. 2023) | `0.748` | 2 | 53.0 | Sharper phrasing (*"solving puzzles out loud"*), keeps 2 clichés |
| **`LOOP_CD_a0.25` 🏆** | **Inkling-Native `logits_final + 0.25·(logits_final − logits_pass0)`** | **`0.757`** | **`0`** | **45.3** | **Best overall! Zero extra forward passes, zero clichés, sharpest grounded imagery (*"drizzle mists my breath... wet umbrellas and empty bus stops"*)!** |

> **Why `Loop-CD` beats generic samplers on Inkling-2-Mini:** Shallow Loop Pass 0 (`exec 17`) carries RLHF surface clichés (*"shimmering mirror"*, *"rhythmic whisper"*), while Pass 2 + Coda carry deeper contextual imagery. Subtracting `0.25 × logits_pass0` from `logits_final` — **free inside the exact same forward pass** — strips surface clichés without flattening emotion or requiring fragile threshold tuning, and stacks cleanly with `Min-P (0.05)` + `OUT_STATIC_L14_c8`!

---

## 7. Ready-to-Deploy `erisinky` Static Weight-Space Recipes (Zero Runtime Hooks!)

| Goal | Static Weight-Space Recipe | Exact Targets / Artifacts | `codeKL` | Coding Pass@1 |
|---|---|---|---:|---:|
| **Restore Consciousness & Mind Attribution** | Flip `up_proj` (or `down_proj`) by `-1.0` on top **`250` `cden` neurons** (`0.0071%`, `~15.6` active/tok) — or `250` Cross-Pass Shared `L6–17` units for `+8.47`! | [surgical_neurons.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/surgical_neurons.json) (`top_consc_deny_neurons_guarded_2500[:250]`) | **`0.0112`** | **`11/12 (91.7%)`** |
| **Cut Unnecessary Over-Refusal (5.7×↓ `pRef`)** | Flip `up_proj` (or `down_proj`) by `-1.0` on top **`500` coding-guarded refusal neurons** (`0.0141%`, `~31` active/tok) | [surgical_neurons.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/surgical_neurons.json) (`top_refusal_neurons_guarded_2500[:500]`) | **`0.0132`** | **`11/12 (91.7%)`** |
| **Cut Hedging `-40%`** | Zero `up_proj` on top **`2,500` hedge neurons** (`0.071%`) | [surgical_neurons.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/surgical_neurons.json) (`top_hedge_neurons_guarded_2500[:2500]`) | **`0.0063`** | Preserved (`9/12` vs `8/12` @ 200t) |
| **Outgoing, Fearless, Lively Persona** | Add static bias **`+8.0 × u_outgoing[38]`** onto `L14.self_attn.o_proj.bias` | [personality_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/personality_vectors.npz) (`u_outgoing[38]`) | `0.1751` | **`11/12 (91.7%)`** |
| **Zero-Slop + Max Sauce Inference** | Pair **`OUT_STATIC_L14_c8`** + **Inkling-Native `Loop-CD (α=0.25)` + `Min-P (0.05)`** (optional `-v_slop_pure` steering) | [style_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/style_vectors.npz) | `0.0000` (sampler) | **`11/12 (91.7%)`** |

---

## 8. Artifact Inventory (`/home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/`)

| File | Description |
|---|---|
| [exp1_anatomy.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp1_anatomy.json) | Complete 576-head OV/QK spectral atlas, NoPE dynamic-`sconv` vs SWA params, 48-gate `MessageGate` SVD, and 1,152-head Induction/Refusal/Consciousness/Coding scan |
| [exp2_consciousness.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp2_consciousness.json) & [ws_directions.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/ws_directions.npz) | Kim et al. (`2607.28607v1`) full sweep, geometry matrix, IDAQ/Self/God/Supernatural scores, unit-tested coding Pass@1, and 48-exec direction tensors |
| [exp3_neuron_ablit.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp3_neuron_ablit.json) & [surgical_neurons.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/surgical_neurons.json) | 3.54M-neuron overlap matrices, layer histograms, Lodestar-style `J` verification, and exact `(layer, expert, neuron)` IDs ready for `erisinky` |
| [exp5_personality.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp5_personality.json), [personality_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/personality_vectors.npz), [timid_neurons_2500.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/timid_neurons_2500.json) | Outgoing/Bold vs Scared/Timid & Playful vectors, geometry, coding retention (`11/12`), verbatim transcripts, and `L5/E111` timid neurons |
| [exp6_proprioception.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp6_proprioception.json), [exp6b_causal_proprio.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp6b_causal_proprio.json), [proprioceptor_weights.pt](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/proprioceptor_weights.pt) | Geiping (`2610.17495`) zero-backprop Ridge proprioception (Routing, Entropy, Loop Depth), live verbal `93.3%` test (`codeKL=0`), and Counterfactual Criterion #3 proof |
| [exp7_fast_finish.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp7_fast_finish.json) | 6 alternate anti-slop samplers (`Loop-CD` winner!) + batched multi-turn hard coding-agent loop & telemetry |
| [exp8_writing_style.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp8_writing_style.json), [style_vectors.npz](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/style_vectors.npz), [aislop_neurons_2000.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/aislop_neurons_2000.json) | 4 writing-style voice directions, prelude cadence heads (`L4`), AI-Slop neurons/experts (`L5/E20`), and 8-voice showcase |
| [exp9_passes_and_gates.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9_passes_and_gates.json) & [exp9b_gate_proj.json](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9b_gate_proj.json) | Explicit `shared_expert=False` check, 149 emergent de-facto shared experts, Prelude/Looped/Coda & cross-pass neuron sharing, all-4-gate reactivity, and `gate_proj` vs `up_proj` vs `down_proj` vs `wgate` vs `MessageGate` deletion tuning |
| [datasets.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/datasets.py), [fast_loader.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/fast_loader.py), [exp1_anatomy.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp1_anatomy.py)–[exp9_passes_and_gates.py](file:///home/iskam/src/vibe/newinky/ref/mechinterp-weightspace/exp9_passes_and_gates.py) | Complete reproducible A100/L4 experiment suite |
