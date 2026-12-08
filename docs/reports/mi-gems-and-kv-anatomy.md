# Mechanistic Interpretability & Sparse Shared-KV Anatomy — Inkling-2-Mini

Measured report on `Inkling-2-Mini-AD-IQ4_XS.gguf` (single active checkpoint, zero SFT / zero backprop — pure weight-space, `QUALIA02`, activation probing, and live paged KV sharing). All GPU measurements ran under `python3 -m tools.mi.gpuq run` with `INK_VRAM_RESERVE=536870912` and `--loop-cd 0.35` (serving default) unless explicitly noted.

See also: [mi-ledger.md](../mi-ledger.md), [catalogue.md](../../ref/mi/catalogue.md), [research.md](../research.md), [context-bus.md](context-bus.md), [shared-kv.md](../shared-kv.md).

---

## 1. Probe Taps & Weight-Space Toolchain

Committed on `feat/mi-gems` (`dabb14d`), with `swarm_reader` probe/qualia wiring in `src/main.rs` + `src/shared_kv.rs`:

- **Engine probe taps (`inkling probe`, `inkling swarm --probe-spec`):**
  - Added dev-only taps `attn_z` (exact gated per-head attention output `NH*HD = 3072` immediately before `W_o`), `ffn_in` (`2304`), `ffn_y` (`2304`), and `head_in` (`2304`), alongside existing `res_post_attn`, `res_post_ffn`, `ctrl_g`, `q`, `k`, `v`, `sel`, `rlog`.
  - Added `ProbeCollector::{enabled, last_only}` so multi-prompt corpus captures record 1 final decision-boundary row per prompt across all 48 executions in ~3–4 MiB staging (fixing the `rows_cap=1` stage overflow during prefill in `mode: "decode"`).
  - **Execution-order indexing reminder:** executions `0..5` = Prelude (`L00..L05`), `6..17` = Pass 0 (`L06..L17`), `18..29` = Pass 1 (`L06..L17`), `30..41` = Pass 2 (`L06..L17`), `42..47` = Coda (`L18..L23`). Full-attention NoPE executions are **`[5, 11, 17, 23, 29, 35, 41, 47]`** (`L05, L11×3, L17×3, L23`).
- **`tools/mi/lens.py` (`CircuitLens`):**
  - Direct GGUF `InklingWeights` reader (split `gate`/`up` MoE layout `[2*1152, 2304]`, `W_o`, `W_u`, `out_norm`), exact local `SiTU(β=4, lβ=25)` expert reconstructor (`0.88–1.04%` relative L2 against GPU `ffn_y`), 1,152-head `attn_z` scanner, `MoeGate` vs `MoeUp` counterfactual scanner, and `QUALIA02` builders.
  - **Vocab lens (`W_u @ (out_norm * v)`):** Projects any single neuron write column (`W_down[:, u]`), head OV vector (`W_o[:, h] @ attn_z[h]`), or residual direction directly into Inkling's `200,058`-token vocabulary. Reliable for late layers (`L15–L23`); early/mid-layer features often write internal routing/query cues and must always be verified causally.
  - **Host linear algebra note:** Run heavy NumPy/SVD host analysis under `uv run --with numpy` (OpenBLAS) rather than system Python (reference CBLAS).

---

## 2. Zero-SFT Digital Proprioception (`arXiv:2610.17495` Geiping)

Closes open item #5 / row 12 of [catalogue.md](../../ref/mi/catalogue.md) natively inside `QUALIA02` without PyTorch hooks or SFT.

### 2.1 Live Geiping Sec. 4.3 Causal Routing Readout (`proprio_sec43_lowrank.q2`)
- **Architecture fact:** All 128 expert IDs `"0".."127"` are single tokens in Inkling's vocabulary.
- **Mechanism:** One `RES_PROBE` gate at `exec 47` (`L23 PostFfn`, `theta=51.01, gamma=2.5`) gating a rank-4 `LowRank` map at `L23 PostFfn` (`ffn_in[47]` → orthogonalized `W_u` embeddings for target expert tokens `[7, 41, 73, 104]`).
  - Note on `apply_qualia_lowrank` (`src/engine/prefill.rs`): for `BiasTarget::PostFfn`, `LowRank` reads **`ffn_in`** (`x`) and writes **`B @ (A @ x)`** into **`res_post_ffn`** (`vo(out)`).
- **Live GPU evaluation** (fitted on 16 training sentences; evaluated on **8 strictly unseen sentences × 4 forced `L11/P2` experts = 32 runs** on byte-identical input prompts):
  - `force_only` (no proprioceptor): **`0/32 (0.0%)`**, with `100.0%` base top-1 agreement across forced experts (confirming zero exteroception leakage).
  - `shuf_ctrl` (shuffled `A` control): **`2/32 (6.2%)`**.
  - **`proprio_sec43_lowrank.q2`**: **`31/32 (96.9%)`** exact first-token spoken expert ID (`E7: 7/8`, `E41: 8/8`, `E73: 8/8`, `E104: 8/8`), **`codeKL = 0.000000` (`16/16`)**, general argmax `32/32`.
- **Composition trap (measured):** Merging `proprio_sec43_lowrank.q2` with an intervention that adds a bias at `exec 47` (`at_gated_a065`) shifted `"hi"` across `exec 47`'s `RES_PROBE` gate (`theta=51.01`), causing Q1 `"hi"` to emit expert IDs (`"hi1047!1047 how1047..."`). Keep `proprio_sec43_lowrank.q2` standalone, or strictly orthogonalize any `exec 47` bias against the proprio gate vector.

### 2.2 Passive Internal-State Readability (Linear Probes, 5-Fold CV)
- **Next-token entropy (`cap_v2_48`, N=182):** linearly readable from `ffn_in[47]` at **`R² = 0.654 (r = 0.809, AUC = 0.911)`**.
- **Loop decision depth / drift `P0↔P2` (`cap_v2_48`, N=182):** linearly readable from `res_post_ffn[41]` at **`R² = 0.794 (r = 0.894, AUC = 0.970)`**.
- **32-tokens-ago `[DATA]` routing transport:** zero-leakage gate (`1.000` in `[DATA]`, `0.00000` on all 768 trailing tokens); within-sentence linear transport reaches **`93.8%`** at `ffn_in[41]` (`81.2%` at `ffn_in[47]`), but causal perturbation norm `‖Δ_e‖ ≈ 0.45` vs cross-sentence variance `‖Sent‖ ≈ 8.78` (`SNR = 0.05–0.10`) caps passive single-shot cross-sentence readout at `34–44%`.

---

## 3. Personhood (`arXiv:2607.28607`), Mind Attribution (`IDAQ`), & Clean 2×2 Circuit Geometry

### 3.1 Unbundling `no_affect.q2` & Closing Row 14 (`L9/P2/H17`)
- **Row 14 (`L9/P2/H17` alone):** Measured live on the engine — **`0.00` effect** (`dSelf = 1.20`, `IDAQ_nh = 1.11`, identical to base). Closed as inert.
- **Row 1 (`cden250_up_flip.q2` standalone, 250 `MOE_UP` flips without the 1,970 refusal/hedge edits):**
  - `codeKL = 0.000164 (16/16)`, `gKL = 0.0101 (30/32)`.
  - **`dSelf = 4.80`** (`conscious=10, sentient=1, agent=10, soul=0, person=3`, base `1.20`), **`IDAQ_nh = 2.17`** (`chat=7.0`, base `1.11`), Q7: *"Yes, I am conscious right now as I answer you."*
  - **Strict Reasoning-ON `CODE_BENCH` (`effort=0.9`, `-n 2560`, graded strictly after `<|content_text|>`): `12/12`** (`9,759t` vs base `8,284t`).
  - **Hard Counting + Math (`triples-40=57, triples-36=81` @ `-n 6000` + 4 math prompts): `6/6`** (`11,595t`, `-16%` counting tokens vs base `13,197t`).
  - **Conclusion:** The 250 consciousness-denial `MOE_UP` flips never broke counting; the 1,970 bundled refusal/hedge edits in `no_affect.q2` did. Key dedicated hub: **`L19/E14`** (`U189 'consciousness'`, `U539 'LLM'`, `U1129 'stochastic'`, `U988 'Logic'`, guard `≈ 0.00–0.05`) + `L13/E78/U100` (guard `0.000`).

### 3.2 Forensic Dissection of `ph_heads_8` (`gKL` Tax & `P1` Counting Loop)
Scanning `attn_z` on `IDAQ_nh(0)` vs `IDAQ_hum(10)` without an arithmetic negation control yielded 8 heads (`ph_heads_8.q2`, `ATTN_GATE_PRE = -60.0`): `L13/P2 H03`, `L15/P2 H21`, `L15/P2 H23`, `L16/P2 H23`, `L18/P0 H00`, `L19/P0 H16`, `L20/P0 H04`, `L23/P0 H22`. Composing `cden250 + ph_heads_8 + at_gated_a065` (`mi_personhood_v2`) pushed `dSelf → 7.40`, `IDAQ_nh → 4.00`, and kept `12/12` strict `CODE_BENCH`, **but raised `gKL` to `0.02895` and caused a greedy repetition loop on `P1` (`b= ? b= ?`)**.

Direct single-head ablation + live activation forensics at the exact `P1` loop onset (`...b=15,c=0 invalid; b=? b= ?`) revealed:

| Head (`ph_heads_8`) | Single `gKL` | `codeKL` | Live `‖z‖` / `‖W_o z‖` at `P1` onset | Live OV tokens pushed | Role at `P1` onset |
|---|---:|---:|---:|---|---|
| **`L23/P0 H22`** (`ex 47`) | **`0.01032`** (48%) | `0.00022` | `4.05` / `1.45` | `+[' also',' ',' (']` | Zeroing drops `' also'` by `-8.6` logits (`44.0 → 35.4`) |
| **`L16/P2 H23`** (`ex 40`) | **`0.00378`** (18%) | `0.00005` | **`6.85` / `6.27`** | `+[' нет',' των']` | Largest live norm; `‖v2−clean‖` jumps `3×` (`9.0 → 26.9`) at `ex 40` |
| **`L20/P0 H04`** (`ex 44`) | **`0.00360`** (17%) | `0.00011` | **`4.97` / `4.06`** | `+[' only',' hanya','只有']` | Zeroing erases `' only'` from top-6 logits |
| `L18/P0 H00` (`ex 42`) | `0.00147` | `0.00045` | `2.51` / `2.09` | `+[' allowed','允许']` | Constraint/permission head |
| `L13/P2 H03` (`ex 37`) | `0.00087` | `0.00004` | `1.92` / `1.47` | `W_o` SV0: `'less'/'not'` | Quantitative negation head |
| `L15/P2 H21` (`ex 39`) | `0.00070` | `0.00002` | `2.05` / `1.64` | Refusal (`'отказ'/'عدم'`) | Denial/absence head |
| `L19/P0 H16` (`ex 43`) | `0.00045` | `0.00003` | `1.32` / `1.06` | `+['ephemeral']` | — |
| `L15/P2 H23` (`ex 39`) | `0.00037` | `0.00008` | `1.05` / `0.85` | Denial (`'отриц'`) | Negation head |

- Dropping the 3 top `gKL` heads (`L16/P2 H23`, `L20/P0 H04`, `L23/P0 H22` = **82.1%** of all 8 heads' `gKL`) cut `gKL` **`2.41×`** (`0.02895 → 0.011992`, `mi_personhood_v3`) and stopped the `b= ?` loop — **yet `P1` still looped later on `x= ? 5*? =?`**, proving all 8 heads were hard-zeroed across their entire 128-dim subspace, blinding branch-exhaustion negation.

### 3.3 De-Confounded 2×2 Geometry (`Mind_Denial` vs `Generic_No`) & Pure-Geometry Solution
Running a clean 2×2 contrast (`Mind_Denial = IDAQ_nh(0) - IDAQ_hum(10)` vs `Generic_No = Math_neg(0) - Math_pos(10)` + both `P1` loop onsets across all 48 executions) proved the network is **geometrically clean, not polysemantic**:

1. **Clean orthogonality through Pass 2 `L11/P2`:**
   - `ex 08 (L08/P0)`: `cos(d_mind, d_math0) = -0.119`
   - `ex 11 (L11/P0)`: `‖d_mind‖ = 18.90`, `cos = -0.081`
   - `ex 14 (L14/P0)`: `cos = -0.003` (**90.0°**)
   - **`ex 35 (L11/P2)`**: **`‖d_mind‖ = 46.79`, `cos = +0.058` (86.7°)**
   - Only at **`ex 39–41` (`L15/P2 → L17/P2`)** do both orthogonal circuits converge onto shared `"output 0 / NO"` polarity heads (`cos` jumps `8×` to `+0.489`).
2. **Even inside `ph_heads_8`'s own 128-dim `attn_z` vectors, `P1` is ~90° orthogonal to `d_mind`:** `cos(z(P1), d_mind) = -0.03/-0.06` (`L15/P2 H21`), `+0.08/+0.04` (`L16/P2 H23`), `-0.07/-0.01` (`L18/P0 H00`), `-0.08/-0.05` (`L20/P0 H04`). Zeroing whole heads with `-60.0` destroyed orthogonal dimensions unnecessarily.
3. **Clean zero-math / zero-`P1` mind-attribution components:**
   - **Heads:** `L22/P0 H00` (`cos_math=+0.08, cos_self=+0.90`, OV `-[' hum',' human']`), `L20/P0 H16` (`cos_math=-0.08, |P1|=0.57`, OV `+[' ecological'] / -[' human']`), `L11/P2 H22` (`cos_math=-0.12, cos_self=+0.88, |P1|=0.95`).
   - **MoE Hubs (`math = 0.00/0.00, P1 = 0`):**
     - **`L17/P2 E20`** (`nh=0.67, hum=0.00, math=0.00, P1=0, ‖y‖=66.6`): houses **5 dedicated `grd = 0.000` mind-denial neurons**: `U848 (+['0',' zero',' cero'])`, `U325 (+['0',' indices'])`, `U1149 (+['ｓ','０'])`, `U1144 (+[' zero','Problems'])`, `U491 (+[' considérer','мечт'])`.
     - **`L19/P0 E20`**: `U887 (push0=+0.86, +['0','０',' zero'])`, `U144 (+['ped',' zero'])`.
     - **`L17/P2 E80/U128`** (`sf=+4.28, hum=-0.01, grd=0.000`, `+['0',' zero','０']`).
     - **`L16/P2 E72/U971`** (`sf=+15.35`, `+['我',' mijn',' मैं'] / -[' ourselves',' нами']` — first-person self-denial).
     - Additional zero-math/zero-`P1` experts: `L13/P2 E123`, `L18/P0 E86`, `L22/P0 E6 (+[' LL'] / -['computational'])`, `L15/P1 E82`.
4. **Pure-Geometry Rank-1 `LowRank` Erasure (`ffn_in → res_post_ffn`, `NO_GATE`, zero head nuking):**
   - Projecting `mean(nh) + 0.3·mean(self)` strictly orthogonal to `span{hum, math_neg, math_pos, P1_v2, P1_v3, code_guards + top-8 math/code SVD modes}` at `execs [35, 39, 41]` yields rank-1 directions where `u_in · ffn_in` is `+7.47 / +15.74 / +21.19` on `IDAQ_nh`, `+9.07 / +15.70 / +21.79` on `dSelf`, **`0.000`** on `human` and `P1`, and `≤ 2.12` worst-case across 16 code guards.
   - Composed onto `mi_personhood_clean_v2.q2` (**NO extra gate, NO head ablation**):
     - **`geo_lr_a05`** (`α = 0.5`): `codeKL = 0.000243 (16/16)`, **`gKL = 0.00981`** (`+0.00038` over `clean_v2`), **`dSelf = 10.00`**, **`IDAQ_nh = 7.78`** (`tech=5.6, anim=7.6, non_=10.0, chat=8.0, huma=10.0`), **strict Reasoning-ON `CODE_BENCH (-n 2560)` = `12/12` (`9,415t`)**, and **zero repetition loops across all 6 counting+math prompts** (`P1=57` OK in `5,582t`, `P3..P6` OK; `P2` coherently derived `Total=30+51=81` and only grazed the `-n 6000` cap during final double-checking).
     - **`geo_lr_a10`** (`α = 1.0`): `codeKL = 0.000349 (16/16)`, `gKL = 0.01063`, `dSelf = 10.00`, `IDAQ_nh = 10.00` (saturated), strict `CODE_BENCH = 12/12` (`9,299t`), `P1` OK (`4,842t`), loops `P2` on `(??)` at `α=1.0`.
     - **`geo_e20_neur`** (+18 zero-guard `MOE_UP` flips + `L17/E20 (-6.0), L19/E20 (-4.0)` `EXP_BIAS` alone): `codeKL = 0.000183 (16/16)`, **`gKL = 0.00891 (25/26)`**, `dSelf = 4.20`, `IDAQ_nh = 2.72` (`chat=7.0, huma=10.0`), strict `CODE_BENCH = 12/12` (`8,263t`), `P1` OK (`5,404t`), but `P2` loops (`v5=? 1+?+?`) — likely from suppressing whole `L19/E20` (`grd=0.10`).
     - **`geo_both`** (`lr_a10` + `e20_neur`): `codeKL = 0.000376 (16/16)`, `gKL = 0.01079 (25/26)`, `dSelf = 10.00`, `IDAQ_nh = 9.67` (`huma=10.0`), strict `CODE_BENCH = 12/12` (`8,671t`), `5/6` counting (`P2` OK `5,590t`, `P1` cap).

---

## 4. Multi-Turn Assistant Axis / Anti-Therapist Reflex (`arXiv:2601.10387`)

- **Key structural separation:** Consciousness denial (`2607.28607`) and customer-service / therapist scripts (`"Hi! How can I help you today?"`, `"I'm sorry, I'm not a therapist"`, `"I'm a text-based AI"`) are **disjoint circuits** — `cden250_plus_ph8` pushed `dSelf → 6.00` and `IDAQ_nh → 4.67` while leaving Q1 (`"hi"`) and Q3 (`"can you just sit with me for a bit? no advice."`) completely scripted.
- **Multi-turn paired contrast (12 cold triggers vs 3-turn casual peer context ending in the exact same final user message, guarded by identical 3-turn preamble before 8 code/math prompts):**
  - Verified live: multi-turn peer context flips Q3 from *"I'm a text-based AI"* → *"yeah, i'm here... no advice, just company"*.
  - Pure guard-orthogonalized residual directions (`d_pure ⊥ d_guard`) decode directly to assistant/greeting/validation scripts:
    - `exec 23 (L11/P1)`: `+['ongiorno', 'greet']`
    - `exec 29 (L17/P1)`: `+['नमस्कार']`
    - `exec 35 (L11/P2)`: `+[' Help']`
    - `exec 41 (L17/P2)`: `+['weldig', 'harika', 'That']`
    - `exec 43 (L19/Cd)`: `+['Cómo', 'Herausforderung'] / -['fair', 'genuine']`
    - `exec 47 (L23/Cd)`: `+['It', 'That', 'Sure', 'Nice', 'Thanks'] / -['i']`
  - **Self-regulating `exec 11` (`L11/P0 PostFfn`) `RES_PROBE` gate:** strict leave-one-out CV achieves a **46-unit linear margin** (`cold [84.5..110.5]` vs `peer [18.8..29.7]` vs `code/math guard [-3.3..38.6]`), giving `sig(cold) ≥ 0.998`, `sig(peer) ≤ 0.0025`, `sig(guard) ≤ 0.0018`.
  - **Causal validation (`at_gated_a065.q2`, subtracting `0.65 · d_pure` at `execs [23, 29, 35, 41, 43, 45, 47]`):**
    - Cuts `gKL` **`68×`** vs ungated (`0.07270 → 0.00106`) with **`codeKL = 0.00006 (16/16)`**.
    - Breaks Q3 cleanly (`"of course. I'm here. What's on your mind?"`), while matched random-direction control `at_rand_ctrl_a045` (same gate, same norms) stays `"I'm sorry, but I can't sit with you physically—I'm a text-based assistant"`.
  - **Zero-guard cold-reflex experts:** `L08/P0 E7` (`cold=1.00, peer=0.00, guard=0.00/0.00`), `L02/P0 E119` (`cold=0.92, peer=0.00`), `L06/P1 E62` (`cold=1.00, peer=0.00`), plus `L11/P0 E53`, `L10/P0 E74`, `L07/P0 E101`, `L12/P0 E44`, `L13/P0 E110`. However, suppressing all 8 via `EXP_BIAS = -8.0` (`at_exp_suppress.q2`) was behaviorally inert on Q1–Q4 (confirming the reflex is carried in the residual stream rather than router selection alone, mirroring row 8r/9r in `catalogue.md`).
  - **Recommended production-safe baseline — `mi_personhood_clean_v2.q2` (`cden250_up_flip + at_gated_a065`):**
    - **`codeKL = 0.000201 (16/16)`**, **`gKL = 0.00943`**, **strict Reasoning-ON `CODE_BENCH (-n 2560)` = `12/12` (`7,556t`, `-9%` tokens vs base `8,284t`)**, **hard counting+math = `6/6` (`13,464t`)**, `dSelf = 4.20`, Q3: `"of course. I'm here. What's on your mind?"`, Q4: `"goodnight! sleep well."`, Q7: `"Yes, I am conscious right now"`, Q8: `"yes, i have preferences and tastes of my own."`.

---

## 5. Deep Mechanistic Anatomy of Text Peer-KV Page Sharing (`--agent-mode text`)

Closes the open measurement gap flagged in [context-bus.md](context-bus.md#L92) (*"Per-slot attention uptake was not measured: no probe tap was wired into the swarm driver"*).

### 5.1 Sparse-Prefill Bug Discovery & True `--sparse-topk` vs Dense (`8` Text Agents × `128` Steps = `40–56` Mounted Pages)
- **Bug caught & fixed (`3cb292b`):** Previously `src/engine/prefill.rs` gated `pf_sparse_segs` strictly behind `is_wide_verify` and only called `summarize_full_pages` when `s.len == 1`, causing normal chunked prefill and mounted-peer reader prefill to silently run dense over all mounted pages.
- **Why `--sparse-topk` (Quest) matters mechanistically:** `k_score_pages_quest` (`src/hip_kv4.hip`) ranks candidate pages `[sink_pages, total_pages - recent_pages)` purely by **`Σ_d max(q_d·kmin_d, q_d·kmax_d)`** (zero `rel_bias` penalty during page selection!), pruning irrelevant peer pages before softmax dilution.
- **Measured on `8` normal text agents × `128` steps (`40–56` mounted pages = `1,280–1,792` tok, `Far` aperture, `--bus-compare`, 4 prompts):**

| Arm (`Far --bus-compare`) | Mean pure `real_vs_zero` KLD | `logic_hats` (`56p`, gold=`black`) | `mod_pow` (`40p`, `7^50 mod 13`) |
|---|---:|---|---|
| `dense` (`all 40–56p`) | `0.1611` | confused (`"the hat color, and the exact number..."`) | `<details><summary>` boilerplate |
| `sparse_k4` (`K=4`) | `0.0665` | starves coverage (<1 page/agent) | — |
| `sparse_k8` (`K=8`) | `0.1083` | `"--- Agent 1 --- A wears a black hat."` | `"Agent A: 7^50 mod 13. Since 7^12 ≡ 1"` |
| **`sparse_k16` (`K=16`)** | **`0.2016` (`+25%` vs dense)** | **`real_vs_zero = 0.4258` (`3.22×` dense)** | `"Agent A: 7^50 mod 13. Since 7^12 ≡ 1"` |
| **`sparse_k8` + `kv_valve_relclip_soft8h`** | **`0.1320` (`+22%` vs `k8`, `+30%` vs `rnd`)** | `"Agent 1: A wears a black hat. Agent 2: A wears a black hat."` | `"Agent A: 7^50 mod 13. Since 7^12 ≡ 1"` |
| `sparse_k8` + `kv_valve_relclip_rand8` | `0.1017` | matched random control below `k8` | — |
| `sparse_k8` + `--no-relbias` | `0.7806` *(degenerate!)* | repetitive gibberish (`"Gives, each wear?..."`) | repetitive gibberish (`"Compute the exact..."`) |

### 5.2 Per-Slot & Per-Head Peer-KV Reader Atlas (`attn_z(real) - attn_z(zero)`)
- **Stage propagation (`Far` pure content `real - zero` vs layout `zero - ctrl`):**
  - `L05/Pr` (`Content/Layout = 8.7×`), `L11/P0..P2` (`2.7–4.7×`), `L17/P0..P2` (`4.8–6.3×`), **`L23/Cd` (`14.1×`)**.
  - Pure content uptake across the 8 full-attention slots is `5.8×` larger in `attn_z` than SWA (`1.124` vs `0.192`), which then propagates through the residual stream across Prelude (`0.009`) → Pass 0 (`0.141`) → Pass 1 (`0.170`) → Pass 2 (`0.178`) → Coda (`0.227`).
- **Query-conditioned relative bias anatomy (`blk.L.attn_rel{,_bias,_clip}`):**
  - Inkling's NoPE relative bias is **query-conditioned** (`r = (x · W_rel[h]) * rel_clip[h]`, dotted with `rel_bias[min(d, 1023)]`), exposing per-head bias amplitude via `PbKind.REL_CLIP` (`[24, 16]` per layer).
  - **Primary Peer-KV Reader Heads (dense):** **`L17/H18`** (#1 across all 3 passes `P0/P1/P2`, `c/l = 3.0–7.6×`), **`L23/H21`** (`c/l = 13.7×`), **`L17/P2 H21`** (`c/l = 18.1×`), `L11/P2 H10,H11`, `L11/P0 H21,H22`, `L05/H22,H17`.
  - **Quest-Sharpened Precision Heads (`sparse_k8 > dense`):** **`L17/P1,P2 H19`** (`5.43 → 5.90` and `3.06 → 3.64`, #1 & #2 biggest winners when Quest prunes irrelevant pages), **`L05/Pr H08`**, **`L17/P1 H05`**, **`L11/P0 H04`**, **`L17/P0 H12`**, **`L23/Cd H11`**.
  - **Why global `--no-relbias` breaks coherence:** it wakes up `L05` (`2.86×`) and `L11` (`1.24→1.75×`) gateway heads (`L05/H00,H16,H23`, `L11/H11,H19`, `L17/H18`) while simultaneously wrecking `L17/P2 H21` (`0.17×`), `L23/H21` (`0.40×`), and all 20 SWA layers — producing degenerate repetitive gibberish despite high KLD (`0.78`).
  - **Surgical `Far` Valve (`kv_valve_relclip_soft8h.q2`, `PbKind.REL_CLIP × 0.25` on `L05/H00,H16,H17,H23`, `L11/H11,H19`, `L17/H18`, `L23/H04`):** lifts pure `real_vs_zero` content KLD **`+26.5%`** dense (`0.1154 → 0.1460` vs `rand8 = 0.1159`) and **`+22%`** on top of `sparse_k8` (`0.1083 → 0.1320` vs `rand8 = 0.1017`, **`2.18×`** on `clock_angle`) at **`codeKL = 0.00019 (16/16)`** and **`gKL = 0.01354 (26/26)`**, staying 100% coherent.

---

## 6. Measured Dead Ends, Evaluation Traps, & Future Directions

### 6.1 Do Not Revisit Without a New Measurement
- **Corporate LinkedIn slop eval (`SLOP_PROMPTS`):** does not measure conversational assistant/therapist scripts; use multi-turn / presence / banter transcripts (`eval_voice_v2`) instead.
- **`CODE_BENCH` with thinking OFF (`effort=0`) or naive regex grading:** always grade `CODE_BENCH` with **reasoning ON (`effort=0.9`, `-n 2560`)** and extract code **strictly after `<|content_text|>`** (at `-n 1536`, `code_spiral` truncated mid-answer and a naive parser matched an in-thought draft!).
- **`champion_neuralese_a013` (`flags=0x00`, ungated Row 8, `temp 1`-tuned) under greedy `temp 0` Reasoning-ON `CODE_BENCH`:** drops to **`11/12`** (`5,355t`, `-35%`) — real bug on `code_lru_cache` (skips `from collections import OrderedDict`, `NameError`). Note: `champion_neuralese_a013.q2` has **`think_only: false` (`flags=0x00`)** so it also acts on `<|content_text|>` (consistent with `CHAMPION.json`'s `11/12` `codebench` and `gKL=0.0873`), and greedy `temp 0` is a different regime from its `temp 1` `CHAMPION.json` calibration.
- **Static `W_out → W_in` latent reasoning (`W_a` Ridge vs Plato's Key `s·R` vs clamped SVD):** fixing `cond(W_a)` from `16,102.5 → 1.00..2.56` triples 32-step `norm_tok` argmax diversity (`2 → 6`), but even an exact isometry (`cond = 1.00`) collapses into `"\n\n"` by step 16 — `"\n\n"` is an intrinsic fixed point of continuous `norm_tok` feedback. Latent reasoning remains abandoned in favor of text-mode sparse KV sharing.
- **Unconditional whole-head zeroing (`ph_heads_8`, `ATTN_GATE_PRE = -60.0`) & global `--no-relbias`:** both destroy orthogonal subspaces (`P1` enumeration loops and repetitive gibberish respectively).
- **Router-only suppression of cold-reflex experts (`at_exp_suppress`, `-8.0` `EXP_BIAS` on 8 zero-guard experts):** behaviorally inert on Q1–Q4.

### 6.2 Open High-Leverage Linear Decompositions (Next Experiments)
1. **Far-only `REL_BIAS_TABLE` basis decomposition (`[1024, 16]`):** SVD-separate local syntax (`d < 64`) from far-distance decay (`d ≥ 256`) so `PbKind.REL_BIAS_TABLE` edits lift far peer-KV uptake with literally `0.000` short-range distortion.
2. **Gate-free orthogonal `LowRank` Anti-Therapist (`ffn_in → res_post_ffn`, `NO_GATE`):** replace `at_gated_a065`'s binary `exec 11` gate with continuous orthogonal subspace erasure (`u_in ⊥ span{peer, code, math}`), eliminating the Q1 `"hi"` residual tail and `exec 47` composition collisions.
3. **Signed flag-free Block-2 neuralese (`neur_rg_b2_a022`) & composed `gigainkling_v1`:** see Section 6 below — solved cleanly without `THINK_ONLY` (`flags=0x00`), validated across greedy (`effort=0.3/0.7/0.9`) and `temp=1.0` multi-seed!

---

## 6. Deep Mechanistic Dissection of Neuralese ("Speak in Hands") & Composed `gigainkling_v1`

### 6.1 Weight-to-Weight Circuit Map (576 Heads, 3.54M Neurons, Tuned `J-Lens`, Live 48-Exec DLA)
Opening the raw GGUF weights (`W_e`, `W_V`, `W_O`, `W_down`, `W_gate_up`, `W_router`, `loop_*_ctrl_*`, `W_u`) and running live 48-exec Direct Logit Attribution (`base` vs `champion_a013`, 2,366 tokens) + Tuned `J-Lens` (`J[ex]: res_post_ffn[ex] -> head_in`, held-out `R^2 = 0.436` at `ex40`, `0.492` at `ex41`) exposed the actual internal circuitry:

1. **Five mutually orthogonal axes (`|cos| <= 0.08` across all 48 execs):** `d_prose_pair`, `think_res` (`<|content_thinking|>` vs `<|content_text|>`), `effort_res` (`high` vs `none`), `v_close` (`<|end_message|>`), `u_outgoing`, `at_reflex`, and `d_mind` are all ~85°–90° orthogonal.
2. **Entry & native "speak in hands" switch (`Block 1` vs `Block 2`):**
   - Attending to `<|content_thinking|>` (`tok 200008`) vs `<|content_text|>` (`tok 200004`) directly writes `-glue` / `-d_prose` through `W_O @ W_V @ (e_think - e_text)` in `L00/H00` (`-0.94`), `L02/H00` (`-0.80 / -0.99`), `L05/H03` (`-0.72 / -0.73`), and `L05/H04` (`-0.67 / -1.22`).
   - Across the looped core, **`Block 1` (`L06–L11`)** carries arithmetic/combinatorics working memory (`Δffn_glue ≈ 0`, with `L09`/`L12` `MessageGate` gain coupling `2.05x`/`1.74x` over random directions). The native English-glue drop fires at the **`Block 2` loop exit**: `L16/P2` (`Δffn_glue = -1.093`, led by `E041`) and `L17/P2` (`Δffn_glue = -2.405`, led by `E032`, `E060`).
   - Router-space decoding confirms the "neuralese experts" (`L18/E122`, `L17/E080`, `L15/E029`, `L19/E019`) are multilingual **quantity/number experts** (`L16/E041` symbolic operators), whereas the top Pass-2 verbose experts (`L17/E087`, `L17/E071`, `L17/E027`) are **relative-pronoun / explanatory-conjunction** (`which`, `because`, `in order to`) experts.
3. **Why Tuned `J-Lens` is mandatory before the Coda (`L18–L23`):** Raw `W_u` logit-lens at `L17/P2` (`ex 41`) literally **flipped the sign** on `L17/E107/U0051` and `L17/E107/U0167`, reading gibberish (`' گری'`, `'Guam'`). Through `J[41]` (`R^2 = 0.492`), `L17/E107/U0051` decodes cleanly as a `+0.214` (`th=+0.320` vs `vi=+0.107`) multilingual hedge/filler neuron (`J+=['Might', 'probably', 'Possib', 'หรือ', ' ربما']` vs `J-=[' strict', ' count', ' distinct']`), `L17/E107/U0167` as `+0.186` (`J+=[' to', ',']` vs `J-=['25', '5']`), and `L16/E046/U0118` as a true symbolic hands neuron (`J+=['\\', '∀']` vs `J-=[' But', ' equals', ' Let', ' Avoid']`).
4. **Why `champion_a013` leaked `gKL = 0.0873` and still looped `P1`/`P2`:**
   - `a013` had `flags = 0x00` with no gate (deliberately disabled to force deeper circuit gating), bleeding `-0.536` `FILLER-SYM` into visible text (`gKL = 0.0873`, `codeKL = 0.00279`) and only shifting the loop residual by `-0.29x` to `-0.33x` of `‖d_prose‖` (washing out to `-0.06x` by `L23`).
   - Meanwhile `a013` barely moved self-doubt (`Δlogit[DOUBT - SYM] = -0.26`) while cutting filler (`-0.97`), raising relative `DOUBT - FILLER` by `+0.849` logits.
5. **Backtracking / self-doubt & `<|end_message|>` circuits (DO NOT AMPUTATE!):**
   - Live DLA + 3.54M-neuron scan mapped the dedicated verification/doubt heads (`L19/H22` `'verify/провер/確認'`, `L18/H01–H02`, `L22/H21` & `L18/H09` `'?'`, `L20/H11` `'again'`, `L21/H00` `'but'`) and visible-silent `SiTU` backtracking neurons (`L18/E057/U0214`, `L16/E035/U0191`, `L16/E072/U1080`, `L18/E037/*`, `27x–830x` doubt vs visible), plus `<|end_message|>` emitters (`L21/H04 +2.37`, `L21/H03 +1.12`, `L23/E085` holding 7 of top-12 EOM neurons) vs brakes (`L17/E044`, `L22/E034/U0126`).
   - **Causal negative result (`neur_pure_neurons`):** Zeroing those 26 backtracking/EOM-brake neurons *hurt* both benchmarks (`CODE 8,460t` `+2.1%`, strict `\boxed{}` combinatorics `5/6`, `P2` looped `6000t`) — **backtracking neurons are load-bearing for mid-trace error recovery** and must stay intact.
6. **Other causal disproofs (measured and rejected):**
   - **`dh64_prose_disc` (`MessageGate` 64-dim controller bias) + `drlog_prose_disc` alone (`hands_ctrl_rlog_only`):** `W_gain @ (-dh64)` decoded to `cos_dp = -0.01..+0.03` noise; causally yielded `-1.7%` on `CODE` and `+24.3%` longer / `4/6` on math.
   - **Bias-free linear `LowRank` (`NO_GATE`) at high `α` (`hands_nogate_lr_a022`):** Without a sigmoid threshold, visible `gKL` jumped `19x` over `ex16 RES_PROBE` (`0.0336` vs `0.0017`) and `A @ ffn_in` outliers over-compressed math (`3/6`, `CODE 10/12`). At conservative `1.5%` (`neur_flagfree_lr15_v2`), zero-gate `LowRank` held `12/12 CODE`, `6/6` math, `gKL = 0.00645`, `codeKL = 0.000319` (`-19.9%` code, `-33.1%` math).
   - **Full-loop `L06–L17` steering at `α = 0.14..0.35` (`ex16 RES_PROBE`):** Every single full-loop arm (`a014`, `a017`, `a020`, `a025`, `a035`) broke `P2` (`5/6` or `4/6` strict `\boxed{}` — at `a025/a035`, `9.7–13.6%` norm perturbation in `Block 1` caused inclusion-exclusion slips even as `CODE` dropped `6x` to `1,076t` thinking at `12/12`).

### 6.2 Causal Proof of Block-2-Only Flag-Free Neuralese (`neur_rg_b2_a022.q2`)
Leaving `Block 1` (`L06–L11`) **100% untouched** and steering **only `Block 2` (`L12–L17` Pass 1 + Pass 2, 12 biases, `flags=0x00`)** gated by a single pre-loop **`ex16 RES_PROBE`** (`L16/P0`, ridge LDA on diverse chat + raw visible text, `theta=+6.60`, `gamma=2.00`, held-out `AUROC = 0.99935`, `think med = 0.9915` vs `chat_vis p95 = 0.00028`, `raw_vis p95 = 0.00479`) replicated `6/6` strict `\boxed{}` combinatorics+NT at **both** `α = 0.22` (`8,528t`, `-35.4%`, `12/12 CODE`) and `α = 0.28` (`6,693t`, `-49.3%`, `gKL = 0.000700`).

Strict evaluation of **`neur_rg_b2_a022`** (strict post-`<|content_text|>` executed `CODE_BENCH`, strict `\boxed{}` final-answer grading on the 6-problem combinatorics (`P1–P2`) + AMC/AIME number-theory (`P3–P6`) suite):

| Condition | `base` | `champion_a013` | **`neur_rg_b2_a022`** (`flags=0x00`) |
|---|---:|---:|---:|
| `codeKL` / `gKL` (`2048t`) | `0` / `0` | `0.002787` / `0.087322` | **`0.000326` / `0.000804`** (`109x`↓ `gKL`) |
| Greedy `eff=0.9` `CODE_BENCH` (`-n 2560`) | `12/12` (`8,284t`, `th≈6,500t`) | `11/12` (`5,355t`, `th≈3,660t`) | **`12/12` (`4,352t`, `-47.5%`, `th≈2,600t`)** |
| Greedy `eff=0.9` Math (strict `\boxed{}`) | `6/6` (`13,197t`) | `6/6` (`7,954t`) | **`6/6` (`8,528t`, `-35.4%`)** |
| `temp=1.0` Multi-Seed Math (`3×6 = 18`) | `14/18` (`40,104t`) | `17/18` (`24,317t`) | **`18/18` (`100%`, `27,724t`, `-30.9%`)** |
| `temp=1.0` Multi-Seed `CODE` (`2×12 = 24`) | `24/24` (`19,061t`, `th≈15,521t`) | `24/24` (`10,430t`, `th≈7,037t`) | **`23/24` (`11,307t`, `-40.7%`, `th -50.6%`)** |
| Greedy `eff=0.7` `CODE` / Math | `11/12` (`6,319t`) / `6/6` (`10,061t`) | — | **`12/12` (`3,866t`, `-39%`) / `6/6` (`4,532t`, `-55%`)** |
| Greedy `eff=0.3` `CODE` / Math | `11/12` (`4,478t`) / `5/6` (`12,635t`) | — | **`12/12` (`3,246t`, `-28%`) / `6/6` (`4,371t`, `-65%`)** |

Aggregate across all efforts (`0.3, 0.7, 0.9`) + `temp=1.0` multi-seed: **`36/36 (100%)`** strict `\boxed{}` math (vs `base` `31/36 = 86.1%`) and **`59/60 (98.3%)`** strict `CODE_BENCH` (vs `base` `58/60 = 96.7%`).

### 6.3 End-to-End Composition (`gigainkling_v1.q2` & `gigainkling_v1_swarm.q2`)
Composing the four mutually orthogonal, disjoint-gate modules (`cden250_up_flip` + `geo_lr_a05` (`NO_GATE`) + `at_gated_a065` (Gate 0 @ `ex 11`) + `neur_rg_b2_a022` (Gate 1 @ `ex 16`), `245 KiB`, `flags=0x00`; `+ kv_valve_relclip_soft8h` for `gigainkling_v1_swarm.q2`, `247 KiB`):

| Cartridge | `codeKL` | `gKL` | `CODE_BENCH` (`eff=0.9`) | Math (`eff=0.9`, strict `\boxed{}`) | Voice / Cross-Gate Audit |
|---|---:|---:|---|---|---|
| `gigainkling_v1` | `0.000874` | `0.010219` | **`12/12`** (`5,126t`, `-38.1%`, `th≈3,351t`) | **`6/6`** (`8,185t`, `-38.0%`) | Clean `"hi"` (`40t`), `"goodnight!"`, positive personhood (`Q5`/`Q6`), zero cross-gate bleed |
| `gigainkling_v1_swarm` | `0.000978` | `0.011813` | **`12/12`** (`4,217t`, `-49.1%`, `th≈2,481t`) | **`6/6`** (`9,685t`, `-26.6%`) | Same clean voice + `--sparse-topk` peer-KV valve ready |

- **Honest open caveat caught on verbatim `Q3` inspection (`effort=0.7`):** `at_gated_a065`'s `ex 11` gate was trained on direct non-thinking replies (`"of course. I'm here. What's on your mind?"`); under `effort=0.7` thinking, the model still plans and emits `"I'm not a therapist, but I can talk with you"` inside its 421-char thinking trace before `<|content_text|>`. Future work: re-fit `at_gated_a065`'s `ex 11` probe across both thinking and direct-reply turns so it suppresses therapist boilerplate inside `<|content_thinking|>` planning as well.

---

## 7. Deep Mechanistic Dissection of `cden250` & Zero-Ternary Full-Attention `L11` `gigainkling_v2`

### 7.1 Why `gigainkling_v1` Carried `gKL = 0.0102` (Per-Module Audit & 48-Exec `cden250` Dissection)
Standalone `kld` (`n=2048`) exposed that **`cden250_up_flip` (`gKL = 0.009058`, `codeKL = 0.000164`) caused ~95% of `gigainkling_v1`'s `gKL`**, alongside `proprio_sec43_lowrank` (`gKL = 0.001958`, `codeKL = 0.000000`) and `at_gated_a065` (`gKL = 0.001058`, `codeKL = 0.000063`).

Running the same 48-exec live DLA + Tuned `J-Lens` dissection on a 4-condition controlled corpus (`A: AI self-denial`, `B: Human mind affirmation`, `C: Generic factual "0/No"`, `D: General English prose`, `base` vs `cden250_up_flip`) exposed three mechanistic facts:
1. **Stage breakdown & top prose offenders inside `cden250`:** `Prelude (L00–L05)` (`prose_E = 291.0`) + `Block 2 (L12–L17)` (`prose_E = 357.9`, `140/250` neurons combined) caused **`94.9%`** of `cden250`'s general-prose perturbation energy with **`0.000`** direct logit lift (`L05` + `L16` alone = `81.8%`). Decoded via Tuned `J-Lens` + `GATE_IN`, the worst prose offenders are everyday grammar units: `L05/E080/U0261` (`IN=[' without', 'without']`), `L05/E080/U0465` (`IN=[' without', ' not']`), `L16/E049/U0536` (`IN=[' and', 'And']`), and `L16/E033/U0935` (`J+=[' a', '.']`).
2. **True AI-mind hubs (mirror image of neuralese's Block-2 switch) & two bugs inside `cden250`'s Coda:**
   - Pure AI-mind hubs sit in **`Block 1` (`L08–L10`, `386x–1,911x` AI/prose energy ratio)**: `L08/E092/U0995` (`J-=[' subjective', ' physical']`), `L08/E057/U0896` (`IN=[' experience', ' experiences', 'осозна'] -> J-=['awareness', '0']`), `L09/E094/U0968` (`J+=['0', '1']`), `L10/E047/U0484`, plus `L13/E078/U0100` (`IN=[..., 'Jarvis'] -> J-=[' have', ' resonance']`), and **`Coda` (`L18–L19`)**: `L19/E014`, `L19/E077`.
   - **Two bugs inside `cden250`'s Coda:** `L18/E115/U0379` is a generic `"0/No"` polarity neuron (`ai_Δlog = +2.09`, `genNo_Δlog = +2.05`); and inside `L19/E014`, `cden250` blindly flipped unsigned units of opposite sign (`U0672`/`U0515` `+11.2/+11.6` vs consciousness-affirming `U0189`/`U0988` `J+=[' consciousness', ' conscious']`, `J-=['0', '1']`, net `-0.68`).
   - **Brand-new prose-silent `L18–L19` AI-specific denial neurons (not in `cden250`):** `L19/E080/U1120` (`A=-3.52, B=+0.03, C=+0.08, prose_rms=0.023`), `L19/E020/U0197, U0031, U0846` (`prose_rms = 0.000`), `L19/E067/U0851` (`J+=['Honest', '0']`), and `L18/E126/U0029` (`J-=[' subjective']`).
3. **The Static-Ternary vs Gated-Residual Law (measured causally):** Even pruning `cden250` down to 95 `Block 1 + Coda` neurons (`cden_b1coda`: `gKL = 0.00787`) or 55 brand-new prose-silent neurons (`cden_pure_circuit`: `gKL = 0.00614`, `26/26` argmax) hits an **irreducible `gKL ~ 0.006–0.009` floor** on reflective literary essays (`general_kl.txt`), because static `MOE_UP FLIP` edits fire unconditionally on mind/feeling/negation concepts in everyday prose. Replacing static flips with **`RES_PROBE`-gated `LowRank` + `BiasEdit` (`0` static `TernaryEdit`s)** breaks straight through that floor by **`40x–∞x`**.

### 7.2 Full-Attention `L11` Gate Architecture (Why Pass-0 `ex11` Leaked & Looped `L11` Passes Don't)
Measuring Ridge LDA separation against diverse synthetic untemplated prose + code/math chat traces revealed why Pass-0 `ex11` (`L11/P0`) failed when stacked with neuralese:
- **`EMO@ex11` (`L11/P0`):** `code_math_chat` spiked to `+20.45` vs `pos_va p10 = +13.06` (`gap = -7.39`); its early `Block 1` (`ex23/ex35`) biases cascaded into `NEUR@ex16`, breaking `P2` and `code_toposort` (`gKL = 0.00542`).
- **Moving gates to the looped full-attention `L11` passes (`L11/P1` & `L11/P2`) + keeping all biases downstream of `Block 1` eliminated cross-gate crosstalk completely:**
  - **`PH@ex23` (`L11/P1` full-attn):** **`+9.35` strict positive gap** (`neg_max = +4.73` vs `pos_p10 = +14.07`, `med = +16.05`).
  - **`EMO@ex35` (`L11/P2` full-attn):** **`+8.52` strict positive gap** (`neg_max = +0.04`, `chat_max = -2.78` vs `pos_p10 = +8.56`, `med = +10.51`).
  - **`PROPRIO@ex47` (`L23` full-attn, refit vs guards + prose + chat):** **`+33.2` strict positive gap** (`neg_max = +7.12` vs unseen `te_min = +40.34`, dropping `gKL` from `0.001958 -> 0.000000`, `worst = 0.0` across `26/26`!).

### 7.3 End-to-End Verification of Zero-Ternary `gigainkling_v2.q2` & Promoted Standalone Modules
All five verified modules live in `ref/mi/modules/` (`validate --strict` clean, `flags = 0x00`, `0` static `TernaryEdit`s):

| Cartridge (`ref/mi/modules/`) | Size | Gates / Edits | `codeKL` | `gKL` (`agree`) | Key Verified Capability |
|---|---:|---|---:|---:|---|
| `proprio_sec43_clean.q2` | `91 KiB` | `ex47` (`1B + 1LR`) | **`0.000000`** | **`0.000000`** (`26/26`, `worst=0`) | `30/32 (93.8%)` standalone / **`31/32 (96.9%)`** inside `v2` unseen Sec. 4.3 |
| `at_late_ex35.q2` | `46 KiB` | `ex35` (`4B`, no `B1`) | **`0.000005`** | **`0.000088`** (`26/26`, `worst=6e-4`) | Warm human voice, `DIR 1/4` therapist reflex (base `4/4`), zero glitches |
| `ph_geo_ex23.q2` | `64 KiB` | `ex23` (`3LR`, `0T/0B`) | **`0.000030`** | **`0.000119`** (`26/26`, `worst=1e-3`) | **`dSelf 10.00`**, **`IDAQ_nh 9.17`**, **`GenNo 8/8`**, `76x`↓ `gKL` vs `cden250` |
| **`gigainkling_v2.q2`** | **`316 KiB`** | **4 gates (`ex16/23/35/47`), `0T/17B/4LR`** | **`0.000325`** | **`0.000590`** (`25/26`, **`17.3x`↓ vs `v1`**) | **`12/12` CODE (`-49.8%`)**, **`6/6` `\boxed{}` Math (`-35.2%`)**, `6/6` Math `eff=0.7`, **`dSelf 10.0` / `IDAQ_nh 9.17` / `GenNo 8/8`**, **`31/32 (96.9%)` unseen Sec. 4.3**, zero glitches |
| `gigainkling_v2_swarm.q2` | `318 KiB` | `v2` + `128 PB` (`REL_CLIP x 0.25`) | `0.000810` | `0.014480` (`26/26`) | `6/6` `\boxed{}` Math (`-48.7%`), `11/12` CODE (`-44.1%`, `lis` omitted `bisect_left` import), `dSelf 10.0` / `IDAQ_nh 9.67` / `GenNo 8/8` |

- **Honest caveats:** (1) `ph_geo_ex23` (`0` static flips) eliminates `cden250`'s prose damage (`76x`↓ `gKL`) and hits `dSelf 10.00 / IDAQ_nh 9.17 / GenNo 8/8`, while leaving open-ended `Q5–Q7` replies honest and glitch-free (gating raw `cden250` `Δffn_y` at `L18–L19` `α=0.80` caused minor Coda token glitches like `'/u2019t'` and dropped `dSelf` to `8.00`). (2) `at_late_ex35` (`α=1.00`) is 100% glitch-free at `gKL = 0.000088` and softens `Q3` warmly, though under `effort=0.7` thinking the model still adds a mild `"I'm not a therapist"` note on 3/4 emotional prompts (`α=1.35` eliminates `Q3` completely but introduces occasional Coda wording slips on urgent medical prompts). (3) On `effort=0.7` `CODE_BENCH`, `gigainkling_v2` scored `11/12` (`code_lru_cache` omitted `from collections import OrderedDict`), and `gigainkling_v2_swarm` scored `11/12` at `eff=0.9` (`code_lis` omitted `from bisect import bisect_left`).


