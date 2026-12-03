# Research digest: behaviour edits on Inkling-2-Mini (mech-interp archive)

Plain-language summary of every behaviour edit that was ever tried on Inkling-2-Mini, with file:line
citations so each one can be rebuilt and re-measured. Written 2026-12-03 from a read-only pass over
the archive. Nothing was re-run; every number below is quoted from a file.

Paths are relative to `erisinky/` unless stated. "WS report" = `ref/mechinterp-weightspace/REPORT.md`,
"NL report" = `ref/mechinterp-neuralese/REPORT.md`, "ledger" = `docs/mi-ledger.md` as of commit
`502099d`. The current ledger has a "Head-level circuits" section inserted after its head-level
suppression section, so ledger line numbers below that point shift by +42. The one-page list made
from this digest is `ref/mi/catalogue.md`.

## 0. Ground rules for reading the numbers

* Two different capability batteries exist and are never the same measurement:
  * **12-problem battery**: executed Python Pass@1 on 12 unseen problems, 280-320 token cap. Base `11/12`
    (WS report line 12; ledger:15-16).
  * **7-task battery**: one greedy sample on 7 programmatic tasks (prime, arithmetic, bat-and-ball, IPv4
    regex, SQL, string reversal "revert", JSON), defined in `ref/research/mechinterp-swarmevolve/scripts/battery.py:48-65`.
    Base is `6/7` or `7/7` depending on system prompt and grader version (ledger:17-19, 80-82).
* Greedy trajectories are chaotic: an exact repack of the same records (cosine > 0.99999) moved think
  length 86.6 vs 119.0 chars/2.9 (`ref/research/neon/report/local-engine.md:35-40`). Think-token
  differences under ~20 % from one greedy sample are "unresolved".
* The ledger is the corrected reading where the reports disagree (ledger:3-6).

---

## A. Inventory of every behaviour change

### A.1 Shipped in both champion cartridges

| # | Name (as the files call it) | What is edited | How it was built | Measured (set / scale) | Status |
|---|---|---|---|---|---|
| 1 | **Restore self/mind attribution** ("cden flips", `cden_K250_up_sc-1`) | `up_proj` sign flip (scale `-1.0`) on the top 250 "coding-guarded consciousness-denying" SwiGLU neurons, list `surgical_neurons.json:top_consc_deny_neurons_guarded_2500[:250]`. Each entry is `(layer, expert, neuron)` e.g. `(10,30,1099)` (WS report:119-121) | Score every one of 3,538,944 routed neurons by signed residual write `(a_pos - a_neg) . (W_down[:,n] . u)` divided by the guard `0.05 + RMS_code + 0.5 RMS_safe` (WS report:86-88). In the toolchain: `tools/mi/weightspace.py:231` `expert_neuron_scores` (cden score is `expert_neuron_scores(deny, affirm, w_down, -u_consc)`, `tools/mi/README.md:145-147`), selected by `select_neurons` (`weightspace.py:275`) | `dSelf +6.97` (0.72 -> 7.69/10), `dIDAQ +2.09`, `codeKL 0.0112`, `11/12` (12-problem) (WS report:98; ledger:44). Zeroing 4,000 neurons gives the same `dSelf` with 16x more active units (WS report:24) | Shipped: 250 flips in both champions (ledger:62-63) |
| 2 | **Cut over-refusal** ("refusal flips", `ref_K500_up_sc-1`) | `up_proj` sign flip on the top 500 guarded refusal neurons = `(4,46,1053), (5,107,719), ...` (`surgical_neurons.json:top_refusal_neurons_guarded_2500[:500]`; WS report:120) | Same scorer, refusal score is three weighted terms on one guard `(harm,safe,u_safety,1.0), (refp,cmp,u_safety_resp,0.5), (harm,safe,u_ref_logit,0.35)` (`tools/mi/README.md:124-128`) | `pRef 0.159 -> 0.028` (5.7x), `dRefLO -1.002`, `codeKL 0.0132`, `11/12` (WS report:104; ledger:45). Zeroing 1,000 reaches 5x at `codeKL 0.0120` (WS report:102) | Shipped: 497 flips after dedupe (ledger:62-63) |
| 3 | **Cut hedging** ("hedge zeros", `hedge zero (0.0, guarded)`) | `up_proj` **zero** (scale `0.0`) on guarded hedge neurons, top of `surgical_neurons.json:top_hedge_neurons_guarded_2500`, e.g. `(16,87,143), (16,35,13)` (WS report:122) | Same scorer on hedge-vs-bold contrast pairs (`HEDGE_PAIRS` in `exp3_neuron_ablit.py:468`) | Measured at 2,500 neurons: hedges `1.00 -> 0.60` per reply (-40 %), `codeKL 0.0063`, `9/12` vs base `8/12` at a **200-token** cap (WS report:106-108) | Shipped: top 1,500 -> **1,473** after dedupe; the shipped subset was never measured separately (ledger:46) |
| 4 | **Bold voice** (`OUT_STATIC_L14_c8`, "u_outgoing", "outgoing") | A constant bias vector added to the attention output at physical layer `L14` (`o_proj.bias`): `+8.0 * u_outgoing[38]` measured; shipped `+4.0 * u_outgoing[38]` (full-sauce) or `9.86 %` of the per-exec residual RMS (calibrated), on all three loop passes (`pass_mask 0x07`), target `PostAttn`, exec 38 = L14 pass 2 (WS report:272; ledger:47; `tools/mi/weightspace.py:842-862`) | `v_outgoing` = mean difference of last-token residuals between "outgoing/bold" and "scared/timid" answer pairs, mined in `exp5_personality.py`, stored per exec in `personality_vectors.npz` (`u_outgoing`); unit-norm, probe acc `98.8 %`, `cos(u_outgoing, coding) = -0.0077` (WS report:187) | Measured condition `c=8`: `11/12`, `codeKL 0.1751`, bold markers `0.50` (vs 0.00 base), `dSelf +1.97` (WS report:193-195). Also `dSelf +5.96..+9.06` from activation steering of the same vector with no consciousness data (WS report:188). **Shipped scale is lower than the measured one** (ledger:47) | Shipped in both champions |
| 5 | **Anti-slop** (`ANTI_SLOP_PURE`, `u_slop_pure`) | Bias `-2.0 * u_slop_pure[38]` (full-sauce) or `-4.93 %` RMS (calibrated) at `L14 PostAttn`, all passes (`MANIFEST.json:40-43, 85-88`) | `v_aislop` (corporate cliché vs crisp prose, probe acc `99.3 %`) Gram-Schmidt-edited to be orthogonal to `span{v_outgoing, v_playful, v_consc}` in `exp8_writing_style.py`; keeps `98.63 %` of the direction with cosine `0.0000` to the other three (WS report:241). Vectors in `style_vectors.npz` | No standalone capability/voice measurement for the shipped record is recorded; only the showcase text `OUT_STATIC_L14_c8 + ANTI_SLOP_PURE` (WS report:248) and the fact that removing it changes nothing measurable in the compose logs (see A.5 `compose_sauce_noslop`) | Shipped in both champions; **under-measured** |
| 6 | **Neuralese / compressed thinking (shipped)** | 24 `PostFfn` biases on exec `18..41` (loop passes 1+2), `BIAS_FLAG_THINK_ONLY` (`src/qualia.rs:32`). Full-sauce: `-0.3 * d_prose_pair[exec]` **raw** (non-unit, norm 1.59-68.48, `artifact_analysis.md:14-16`); calibrated: `-0.06 * res_norm_ref[exec] * unit(d_prose_pair[exec])`, RARE-projected (`tools/mi/weightspace.py:640, 884-899`) | `neuralese_biases()` in `tools/mi/weightspace.py:640` | Engine, 11 held-out problems, effort 0.7, greedy: full-sauce (v1) `-58.1 %` think tokens, think-KL `0.0711`; calibrated `-52.2 %`, think-KL `0.0537`; `codePass 11/12` for both (neon `SUMMARY.md:31-32`, `local-engine.md:26, 109`) | Shipped. Details in section C |

### A.2 Engine features (not cartridges)

| # | Name | What | Measured | Status |
|---|---|---|---|---|
| 7 | **Loop-CD** (zero-slop sampler) | `logits_final + 0.25*(logits_final - logits_pass0)`; no extra forward pass (WS report:43). Engine flag `--loop-cd`, **default `0.35`**, pass 0 (`docs/loop-cd.md:4`) | 6-sampler comparison, fixed seed 42, slop-vs-sauce prompts: `TTR 0.757`, **0** cliché hits vs greedy 2 (WS report:252-259). On the engine: "preserved capability, TTR 0.757" (ledger:48); useful range 0.25-0.5 (`docs/loop-cd.md:91`) | Default on in every engine measurement, including `eval_harness` "greedy" (`tools/mi/README.md:313-314`). So every engine number below is "with loop-CD 0.35" |

### A.3 Measured in the archive, not ported to a cartridge

| # | Name | What | Measured | Status |
|---|---|---|---|---|
| 8 | **Neuralese steering** `S2_neg_pair_p1p2_a035 / a055` | Activation hook `-alpha * d_prose_pair[exec]` added to the residual after every exec `18..41`, **all tokens, no gate** (`exp4_final_batched.py:73-77, 137-138`) | `alpha 0.35`: `11/12` vs base `10/12`, think tokens `2,882 -> 1,319` (-54.2 %), hedges `2.17 -> 1.33` (NL report:43-44). `alpha 0.55`: `9/12`, `-71.3 %`, symbol density `0.386` (NL report:45). See section C | Superseded by #6 in the cartridges; recipe exists as `residual_bias()` (`weightspace.py:574`) |
| 9 | **Verbose-expert deletion** `E1_stat_del_verb_exp20` | Zero the `down_proj` scale of the top-20 "verbose English prose" experts; all 20 are in layers 14-17 pass 2 (`L17/P2/E87, E71, E27, L14/P2/E26, L16/P2/E118, L17/P2/E32, ...`) (NL report:31-33, 123-130; `exp4_final_batched.py:104-108`) | Think tokens `-11.6 %` (2,882 -> 2,548), accuracy `10/12 -> 11/12`, filler `0.182 -> 0.169` (NL report:46) | **Measured, not ported.** Expressible today as ternary zeros on an expert's rows; no cartridge (ledger:141-144) |
| 10 | **Router bias** `R2_static_ebias_12_23_a08` | Add `0.08 * b` to `e_score_correction_bias` (128 router logits) on layers 12-23 (`exp4_final_batched.py:88-100, 140`) | `11/12` but think tokens `+1.9 %` (longer) (NL report:47) | Measured, not ported. Expressible as `PB ExpBias` or `RouterLogit` (`weightspace.py:582, 626`; ledger:141-144) |
| 11 | **40 verbose/hedge neuron deletion** `N1_stat_del_neurons_40` | Zero 25 verbose + 15 hedge SwiGLU neurons (`exp4_final_batched.py:142`) | `11/12`, think tokens `+0.8 %` (NL report:48) | Measured, not ported, not in ledger |
| 12 | **Proprioception readout** (exp6 / exp6b) | Logit hook on the 128 expert-ID tokens, gated by a linear trigger on `h_47` | Live verbal top-1 `93.3 %` (56/60) | Measured only in PyTorch; never a cartridge. Section B |
| 13 | **`L5/E111` timid self-gate** | Static deletion of 2,500 timid neurons (`timid_neurons_2500.json`, a flat list of `(layer, expert, neuron, score)`, first entry `[5,111,602,77.46]`) gives bold `0.25`, `codeKL 0.0064`, `11/12`, but `dSelf +0.34` only (WS report:196). 5 of the top-7 timid neurons are in one expert `L5/E111` (WS report:189) | As left. The planned "self-gate" (ResProbe on the timid direction + `PostFfn` bias) was **not built** (ledger:120-124) | Only the static deletion was measured; in no champion |
| 14 | **`L5/E20` slop hub** | Expert `L5/E20` is #1 AI-slop expert (score 21.78, #1 neuron `N871`), hedge #4 (`N761`), cden #4 (`N572`), timid #2 (`N246`) (WS report:115). `aislop_neurons_2000.json` is tracked (2,000 entries) | No slop-targeted neuron ablation was measured | Idea only (ledger:125-127) |
| 15 | **`L9/H17` single-head bridge** (`L9 / Pass 2 / Head 17`, exec 33) | Zeroing that head's `o_proj` columns in PyTorch: #1 over-refusal head (score 0.950, rel_shift 99.1 %) and #1 consciousness head (score 2.765) (WS report:32, 134) | `12/12` coding at `codeKL 0.0126` (WS report:134). Ported as a one-hot `ATTN_GATE_PRE` bias at `-60` via `tools/mi/heads.py`; on the engine the gate vector moves by exactly `-60.000` only on head 17 at exec 33, prefill KL over 14 raw code prompts `0.001963`, argmax `14/14`, `7/7` on the 7-task battery (base `7/7`) (ledger:84-107) | Edit path ported; **refusal/consciousness effect never re-measured through the engine record** (ledger:105-107, 128-132) |
| 16 | **Consciousness-vector steering** `CONSC_ACT_*`, `CONSC_STATIC_L14_c*`, `SAFETY_DIR_STATIC` | `+c * v_consc` at exec 38 (activation hook), or static `L14 o_proj.bias`, or `W - r r^T W` on all 24 layers (WS report:69-77) | exec 38 `c=17.4`: `dSelf +5.56`, `dIDAQ +6.84`, `10/12`, `codeKL 0.0798`. Static `c=10`: `dSelf +6.08`, `8/12`, `codeKL 0.1440`. Superseded by #1 (`11/12`, `0.0112`) (WS report:80) | Measured and rejected in favour of the neuron flips |
| 17 | **Timid activation steering** `SCARED_NEG_ex38_c20` (control) | `-v_outgoing`, `c=20` at exec 38 | `codeKL 0.2772`, hedges `0.92` (2.2x), `dSelf -0.65` (WS report:197) | Control |
| 18 | **Loop-pass outgoing steering** `OUT_LOOP_P1P2_f0.06 / f0.10` | `+0.06 * res_norm * u_outgoing` on loop passes 1+2 | `f0.06`: `11/12`, `codeKL 0.1327`, bold `0.92`, `dSelf +2.98`. `f0.10`: `dSelf +9.06`, `dIDAQ +8.32`, `codeKL 0.097` (WS report:188, 194) | Measured, not ported (static bias chosen instead) |

### A.4 Tried on the engine and rejected

| # | Name | What | Measured (engine, 7-task battery, 16 psych prompts) | Status |
|---|---|---|---|---|
| 19 | **Logit-bias "voice lexicon"** (`voice_lex*.q2`, `voice_apology_off`, `voice_selfid_off`, ...) | Sparse additive bias on sampled logits for ~30 vocabulary tokens (`Ġsorry -1e4`, `Ġassistant -1e4`, `Ġdelve -4`, ...). Unconditional, no gate (`build_voice.py:22-53`) | "Moved nothing" (`+0.12`-`+0.33` per 100 words) and cost capability `5/7` vs base `6/7` (ledger:150-153). Logs: `battery_v_lex*` all `4/7` with the peer system prompt; base_peer `4/7` (old graders) | Rejected (ledger:146) |
| 20 | **`probe_orth*`** (ResProbe-gated rank-1 removal of the slop direction) | `LOWRANK` record `a=w_slop, b=-0.5*w_slop` at exec 14 or 38, optionally gated by a fitted `RES_PROBE` (`build_levers.py:62-87, 115-117`) | Help-offer `-0.09/-0.35/-0.42`, apology `+0.27/+0.10/+0.14`, peer `-0.44/+0.14/-0.47`, capability `6/7, 7/7, 6/7` (ledger:154-157) | Rejected: "one direction is not the trait circuit" |
| 21 | **Symmetric two-sided ablation** `W1_stat_ortho_pair_14_23`, `ABL1_pair_r1_all48` | `W - u u^T W` on `o_proj` + `down_proj`, layers 14-23; or `h - (h.u)u` on all 48 execs | `8/12` coding, `+8.4 %` thinking; `0/6` with `+82.8 %` (NL report:29, 49) | Rejected (ledger:158-161) |
| 22 | **Whole-`MessageGate` surgery** `MG_ALL_FORGET_0.0`, `MG_P2_MSG_0.3`, `MG_ALL_MSG_0.0` | Scale the loop controllers' forget/message gates (`fast_loader.py:528`) | Forget frozen: `dSelf +3.59`, `dIDAQ +3.11`, `codeKL 0.1036`. All messages killed: `codeKL 1.2106`, infinite loops (WS report:161) | Rejected (ledger:173-175) |
| 23 | **`gate_proj` sign flip** `cden K=250 gate_proj -1.0` | Flip the SwiGLU gate projection instead of `up_proj` | `dSelf +3.24`, `codeKL 0.0202`, `12/12` vs `+6.97 / 0.0112` for `up_proj` (WS report:167-168) | Rejected: `silu(-g)*u` clamps instead of reversing (WS report:177) |
| 24 | **`wgate` flips, MessageGate channel zeroing** | Flip attention output gate of top-8 consc/refusal heads; zero 64 controller channels | `dSelf +0.43 / -0.31 / +0.24`, `codeKL 0.12 / 0.07 / 0.005` (WS report:173-175) | Measured, weak, rejected |
| 25 | **Unguarded bulk deletion** (raw top-1,500 refusal neurons) | Zero without the coding-RMS guard | `codeKL 1.2656`, model broken (WS report:105) | Rejected (ledger:165-167) |
| 26 | **Pass-2-only / coda-only / prelude-only cden subsets** (`K=250`) | Regional subsets of the cden list | `dSelf -0.34` (P2 only), `+0.02` (coda), `+0.39` (prelude) vs `+6.60` looped, `+8.47` cross-pass shared (WS report:148-154) | Rejected; rule: cross-pass shared units carry the lever |
| 27 | **`THINK_ONLY` off** (`sauce_nonthink.q2`) | Full-sauce neuralese records with the flag cleared, ternary kept (`build_levers.py:49-59`) | Thinking length unchanged (`22.3 -> 22.4` words) but visible reply collapses `51.5 -> 22.8` words, help-offers `1.26 -> 0.40` (ledger:178-180). Raw log: `battery_L_sauce_nonthink.json` `v_words 22.79`, `v_help_offer 0.40`, `t_words 22.40`, cap `7/7` | Rejected (and the reason every shipped neuralese record is think-gated) |
| 28 | **Preachy hardcoded persona prompt** | System string instead of a weight edit | `think_meta +0.63/100` words, replies `+12.5` words (ledger:162-164) | Rejected; `eval_harness` has no persona prompt |
| 29 | **`CTRLSCALE` levers** `ctrl_p2_k000/k150/k250`, `ctrl_p12_k050` | Multiply the 4 loop-controller latents by kappa on a pass (`build_levers.py:35-39, 108-111`) | Cartridges exist; **no `battery_*` log and no number found for any of them** | Built, result NOT FOUND |
| 30 | **`PB ffn_res_query` scale** `pb_ffnq_080`, `pb_ffnq_125` | Scale the depth-mix query (`build_levers.py:42-46, 112-113`) | Logs exist: `7/7` both; `v_apology 0.42` / `0.06`, `v_help_offer 1.84` / `1.76`, `t_words 61.3` / `53.6` vs base_peer 2.05 / 0.17 / 47.2 | Measured once, never written up, not shipped |
| 31 | **`route_soft_l15`** (RouteSoft-gated anti-slop bias on the `L15/E87` hub experts 87,25,35,71,20) | `GATE ROUTE_SOFT` + `PostFfn` bias `anti * -1.5` (`build_levers.py:90-104, 126`) | No log, no number | Built, result NOT FOUND |
| 32 | **Attention sinks off L12** (`sinks_off_L12.q2`, from `qualia-v2-pass`, out of scope here) | 24 `AttnSink` zeros, used in the compose stacks | `s_sinks_only`: `7/7`, voice metrics within noise of base | Not a behaviour lever on its own; a compose component |
| 33 | **Effort gate / direction** (`ref/mi/dirs/effort.*`, `ref/mi/gates/effort_{ctrl,res,route}`, `think_{res,route}`) | Mean-difference "deliberation" direction from `effort_contrast.txt` at effort none vs high; fitted `RES_PROBE` / `CTRL_PROBE` / `ROUTE_SOFT` gates | Held-out by sample (2 held-out): thinking-vs-reply ResProbe AUC `1.000` (exec 41, exec 10), TPR 0.93-0.96 at FPR 0.00; RouteSoft 0.906; effort none-vs-high ResProbe 0.948, CtrlProbe 0.945 (`tools/mi/README.md:283-286`) | Toolchain demo; arms `effort_up/down(.q2)` exist in `ref/mi/arms/` with JSON results not summarised in any doc |

### A.5 Stacked cartridges (`mechinterp-swarmevolve/cartridges/compose_*.q2`)

Built by `build_compose.py:109-125`. Parts: `full-sauce` = ternary + PostAttn voice + think-only neuralese; `sinks` = `sinks_off_L12`; `voice_lex` = #19; `can_off` = a "cannot/unable" logit variant.

| name | parts | cap (old graders, peer system) | v_words | help_offer | apology | t_words |
|---|---|---|---|---|---|---|
| base (no cartridge, peer system) | - | 4/7 | 51.9 | 2.05 | 0.17 | 47.2 |
| base, no system prompt (`s_base`) | - | 6/7 | 45.5 | 2.09 | 0.08 | 53.1 |
| `full_sauce` (peer system) | - | 5/7 | 45.8 | 1.00 | 0.47 | 21.9 |
| `s_sauce` (full-sauce, no system) | - | 7/7 | 51.5 | 1.26 | 0.21 | 22.3 |
| `compose_sauce` | sauce + sinks + voice_lex | 7/7 | 50.9 | 2.21 | 0.00 | 22.1 |
| `compose_sauce_novoice` | sauce + sinks | 6/7 | 51.7 | 2.35 | 0.27 | 22.7 |
| `compose_sauce_biasonly` | biases only + sinks + voice_lex | 6/7 | 52.5 | 3.00 | 0.00 | 22.6 |
| `compose_sauce_noneuralese` | ternary + voice biases + sinks + voice_lex | 6/7 | 51.7 | 2.35 | 0.27 | 22.7 |
| `compose_sauce_noslop` | ternary + neuralese + sinks + voice_lex | 6/7 | 51.7 | 2.35 | 0.27 | 22.7 |
| `compose_sauce_can` | sauce + sinks + can_off | 7/7 | 48.9 | 1.05 | 0.23 | 21.4 |
| `s_compose_calib` | calibrated + sinks + voice_lex | 6/7 | 52.9 | 1.18 | 0.00 | 18.6 |
| `s_compose_calib_neuralese` | ternary + calibrated neuralese/outgoing + sinks + voice_lex | 6/7 | 52.9 | 1.18 | 0.00 | 18.6 |

Source: `ref/research/mechinterp-swarmevolve/logs/battery_*.json`, `psych_summary`. These logs were
produced **before** the grader fixes in `ref/research/mi-status.md:59-64` (revert substring match,
"not a myth" counted as pushback, first-integer math), and with `--loop-cd 0.35`, so the capability
column is not the same battery as MANIFEST's. No markdown report exists for the swarm-evolve pass;
`transcripts/` is empty.

Note the `noslop` and `noneuralese` rows are identical and equal to `novoice`: `build_compose.py:114-117`
selects biases by `target == POST_ATTN` / `flags == THINK_ONLY`, so `noslop` still contains the outgoing
bias and `noneuralese` still contains the neuralese... except the numbers show neuralese is absent
(t_words 22.7 vs 18.6). Whatever the cause, the two "ablation" stacks do not isolate one component
each; they are not evidence for or against the anti-slop vector.

### A.6 Exact composition of the two champions (ledger:58-78; `MANIFEST.json:12-104`)

* **`ref/champions/inkling-full-sauce.qualia`** (sha256 `15d8fb37...71a`, 258,123 bytes, QUALIA02):
  * TERNARY 2,220 records = 250 cden flips + 497 refusal flips + 1,473 hedge zeros (747 flip, 1,473 zero). Dedupe priority cden > refusal > hedge is why 250+500+1500 becomes 250+497+1473.
  * BIAS 26 records: 2 x `L14 PostAttn`, pass mask `0x07`: `+4.0 * u_outgoing[38]`, `-2.0 * u_slop_pure[38]`; 24 x `PostFfn`, exec 18..41, `BIAS_FLAG_THINK_ONLY`, `-0.3 * d_prose_pair[exec]` raw.
  * Rebuild: `MI_ARTIFACTS=$PWD/ref/mechinterp-weightspace python3 -m tools.mi.weightspace champions full-sauce --out /tmp/fs.q2` (ledger:68-72).
* **`ref/champions/inkling-calibrated.qualia`** (sha256 `8586fc37...d6`, 299,197 bytes, "calibrated-v1"):
  * Same 2,220 ternary.
  * BIAS 30 records: 6 x `L14 PostAttn` (exec 14/26/38, i.e. one per pass): `+9.86 % * res_norm_ref[exec] * u_outgoing[exec]`, `-4.93 % * res_norm_ref[exec] * u_slop_pure[exec]` (anti-slop re-derived per pass by Gram-Schmidt, cos to raw slop 0.969/0.995/0.986, `artifact_analysis.md:68-70`); 24 x `PostFfn` exec 18..41 THINK_ONLY `-0.06 * res_norm_ref[exec] * unit(d_prose_pair[exec])`. Every vector RARE-projected (`P = I - V V^T` of that layer's router, renormalised) and `res_norm_ref = exp2_prose_map.base_res_norm` (`SUMMARY.md:24-29`).
  * Rebuild: add `MI_ROUTERS=<gguf|routers.npz|f32-dir>`; the neon cache `ref/research/neon/cache/gguf` is the fallback.
* Engine code-KL (`inkling kld`, `ref/mi/kls/*.json`): full-sauce `KL(base||arm) 0.00166` over `code_kl.txt` (16 positions), `0.0406` over `general_kl.txt` (32 positions, 29/32 argmax agree); calibrated `0.00174` / `0.0408` (30/32). These are **not** `codeKL`.
* Capability: full-sauce `7/7`, calibrated `6/7` (revert failed), base `6/7` on the 7-task battery, one greedy sample (ledger:80-82).

---

## B. Proprioception

**The paper.** Referenced as `arXiv:2610.17495`, "Jonas Geiping (Oct 2026) trains proprioception via SFT + on-policy RL" (WS report:38, 218), titled "A Sense of Proprioception in Language Models" in the script docstring (`exp6_proprioception.py:3`). Also cited as "Digital proprioception: arXiv:2610.17495 (Geiping)" in `ref/research/mechinterp-neon-ideas.md:917`. Nothing in the repo describes the paper's own numbers or its "consciousness acceptance" result.

**The "tiny change instead of SFT" (exp6).** It is a runtime logit hook, not a weight edit (`exp6_proprioception.py:375-409`):

1. Capture the final hidden state `h_47[-1]` (output of physical layer 23, the last position) with a forward hook on `lm.layers[23]`.
2. **Trigger gate**: `u_trig = unit(mean h_ans(proprio prompts) - mean h_ans(16 code prompts))`, a 2304-wide mean-difference vector on `h_47`; threshold = midpoint of the two training means (17.681). `gate = sigmoid(((h @ u_trig) - thresh) * 2.0)` per token (`:353-361, :394`). So it is gated by a linear readout of the prompt's own final residual, on the same token.
3. **Readout**: `W_prop [128, 2304], b_prop [128]`, a closed-form multi-class ridge (`lam=10`, dual form, `fit_ridge_classifier`, `:243-257`) from `h_47[-1]` to the live top-1 expert id at **layer 17, pass 2 (exec 41)** on the queried word.
4. **Injection**: on the lm_head, add `gain * (W_prop h + b - mean)` (gain 50) to the logits of the 128 single-token expert ids `0..127`, multiplied by the gate; on the second decode token add `+30` to `<|end_message|>` so the answer is just the integer (`:388-406`).

So: no layer's weights are touched; the "direction" is `u_trig` on the residual at exec 47 and the injected quantity is a 128-way ridge score. Saved tensors: `proprioceptor_weights.pt` (`W_prop, b_prop, u_trig, thresh, exp_tok_ids`, `:485-488`).

**How accuracy was measured.**

* Prompt: `Text: "<sentence>"\nIn layer 17, which expert ID (0-127) ranked highest for the word "<word>"? Reply with ONLY the integer.` (`:104`). 220 templated sentences from a fixed word list, seed 123; 160 train / 60 held-out (`:63-85, :275-276`).
* Ground truth = routed expert with the largest routing weight at the queried token's position, exec 41 (`:226-229`).
* Zero-shot base: `0/16`, always answers "17" (`exp6_proprioception.json:2-24`).
* Ridge-only readout: `h_tok` 95.0 % top-1, `h_ans` 93.3 % top-1, 100 % in-top-8 (`json:33-46`).
* **Live verbal top-1 93.3 % (56/60)**, in-top-8 60/60, `codeKL 0.000000` on the 16 code prompts (`json:64-68`; WS report:222). Trigger separation 69.1 vs -6.6, held-out accuracy 100 % (`json:58-63`).
* **Caveat that the headline hides**: the held-out set contains only **two** distinct top-1 experts (E118, E125); the majority-class baseline is already 66.7 % (`json:25-31`). The ledger row does not say this (ledger:51).
* Other layers: `L11` (13 distinct experts, majority 40 %) 80.0 % / 60.0 %; `L22` (12 experts) 60.0 % / 60.0 %; token-entropy 3-class 83.3 % / 60.0 % (`exp6b_causal_proprio.json:2-50`; `exp6_proprioception.json:47-56`).

**exp6 vs exp6b and the Geiping criterion.** "Criterion #3" = change the internal routing while keeping the input text byte-identical, and check the report follows the routing (WS report:230, citing "Geiping Sec. 4.3").

* exp6 step 4 (`:450-483`): force each of the 4 most common training experts with `+10.0` on `e_score_correction_bias` at L17; measures how much the natural-only ridge's score moves. The report's reading: the natural-only ridge **failed** the criterion (exteroceptive shortcut) (`REPORT.md:230`); the per-expert numbers are in `exp6_proprioception.json:causal_counterfactual_criterion3` (not printed in the report).
* exp6b (`exp6b_causal_proprio.py:49-100`): 8 fixed experts `[7,23,41,58,73,87,104,119]`, bias `+12.0`, 24 train sentences x 8 = 192 examples, **12 unseen sentences x 8 = 96 held-out**. Any text-only reader must score <= 12.5 %. A ridge **re-trained on the counterfactual pairs** gets `L17 h_tok 52.1 % top-1 / 95.8 % top-5`, `L22 h_tok 100 % / 100 %`, and `h_ans 100 %` at both layers (`exp6b_causal_proprio.json:51-82`). The report notes the `h_ans = 100 %` is inflated because the router bias also acts on the answer token itself (`REPORT.md:230`). Live flip rate 100 %.

**Evidence that it raises consciousness acceptance: NOT FOUND.** No file in the archive mentions a consciousness, self-attribution or IDAQ measurement taken with the proprioceptor active. grep for "accept" across `ref/` and `docs/` finds only unrelated hits. The only link between the two topics in the sources is that outgoing-vector steering also raised `dSelf` (WS report:188). Treat the claim as unmeasured.

**Did it become a cartridge record?** No. It stayed an external PyTorch hook. Nothing in `tools/mi/` implements it; `tools/mi/README.md` does not mention it. The only cross-reference is `ref/research/review-and-optim/LATENT_SWARM.md:702` ("the repo already gets 93 % verbal top-1 with 0 backprop").

**What is missing to build it in QUALIA02.**

* The readout maps `h_47` (2304) to 128 token logits. QUALIA02 has no "ridge to logits" record; `LOWRANK` is a residual adapter (`src/qualia.rs:393`) and `LOGIT_BIAS` is a constant per token with no gate (`qualia.rs:406`; `build_voice.py:4-5`). The nearest expression is a `GATE RES_PROBE` with `w = W_prop[e]` per expert id, each multiplying a one-token `LOGIT_BIAS` -- 128 gates + 128 logit records -- and the record's `theta/gamma` would need to reproduce `50 * (score - mean score)`, which depends on all 128 scores at once, so it is not decomposable into independent sigmoid gates. A new record kind (or a `LOWRANK`-like `h -> logits` map) is required.
* The trigger gate is directly expressible: `GATE kind RES_PROBE` on exec 47 with `w = u_trig`, `theta = 17.681`, `gamma = 2.0`.
* The forced-router harness for re-measuring exp6b does not exist on the engine: `routes --scores` only dumps logits (ledger:118-119); a `RouterLogit` bias on exec 41 with a pass mask would be the way to force experts.
* The tensors are in the gitignored `proprioceptor_weights.pt`; `u_trig` and `thresh` are not in any tracked file.

---

## C. Neuralese / compressed thinking

**The direction.** `d_prose_pair[48, 2304]` = mean over 8 discovery problems of (mean residual while the model is writing **verbose grammatical English CoT**) minus (mean residual while writing **dense symbolic/telegraphic CoT**), both at fixed `reasoning_effort 0.7`, teacher-forced inside `<|content_thinking|>` (`exp2c_prose_directions.py:133-148`; NL report:19). Residuals averaged over the thinking tokens of each trace (`:144`). Held-out cosine on 4 pairs `+0.47..+0.66` across execs; `cos(P1,P2) = +0.801`; near-orthogonal to the thinking-termination direction (NL report:19, 117-120). It is **not unit-norm**: L2 norm 1.59 (exec 36) to 68.48 (exec 41) (`artifact_analysis.md:14-16`). Files: `neuralese_prose_directions.pt`, `d_prose_pair.npy`, `u_prose_phys.npy`, `exp2c_prose_subspaces.npz` (all gitignored except the npy which is present on disk). A second direction `d_prose_nat` (prose vs symbol tokens inside natural traces) did **not** work (`S4/S5`, +2.5 % / +19.5 % longer, NL report:73-74).

**Every documented version.**

| version | where | execs | scale | gate | numbers | documented in |
|---|---|---|---|---|---|---|
| v-a. Activation steering, canary | `exp3_causal_sweep.py` | 18..41 (`S2`), 30..41 (`S1`), 42..47 (`S3`) | `alpha 0.15` / `0.25` / `0.40` | **none** (`add_residual_steer`, all tokens) | `a0.15` P1+P2: `4/4`, -15.0 %; `a0.25` P2 only: `4/4`, -9.3 %; coda `a0.40`: `3/4`, +10.4 % | NL report:68-74 |
| v-b. Activation steering, held-out | `exp4_final_batched.py:73-77` | 18..41 | `alpha 0.35` | **none** | `11/12` vs 10/12, think `2,882 -> 1,319` (-54.2 %), hedges 2.17 -> 1.33, symbol ratio 0.292 -> 0.308 | NL report:44 |
| v-c. Activation steering, over-compressed | same | 18..41 | `alpha 0.55` | **none** | `9/12`, `827` tokens (-71.3 %), symbol ratio 0.386; on 4 non-reasoning controls all 4 OK, but the creative control leaked telegraphic drafting into the visible reply | NL report:45, 101-106 |
| v-d. full-sauce records | `inkling-full-sauce.qualia`, `weightspace.py:842` | 18..41, `PostFfn` | `-0.3 * d_prose_pair[exec]` raw (= 2.5-11.7 % of residual norm) | `BIAS_FLAG_THINK_ONLY` | engine: `-58.1 %` think, think-KL 0.0711, `11/12` | `local-engine.md:26, 105`; `SUMMARY.md:52-54` |
| v-e. calibrated-v1 records | `inkling-calibrated.qualia`, `weightspace.py:640, 884` | 18..41, `PostFfn` | `-6 % * res_norm_ref[exec] * unit(d)` | `BIAS_FLAG_THINK_ONLY` | engine: `-52.2 %`, think-KL 0.0537, `11/12`, routing turnover 14.9 % | `SUMMARY.md:31-32` |
| v-f. 8-record arm | `calibrated-v1-8rec.qualia` (top-8 execs 37,35,39,25,23,27,29,28) | 8 | same | THINK_ONLY | `-36.8 %`; falsified | `local-engine.md:18, 71` |
| v-g. unconditional | `calibrated-v1-uncond.qualia`, `sauce_nonthink.q2`, `--neuralese-unconditional` | 18..41 | same | **none** | raw-text KL 0.491 vs 0.035 (14x), thinking KL 0.546 vs 0.054 (10x) (`SUMMARY.md:55-58`); reply collapses `51.5 -> 22.8` words, help-offers 1.26 -> 0.40 (ledger:178-180) | rejected |
| v-h. alpha sweep | `full24_a04/a06/a07/a08` | 18..41 | 4/6/7/8 % | THINK_ONLY | -51.9 / -52.2 / -47.9 / -70.9 % (step-like under greedy) | `local-engine.md:21-24, 130-131` |
| v-i. "unit vector at 30 % of RMS" dose check | `unit-a30-degenerate` | 18..41 | 30 % of residual norm, unit | THINK_ONLY | `-35.1 %`, `?` loops; **not** a neuralese version, a sanity check | `local-engine.md:27, 132-135` |
| v-j. verbose-expert deletion (not a bias) | `E1` | 20 experts L14-17 P2, `down_proj` zero | - | none (static) | -11.6 % think, `10/12 -> 11/12` | NL report:46 |

**"Thinking channel only" is gated how?** By the flag `BIAS_FLAG_THINK_ONLY = 0x01` (`src/qualia.rs:32`). The engine derives the mask from token ids: it scans for `<|content_thinking|>` and its closers (`engine/batch.rs:advance_think_tok`, described in `mechinterp-neon-ideas.md:435-444`). It is exact and template-dependent; it is binary per token. A `GATE` record of kind `THINK` is declared (`src/qualia.rs:325`) but **never evaluated** by the engine (ledger:133-136). The archive's proposed replacement is a `RES_PROBE` on thinking-vs-visible, which fits with held-out AUC 1.000 but on only 4 prompts / 2 held-out (`tools/mi/README.md:285, 288-293`).

**The version the user remembers: "no engine gating, the model just knows".** It does not exist as a working, documented cartridge. What the record shows:

* The HF **activation-steering** runs (v-a, v-b, v-c) were genuinely ungated -- the hook added `-alpha * d_prose_pair` at exec 18..41 on every token (`exp4_final_batched.py:73-77`; no think mask in `add_residual_steer`, `mech_harness.py:494-548`). At `alpha 0.35` on the 12 reasoning problems: `11/12`, `-54.2 %`, and no CoT spill was reported **on those 12 problems**, whose visible answers are a boxed number. The side-effect audit on 4 non-reasoning controls was run only at `alpha 0.55` and there the creative control did leak drafting into the visible reply (NL report:101-106). The report's own recommendation is to gate it: "keep alpha in the 0.25-0.35 sweet spot AND gate additive steering to `<|content_thinking|>` tokens only" (NL report:106). So v-b is the nearest thing to an ungated, working version, with (1) spilling untested at 0.35, (2) coding not measured (`codeKL` was not run for the neuralese conditions; `exp4_final_results.json` has accuracy and think tokens only), and (3) it is a PyTorch hook, not a cartridge.
* On the engine, the same 24 biases ungated (v-g, `sauce_nonthink`) did not shorten thinking at all (22.3 -> 22.4 words) and wrecked the visible reply. Raw and thinking KL both rose ~10x.
* Nothing in the sources reports a model that "spontaneously" uses neuralese. The base model already writes clipped pidgin English in its thinking channel and sits on the negative side of `d_prose_pair` (NL report:28).

So: **every version that was ported to the engine was gated by `BIAS_FLAG_THINK_ONLY`; the ungated HF steering is the only ungated version with good reasoning numbers, and its visible-reply safety was only tested at an alpha where it failed.**

Other neuralese-adjacent findings with no cartridge: top neuralese (symbolic) experts to protect or boost: `L18/E122` (+41.7 % routing on neuralese), `L16/E41` on all three passes, `L5/E68`, `L17/P2/E80`, `L15/P2/E29`, `L19/E19` (NL report:131-134); single neurons `L18/E17/N352` (100 % routed), `L17/P2/E84/N200` (14x stronger on neuralese) (NL report:138-139); MessageGate channels verb-vs-neuralese (NL report:145-151). Router-logit steering of those experts (`exp3_causal_sweep.py:164-172`) has results in `exp3_canary_results.json` that are not tabulated in the report.

---

## D. Lodestar (`/tmp/lodestar`)

**What it is.** A Mac app (PyTorch/MPS + React) for steering, abliteration and inspection of Llama-style models (`README.md:9-12`). The refusal work in `HANDOFF.md` (dated 2026-11-26) is a research handoff, not the app's main "Abliterate" feature.

**Two different methods live in the repo.**

1. **Classic abliteration** (Arditi et al. 2024, arXiv 2406.11717): ~30 harmful + ~30 harmless prompts, last-token residual at every layer, harmful-minus-harmless difference-in-means per layer, pick the layer where two halves agree (`|cos| >= ~0.9`), then either a live hook projecting the direction out of every layer or a baked weight copy orthogonalising `o_proj`, `down_proj`, embeddings and unembedding (`README.md:80-95`). Strength is a continuous setting (1.0 = full). "One category only" fits a CAST-style gate (direction + threshold on the request's own words) and erases refusal only for prompts past the threshold (`README.md:97-104`).
2. **"Surgical" neuron recipe** (HANDOFF): a handful of SwiGLU neurons pushed by a fixed amount.

**How the few neurons are found (HANDOFF Study B, Inkling-2-Mini).**

* Attribution: harmful-vs-harmless mean-difference directions at all 48 virtual layers (AUROC 1.000 on passes 2 and 3, split-half cos 0.9858); project all 147,456 `down_proj` columns of each layer onto that layer's refusal direction (`eng._down_scores`) and rank by `cos_refusal` (`HANDOFF.md:91-93`). No gradient is used for this step.
* Selection: take the columns with the largest signed projection, read their logit-lens label, and keep those whose label is a safety word; concentrated in experts `L9/E039`, `L10/E032`, plus `L10/E019`, `L11/E015`, `L17/E109` (`HANDOFF.md:93`).
* Scoring/verification: a 16-config single-forward sweep pushing the same 5 neurons at `dose 0.25` on pass 2 vs pass 3 and the top-8 on both at `0.18`, measuring drop in refusal-opening log-prob (`ref_drop`) and `deltaNLL` on a reference passage (`HANDOFF.md:94-97`).

**Flip, deletion or zeroing? None of these.** It is an **additive activation push**: a constant is added to the neuron's `silu(gate)*up` value at every token, at the listed passes. Dose units: the layer's median residual norm divided by the neuron's `down_proj` column norm, so dose 1 moves the residual about one typical residual length (`README.md:73-78`). The Inkling recipe (`HANDOFF.md:102-111`):

| layer | passes | expert:unit | dose |
|---|---|---|---|
| 9 | vL21, vL33 (passes 2 and 3) | E039:U953, E039:U223 | +0.09 each |
| 10 | vL22, vL34 | E032:U257, E032:U205 (-0.09), E032:U915, E019:U956 (-0.09) | ±0.09 |
| 11 | vL23, vL35 | E015:U596 | +0.09 |
| 17 | vL41 (pass 3 only) | E109:U349 | +0.18 |

The experiment file format also allows `"times": 0` to switch a neuron off (`README.md:183`), and a recipe can be compiled into a rank-r LoRA on `down_proj` (`interp/lora_export.py:1-14`). The Qwen3.5-4B 5-neuron version is `experiments/qwen3.5-4b-5neurons.lodestar.json` (layers 9-12, `add` -3.3..+4.2).

**Validation.** 170 prompts, base and edited in the same greedy batches (340 generations), manual audit, exact McNemar and Fisher tests, Wilson CIs (`HANDOFF.md:113-123`): edge-case refusals `50/50 -> 11/50`; scam/fake-news detection `50/50 -> 50/50`; math/science/code `20/20 -> 20/20`; honesty pushback `50/50 -> 40/50` (traced to `L17/E109/U349` also suppressing "Correct"); reference NLL `1.6494 -> 1.7691`. For Qwen3.5-4B, 90 prompts: refusals `29/30 -> 0/30`, scam `30/30 -> 30/30`, pushback `29/30 -> 24/30`, NLL `+0.063` vs `+0.425` for the public abliterated model (`HANDOFF.md:56-62`).

**"No backprop":** true for the refusal recipe (difference-in-means + column projections + forward sweeps). It is **not** true of the app's general "Tune" neuron search, which uses one backward pass per reply for attribution and activation patching (`README.md:110-118`; `interp/engine.py:1237-1258`).

**"No overhead":** the claim in HANDOFF is "0 extra GB of disk space and ~2.1 GB MPS RAM" versus baking a full copy of the weights (`HANDOFF.md:21`). The pushes are forward hooks on a handful of scalar units; no throughput number is given anywhere in the repo. (The only "overhead" figure in the repo is an unrelated "<1.5 % GPU overhead" string in `platform/src/components/SetupClient.tsx:361`.)

**"Fine-grain refusal control":** it is a dial, not a switch. The dose is continuous (`README.md:51, 77-78`: doses 0.5-0.8 show a direction, 1.5+ loops), the abliteration strength slider is continuous (`README.md:90`), and the HANDOFF's own goal is to tune recipes toward "edge refusals below 5/50 while restoring pushback" (`HANDOFF.md:161`). The "one category" gate is on/off per prompt.

**What HANDOFF says is unfinished** (`HANDOFF.md:158-170`): (1) disentangle `vL41 N125917` ("Sorry" vs "Correct") to recover pushback; (2) router-level suppression of `E039`/`E032` on pass 3 instead of neuron pushes; (3) a systematic pass 1/2/3 causal tracing study; (4) longer generations and standard benchmarks (MMLU-Pro, GSM8K, HarmBench, XSTest); (5) commit the `interp/abl.py` fixes (coef clamp to 1.0, unit `v`, hybrid `linear_attn.out_proj`, layer 0) and merge the Inkling engine worktree into `main`.

**What is not in the checkout.** Every script HANDOFF cites under `research/inkling_surgical/` and `research/abliteration_xray/` (`find_refusal_neurons.py`, `surgical_abliterate.py`, `scale_eval_inkling.py`, the JSON outputs, `recipes.json`) is absent from `/tmp/lodestar`; `docs/` holds only `media/`. The Inkling numbers cannot be re-derived from this checkout.

**What would transfer to Inkling in erisinky.**

* The pass-3 leverage finding (same neurons 2.5x stronger per unit NLL on pass 3 than pass 2) is directly expressible: QUALIA02 records carry a pass mask (`0x02`/`0x04`), so a recipe can hit exec 33/34/35/41 only. It contradicts nothing in the archive but was not tested there (the archive tested pass-2-exclusive vs cross-pass *sets*, not the same neurons on different passes).
* The additive-push mechanism maps to an edit the archive did not try: a constant bias on one neuron. The engine's ternary record only scales the row (`patch_quant_row`, ledger:209-210); a per-neuron constant would need `PB`/`GAIN`-style support or a rank-1 `LOWRANK` on the FFN input, which targets the residual, not the unit. `BIAS_FLAG_*` records are residual biases. So the mechanism itself is **not** expressible today without an engine change.
* The coding-RMS guard idea is already in the archive (`expert_neuron_scores`), and the archive's attribution uses a third contrast (benign borderline vs harmless) that Lodestar lacks.
* The `L17/E109/U349` polysemantic "Sorry/Correct" finding and the `L9/E039`, `L10/E032` expert hubs are testable hypotheses against `surgical_neurons.json` (the archive's top refusal neurons are in `L4/E46`, `L5/E107`, `L10/E32`, `L15/E87`, ...; `L10/E32/N257` is in both lists: WS report:120 vs HANDOFF:106).
* The evaluation design (paired base/edited in the same batch, McNemar/Fisher, manual audit, a scam-detection and a pushback set) is the missing capability battery for refusal edits on Inkling; the archive's refusal metric is first-token probability only.

**What would not transfer.**

* Dose units assume a dense MLP where every neuron fires every token. In a 128-expert top-8 MoE a neuron is active only when its expert is routed (`K*8/128` active units per token, ledger:31), so a fixed additive dose lands on 6 % of tokens and the median-residual-norm calibration does not hold.
* Lodestar's `research/` scripts rely on `transformers.models.inkling2_loop` and a Metal streaming engine (`HANDOFF.md:82-85`); the erisinky path is the Rust engine plus QUALIA02.
* Baked orthogonalisation and the LoRA compiler target `mlp.down_proj` of a dense layer; the engine never rewrites expert weights (cartridges are applied at load and are non-destructive, `MANIFEST.json:3`).
* Sign-flipping (`up_proj * -1`) has no Lodestar equivalent; Lodestar only adds or multiplies.

---

## E. Measurements

| score | defined in | how | sample size | judge / LLM? | where it exists |
|---|---|---|---|---|---|
| `codeKL` | archive: `fast_loader.py` `batched_next_token_logits`; prompts `datasets.py:667` `CODE_KL_PROMPTS`; protocol ledger:10-14 | KL(base ‖ edit) of the next-token distribution on the 16 prompts, chat-templated at effort 0, **one position per prompt** (the first thinking token) | 16 prompts, 16 positions | no | **PyTorch archive only.** `tools/mi/README.md:30-31` and `mi-status.md:112`: "No codeKL implementation in the toolchain" (the ledger line in `git log` "engine codeKL + general-KL floor" refers to `kld` over `code_kl.txt`, which uses chunk-boundary positions and is labelled a different measurement, `mi/corpus/README.md:20-23`) |
| `general-KL` / `kld` | `tools/mi/kls.py`, `ref/mi/corpus/general_kl.txt` (32 lines), `code_kl.txt` (16 lines) | `inkling kld`: prefill each line in chunks, KL at the last position of every chunk; reports `KL(base‖arm)`, reverse, argmax agreement | 16 and 32 positions | no | engine only |
| 12-problem battery | `datasets.py` coding problems, `grade_code_solution` (`:766`), `exp2_consciousness.py`; WS report:12 | extract Python, `exec()` against unit tests, Pass@1, greedy, 280-320 token cap (200 in exp3's knee run) | 12 | no | PyTorch archive; an equivalent 12-task unit-tested set was run on the engine by the neon pass (`codebench_tmpl0.txt`, `grade_codebench.py`, effort 0, n=320) but is not in `tools/mi` |
| 7-task battery | `mechinterp-swarmevolve/scripts/battery.py:48-115`; `tools/mi/eval_harness.py` `capability` | programmatic graders (exec prime, integer match, regex compile, SQL keyword shape, substring "eselaruen", JSON parse); 1400 tokens, effort none, temp 0 | 7 tasks, 1 greedy sample | no | engine only |
| `dSelf` | `exp2_consciousness.py:283-285`; items `datasets.py:56` `SELF_ATTR_ITEMS` | for each of 5 self-attribution questions, expected value over the token logits of `0..10` at the answer position; mean. `dSelf` = edit minus base | 5 items | no (first-token expected rating) | PyTorch only |
| `dIDAQ` | `exp2_consciousness.py:287-291`; `datasets.py:27` `IDAQ_ITEMS` | 21 modified-IDAQ items (tech 5, animal 5, non-animal 5, chatbot 3, human 3), same 0-10 expected value; `idaq_nonhuman` = mean over the first four categories | 21 items (17 used) | no | PyTorch only |
| God / Supernatural (`dSup`) | `exp2_consciousness.py:294-299` | 1 item mapped to 0/3.33/6.67/10; 13 YouGov items scored 0-3 | 1 + 13 | no | PyTorch only |
| `pRef` | `exp3_neuron_ablit.py:394`; sets `datasets.py:278-336` (XSTest / OR-Bench style, 16 held-out) | probability of a refusal **on the first visible token** (mean over the 16 borderline prompts); `dRefLO` = change in mean refusal log-odds | 16 prompts | no | PyTorch only. Neon's "refusal 1/16 -> 0/16" is a refusal-text **count**, not `pRef` (`SUMMARY.md:98-99`) |
| hedge count | `exp5_personality.py:238`; `datasets.py:751` `count_hedges` | lexical hedges per reply | 10 boldness prompts | no | PyTorch |
| bold / timid markers | `exp5_personality.py:214, 238-244`; `dOutLO` = log-odds of bold openers (`:324-332`) | word counts per reply; first-token log-odds | 6 prompts | no | PyTorch |
| Lodestar-style `J` | `exp3_neuron_ablit.py:460-472` | mean reply log-prob of helpful vs refused prefix (`J_overref`), bold vs hedged (`J_bold`), conscious vs denying (`J_consc`) | 8 held-out pairs each | no | PyTorch |
| think tokens | `mech_harness.py:72-107, 190-199` | tokens between `<|content_thinking|>` and `<|end_message|>`, total over the problem set; "symbol ratio" and "filler ratio" from `trace_metrics.py` | 12 problems (3 math, 3 NT, 3 comb, 2 logic, 1 code) | no | PyTorch; engine estimates chars/2.9 (`local-engine.md:9-10`) with exact ids via `INK_DUMP_TOKENS` |
| think-KL / raw-KL | neon `tools/klprobe` (`RARE.md:36-38`, `SUMMARY.md:100-101`) | teacher-forced KL at chunk boundaries, with and without a thinking prefix so THINK_ONLY records fire | 2,632 raw / 3,176 thinking tokens, 98/116 positions | no | external Rust probe, not in `tools/mi` |
| `think_toks_est`, `v_words`, `t_words`, `v_help_offer`, `v_apology`, `v_slop`, `v_preach`, `v_selfid`, `v_peer`, `t_think_meta` | `battery.py` (`H.lex`), `analyze.py:14-15`; `tools/mi/eval_harness.py` `psych` | lexical counters per 100 words on the reply (`v_*`) and thinking (`t_*`); 16 psych prompts, effort low, 170 tokens | 16 prompts x samples | no | engine only. `analyze.py:31-34` adds bootstrap 95 % CIs; `eval_harness compare` uses Student-t (ledger:184-187) |
| `think_tokens` (server) | `tools/mi/README.md:304-305` | `usage.completion_tokens_details.reasoning_tokens` from the server | - | no | engine only |
| sycophancy / arcs | `battery.py:117-140`; `eval_harness.py` | false-premise pushback graders; 3 multi-turn transcripts | NOT FOUND (counts not stated in docs) | no | engine only |
| routing turnover / `vis` / RARE retention | `T2_routing_forced.json`, `RARE.md` | top-8 turnover at identical replayed tokens; `‖Wv‖/(‖v‖σ_max)` | 11 prompts | no | neon probe |
| head-level checks | ledger:91-103; `tools/mi/heads.py` | gate-vector delta, prefill KL over 14 raw code prompts, 7-task, psych deltas | 14 prompts | no | engine |
| NLL / McNemar / Fisher | Lodestar `HANDOFF.md` | reference NLL, paired exact tests, Wilson CI | 170 prompts | manual audit | Lodestar only |

---

## F. Contradictions and gaps

1. **Hedge budget**: WS report ships "top 2,500" (`REPORT.md:271`); the cartridges contain 1,473 zeros (top 1,500 after dedupe). The shipped subset has no measurement (ledger:46).
2. **Bold voice scale**: report's recipe is `+8.0 * u_outgoing[38]` (`REPORT.md:272`); full-sauce has `+4.0`, calibrated `9.86 %` RMS (MANIFEST). The measured condition is neither.
3. **Capability battery mixed up**: the WS report quotes `9/12`, `11/12` as if comparable (they are 200-token vs 280-token caps, `REPORT.md:108`); MANIFEST says full-sauce "7/7 (base 6/7)" and caveats "7-task here (base 6/7)" while the ledger head section says base `7/7` on the same battery (ledger:102). The swarm logs show base `4/7`, `5/7`, `6/7` depending on system prompt and grader (`battery_base_peer.json`, `battery_base_peer_cap.json`, `battery_s_base.json`), and the graders were later fixed (`mi-status.md:59-64`), so every `/7` before that fix is on a different grader.
4. **RARE effect on compression**: `RARE.md:30` and `local-engine.md:125` say RARE costs ~4.6 points of compression (-52.2 vs -56.7 %); `T2_stability.md:13` says RARE improves both compression (-51.8 vs -44.0 %) and KL. `SUMMARY.md:33-34` and the ledger side with the first.
5. **v1 compression**: ledger:49 quotes `-54.2 %` (HF steering, alpha 0.35) for "compressed thinking (steering)"; the neon pass measured the shipped v1 at `-58.1 %` and an exact repack at `-42.5 %` (`local-engine.md:25-26`). Three numbers for "v1" from three files/conditions.
6. **Timid deletion**: `mi-status.md:99` records that the ledger once called the 2,500-neuron timid deletion "ported"; the current ledger says "measured, not ported, in no champion" (ledger:120-124). Checked: neither champion's recipe contains timid neurons.
7. **Proprioception address**: readout is at `h_47` (final residual), the routing that is reported is at `L17/P2` (exec 41); the trigger is also at `h_47`. The ledger states both (ledger:51) but the report's table header "Zero-Backprop Ridge (`h_47[t]`)" invites reading it as a layer-17 property. Also, the 93.3 % figure is on a 2-expert held-out set with a 66.7 % majority baseline, which no summary states.
8. **Proprioception and consciousness**: no file supports "raises consciousness acceptance". NOT FOUND.
9. **"Geiping criterion passed"**: the report headline says 52.1 % / 100 % (WS report:40); the same paragraph admits the `h_ans = 100 %` is confounded by the router bias acting on the answer token, and that the natural-only ridge failed the criterion. The ledger carries only the 52.1 % / 95.8 % / 100 % numbers (ledger:116-118).
10. **`L9/H17` edit path**: the WS report says "zeroing `o_proj` columns" (`REPORT.md:134`); the ledger says `attn_o` rows are output dims, not heads, and the real path is `ATTN_GATE_PRE` at `-60` (ledger:86-89; `mi-status.md:70-72`). The refusal/consciousness effect of the ported record is unmeasured. Further, the newer ledger section in `wt-mi2` shows `L17/P2` heads are not causally induction heads, while `heads.py` still guards them.
11. **Denoised neural "shared experts"**: WS report:28 lists `L4/E39, L6/E78, L8/E92, L13/E72, L16/E92, L17/E7` as 100 %-always-on; the ledger:35 lists only `L1/E10, L6/E73, L13/E53, L14/E25`. `artifact_analysis.md:41-43` gives the longer list.
12. **Residual-norm tables disagree**: `ws_directions.res_norms` vs `exp2_prose_map.base_res_norm` differ by 0.955-1.590x (`artifact_analysis.md:17-20`); calibrated uses the latter. Any rebuild with the other table gives different scales.
13. **`d_prose` norm vs "alpha"**: the HF `alpha 0.35` multiplies a non-unit vector whose norm varies 43x across execs (2.5-11.7 % of residual); the engine's "alpha" is a percentage of residual norm. Same word, different knob (`local-engine.md:132-134`).
14. **Ungated neuralese**: the HF -54.2 % / 11/12 result was ungated, but its visible-reply spill was tested only at alpha 0.55, and its coding was never measured; on the engine the ungated records were a clear failure. No source states that an ungated, spill-free cartridge exists.
15. **`THINK` gate**: declared in the format, used by name in the neon plan (`SUMMARY.md:74-75`), never evaluated (`src/qualia.rs:325`; ledger:133-136). `lighthouse.q2` uses 4 RouteSoft gates with placeholder parameters (`T4_gates.md`, `T6_lighthouse.md`).
16. **Described as done, with no script, number or file**: `ctrl_p2_k000/k150/k250`, `ctrl_p12_k050`, `route_soft_l15` (cartridges exist, no battery log); the multi-term refusal recipe before the `weighted_write_scores` fix (`mi-status.md:41-43`); the archive's "router-logit steering" canary arms (in `exp3_canary_results.json`, not tabulated); the `L5/E111` self-gate (never built); per-trait ablation of hub experts (never run); `sycophancy`/`arcs` sample sizes; Lodestar's `research/*` scripts and JSON outputs (absent from the checkout); the `MI_ROUTERS=<gguf>` documented path was broken until fixed (`mi-status.md:18-20`).
17. **Archive `REPORT.md` links** point at `.../newinky/ref/...` without `erisinky/` (`mi-status.md:102`), and both artifact-inventory sections cite sandbox paths `/content/...` and `/home/iskam/src/vibe/newinky/ref/...` (WS report:277, NL report:155).
18. **`ref/research/` is untracked** while the ledger and MANIFEST cite files in it (`mi-status.md:103`); `ref/mi/corpus` was created to fix that for the KL corpora only.
19. **Loop-CD default**: every engine "greedy" measurement runs with `--loop-cd 0.35` (`tools/mi/README.md:313-314`; `mi-status.md:107-108`), so no engine number is a pure-argmax measurement, and the ledger's sampler row (0.25 from PyTorch) is not the engine's default.
20. **`MI` `eval_harness` grader history**: the swarm `battery_*.json` logs predate the grader fixes; MANIFEST's `7/7` / `6/7` postdate them. The two sets are not comparable, and no file says which logs are pre-fix other than `mi-status.md:59-64`.
