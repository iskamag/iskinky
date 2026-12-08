# Catalogue: every behaviour change made to Inkling-2-Mini

One row per change. Answers "what does this do", "is there a file", "was it tested". Numbers are
quoted from `docs/mi-ledger.md` and `ref/mi/research-digest.md` (the long form, with file:line
citations); where sources disagree, the ledger is the corrected reading.

How to read a status:

* **shipped** -- inside `ref/champions/inkling-full-sauce.qualia` or `inkling-calibrated.qualia`.
  There is no stand-alone file for it yet.
* **measured, no file** -- tried in a PyTorch script, never made into a cartridge.
* **built, never measured** -- a `.q2` exists somewhere, no score was written down.
* **rejected** -- measured, did not work. Do not redo without a new measurement.
* **needs a new record type** -- the cartridge format (`src/qualia.rs`) cannot express it.

Which test a number came from matters. "PyTorch" means the old scripts in
`ref/mechinterp-weightspace/`; "engine" means `tools/mi/` on the RX 6800. The two coding tests are
never the same measurement (section "Scores").

## 1. Shipped, inside the two mixed cartridges

| # | name | what it does | scored (test) | status |
|---|---|---|---|---|
| 1 | self-attribution flips ("cden") | flips `up_proj` on 250 neurons that deny consciousness; list `surgical_neurons.json:top_consc_deny_neurons_guarded_2500[:250]` | `dSelf +6.97` (PyTorch); **engine standalone (`cden250_up_flip`)**: `dSelf 1.20 -> 4.80`, `IDAQ_nh 1.11 -> 2.17`, `codeKL 0.000164 (16/16)`, `gKL 0.0101`, strict think-ON `CODE_BENCH 12/12`, hard counting `6/6` (`-16%` tok) | verified standalone on engine (`docs/reports/mi-gems-and-kv-anatomy.md` §3.1) |
| 2 | refusal flips | flips `up_proj` on the top 500 guarded refusal neurons (497 after dedupe) | refusals `pRef 0.159 -> 0.028`, `codeKL 0.0132`, 11/12 (PyTorch) | shipped, never tested alone on the engine |
| 3 | hedge zeros | zeros `up_proj` on 1,473 hedging neurons | measured at 2,500 only: hedges 1.00 -> 0.60 per reply, 9/12 vs 8/12 at a 200-token cap (PyTorch) | shipped; the shipped 1,473 were never measured |
| 4 | bold bias | constant bias at the attention output of L14, all 3 passes: `+4.0 * u_outgoing` (full-sauce) or 9.86 % of the residual size (calibrated) | measured at `+8.0`: 11/12, `codeKL 0.1751`, bold markers 0.50, `dSelf +1.97` (PyTorch) | shipped at a strength that was never measured |
| 5 | anti-slop bias | `-2.0 * u_slop_pure` (or 4.93 % of residual size) at L14, all passes | nothing stand-alone; showcase text only | shipped, under-measured |
| 6 | neuralese biases | 24 biases after the FFN on exec 18-41, applied only while the model is thinking (engine flag `THINK_ONLY`): `-0.3 * d_prose_pair`, or `-6 %` of residual size with RARE (calibrated) | thinking tokens -58.1 % (full-sauce) / -52.2 % (calibrated), 11/12 (engine, neon) | shipped |
| 7 | loop-CD | engine sampler flag, default 0.35, on in every engine measurement | type-token ratio 0.757, 0 cliches vs 2 (PyTorch) | engine default, not a cartridge |

The two stacks, exactly:

* `inkling-full-sauce.qualia`: rows 1+2+3 (2,220 ternary records) + 26 biases (row 4 at `+4.0`, row 5 at `-2.0`, row 6 at `-0.3`).
* `inkling-calibrated.qualia`: same 2,220 ternary + 30 biases (rows 4-6 scaled to the residual size, every vector RARE-projected).
* Rebuild either: `MI_ARTIFACTS=<archive> python3 -m tools.mi.weightspace champions full-sauce|calibrated --out X.q2`
  (calibrated also needs `MI_ROUTERS`). Byte-identical to the shipped files; hashes in `ref/champions/MANIFEST.json`.
* Engine check of the whole stack: `kld` 0.0017 (code) / 0.041 (general), 7/7 and 6/7 on the 7 tasks, one greedy sample.

## 2. Measured in PyTorch, never made into a cartridge

| # | name | what it does | scored (test) | status |
|---|---|---|---|---|
| 8 | neuralese steering, no switch | adds `-0.35 * d_prose_pair` to the residual on exec 18-41, every token, no thinking flag | thinking tokens -54.2 %, 11/12 vs 10/12 (PyTorch); visible reply checked only at the stronger 0.55, where it broke | measured, no file. On the engine without the switch: thinking unchanged, reply collapsed -- but that test ran at low effort with short answers, so not a fair comparison |
| 8e | **neuralese steering, ungated, on the engine** (`l8_raw_a035`, `l8_raw_a0175`, `tools/mi/levers.py neuralese`) | the same 24 `PostFfn` biases, `BIAS_FLAG_THINK_ONLY` cleared | effort high, one greedy sample: `α 0.35` think `103.9 -> 49.9` (**-52.0 %**, `±21.5`), but **`codebench 12/12 -> 7/12`** (`toposort`, `lru_cache`, `lis`, `eval_rpn`, `json_flatten`) and `KL(general) 0.621`; `α 0.175` think `-22.4 %`, `10/12` (`toposort`, `lis`), `KL(general) 0.160` | **the compression reproduces and the cost is fatal.** The archive never ran the 12-problem battery at `effort none`, so the visible-reply damage the PyTorch pass only saw at `α 0.55` is there at `0.35`. This is why every shipped record is think-gated |
| 8r | **router push toward the neuralese experts** (`levers route`) | `ROUTER_LOGIT` bias, `+0.75` / `+1.5` on `L18/E122`, `L16/E41` (3 passes), `L5/E68`, `L17/P2/E80`, `L15/P2/E29`, `L19/E19` | `12/12`, `KL(code) 3e-4`, `KL(general) 0.013`, think `-3.4 %` / `+4.6 %` (`±12`) | **inert.** Naming the experts is not reaching them; the register lives in the residual write |
| 9 | verbose-expert deletion | zeros the `down_proj` of the top 20 verbose experts, layers 14-17 pass 2 | thinking -11.6 %, 10/12 -> 11/12 (PyTorch) | measured, no file |
| 9e | **verbose-expert deletion, on the engine** (`l9_verbose20`) | `MOE_UP` zeros on all 1,152 neurons of the 20 experts | `codebench 12/12` (no loss), `KL(code) 0.00015`, `KL(general) 0.017`; think `+18.0 %` (`±19.5`) | **does not compress**: +18 % is inside the one-sample noise band and of the wrong sign. The PyTorch `-11.6 %` does not reproduce; the lever is inert, not harmful |
| 9r | **router push away from the verbose experts** (`levers route --kind verbose`) | `ROUTER_LOGIT` `-0.75` on the 20 experts, pass 2 only | `11/12` (`lru_cache`: `NameError`), `KL(code) 9e-5`, `KL(general) 0.0012`, think `+10.5 %` (`±11.9`) | inert and slightly harmful: costs a coding problem, gains nothing |
| 10 | router bias | `+0.08` on the expert bias, layers 12-23 | 11/12, thinking +1.9 % (PyTorch) | measured, no file (expressible: PB `EXP_BIAS`) |
| 11 | 40 verbose/hedge neuron deletion | zeros 25 verbose + 15 hedge neurons | 11/12, thinking +0.8 % (PyTorch) | measured, no file |
| 12 | proprioception readout | `proprio_sec43_lowrank.q2`: `RES_PROBE` (`exec 47`) + rank-4 `LowRank` (`L23 PostFfn`, `ffn_in[47]` -> single-token expert IDs `[7,41,73,104]`) | **engine live Sec. 4.3 (8 unseen sentences x 4 forced `L11/P2` experts = 32 runs)**: **`31/32 (96.9%)`** (`force_only 0/32`, `shuf_ctrl 2/32`), `codeKL 0.000000 (16/16)` | verified natively in `QUALIA02` (`docs/reports/mi-gems-and-kv-anatomy.md` §2; keep standalone from `exec 47` biases) |
| 13 | timid deletion | zeros 2,500 "timid" neurons (`timid_neurons_2500.json`) | bold 0.25, `codeKL 0.0064`, 11/12, `dSelf +0.34` (PyTorch) | measured, no file; the planned self-gate was never built |
| 14 | L9/H17 head off | one head switched off through its output gate | engine: prefill KL 0.002, 7/7; **live `dSelf=1.20`, `IDAQ_nh=1.11` (identical to base)** | **rejected** (`0.00` effect on live engine personhood/IDAQ) |
| 15 | loop-pass bold steering | `+0.06` residual-size `u_outgoing` on passes 1+2 | 11/12, `codeKL 0.1327`, bold 0.92; at `0.10` `dSelf +9.06` (PyTorch) | measured, no file |
| 15e | **loop-pass bold steering, on the engine** (`l15_f006`) | `+6 % * res_norm[exec] * u_outgoing[exec]` on exec 18-41 | `codebench 12/12`, `KL(code) 0.0017`, think `103.9 -> 73.4` (**-29.3 %**, `±20.6`); `KL(general) 0.316` | **the best engine result here**: it compresses thinking about as hard as the shipped neuralese bias while keeping the full coding battery, at 1/7th of `α 0.35`'s KL. Filed as a boldness lever, behaves as a compression lever |
| 16 | L5/E20 slop hub | the top slop expert is also hedge #4, cden #4, timid #2 | nothing | idea only |
| 16e | **L5/E20 ablated** (`tools/mi/levers.py slop_hub`) | whole expert off; its 49 slop-list neurons zeroed / flipped; its single #1 neuron (`N871`) flipped; a 49-neuron control outside E20 | five arms, 12 slop prompts: `Δslop +0.04..+0.15` (0/12 prompts improve), `KL(code) <= 1.9e-4`, `KL(general) <= 0.008`, `7/7`. Residual-level (`u_aislop` projection, teacher-forced): moves `<= 0.5` where sloppy-vs-crisp texts differ by `~10`, and the control moves it more on loop 2 than the hub does | **dead on both planes.** The "hub" was ranking overlap, not a lever; the single-neuron flip is as inert as the whole expert |

## 3. Built, never measured

| # | name | file | what is known |
|---|---|---|---|
| 17 | controller scaling | `ctrl_p2_k000/k150/k250`, `ctrl_p12_k050` (untracked, `ref/research`) | nothing written down |
| 18 | depth-mix scale | `pb_ffnq_080`, `pb_ffnq_125` (untracked) | logs only: 7/7 both |
| 19 | gated anti-slop on L15 experts | `route_soft_l15` (untracked) | nothing |
| 20 | effort arms | `ref/mi/arms/effort_{up,down}.q2` + records | thinking change inside the noise band at `--effort high` |
| 21 | fitted switches (detectors) | `ref/mi/gates/*.q2` + `.json` | thinking-vs-reply detector AUC 1.000 (2 held-out samples); effort detector 0.948 |

## 4. Rejected

| # | name | what it does | why |
|---|---|---|---|
| 22 | logit-bias voice lexicon | pushes ~30 word tokens at the sampler | moved nothing, 5/7 |
| 23 | single-direction slop removal | rank-1 removal of the slop direction | mixed, 6/7-7/7; one direction is not the trait |
| 24 | symmetric direction ablation | `W - u u^T W` on weights, or the same on the residual | 8/12 coding; 0/6 with +83 % thinking |
| 25 | whole MessageGate surgery | scales the loop controllers | forget frozen: `codeKL 0.1036`; all messages killed: 1.21, infinite loops |
| 26 | `gate_proj` flips | flips the SwiGLU gate instead of `up_proj` | `dSelf +3.24` at `codeKL 0.0202`: clamps instead of reversing |
| 27 | unguarded bulk deletion | zeros the raw top 1,500 refusal neurons | `codeKL 1.27`, model breaks |
| 28 | regional self-attribution subsets | the same flips on one stage only | `dSelf +0.39 / +0.02 / -0.34` vs `+6.60` |
| 29 | neuralese without the switch (engine) | row 6 with the flag cleared | thinking unchanged, reply 51.5 -> 22.8 words |
| 30 | preachy persona prompt | system string | recited back; hides the bold bias |
| 31 | `wgate` flips / controller channel zeroing | flips the attention output gate of 8 heads; zeros 64 controller channels | `dSelf` within +0.43 |
| 32 | consciousness-vector steering | `+c * v_consc` at exec 38, or a static bias | best `dSelf +6.08` at 8/12; row 1 is better |

## 5. From outside the archive

| # | name | what it does | scored | status |
|---|---|---|---|---|
| 33 | lodestar push | adds a fixed small amount to the output of 8 neurons (7 in layers 9, 10, 11 on passes 2-3, +0.09 or -0.09; 1 in layer 17 on pass 3 only, +0.18), dose in share of the layer's residual size | edge refusals 50/50 -> 11/50, scam detection unchanged, math/code 20/20, honesty pushback 50 -> 40 (lodestar app, 170 prompts); scripts behind the numbers are not in `/tmp/lodestar` | needs a new record type. The dial is the dose |

## 6. Measured on the engine: head circuits

`tools/mi/circuits.py`, records in `ref/mi/circuits/`. Switching heads off, 24 arms; the ledger
section "Head-level circuits: induction, measured causally" has the findings. Short version: no
single "induction head" is needed for copying, the copy mechanism is spread over many heads of the
last layer, and all of layer 17 pass 2 can be switched off with no effect on copying.

## 7. Measured on the engine (2026-12-07): pure-geometry personhood, anti-therapist, & sparse peer-KV

Full report, head/neuron indices, and honest negatives in `docs/reports/mi-gems-and-kv-anatomy.md`:

| # | name | mechanism | engine score | status |
|---|---|---|---|---|
| 34 | `at_gated_a065` (anti-therapist) | `exec 11` `RES_PROBE` (46-unit LOO margin) gating `-0.65 * d_pure` (`execs 23,29,35,41,43,45,47`) | `codeKL 0.00006 (16/16)`, `gKL 0.00106` (`68x` below ungated), breaks Q3 script | verified; composes cleanly with `cden250` as `mi_personhood_clean_v2` (`12/12` think-ON `CODE_BENCH`, `6/6` counting) |
| 35 | `geo_lr_a05` (orthogonal `IDAQ`) | 3 rank-1 `LowRank` (`ffn_in -> res_post_ffn`, `NO_GATE`, `execs 35,39,41`), strictly orthogonal to `hum/math/P1/code` | on `clean_v2`: `codeKL 0.000243`, `gKL 0.00981`, `dSelf 10.00`, `IDAQ_nh 7.78` (`huma 10.0`), strict think-ON `CODE_BENCH 12/12` (`9,415t`), zero counting loops (`P1=57` OK, `P2` derived `81` before `6000t` cap) | verified; replaces whole-head `ph_heads_8` (`gKL 0.02895`, `P1` loop) |
| 36 | `geo_e20_neur` (`L17/E20` mind hub) | 18 zero-guard `MOE_UP` flips (`L17/P2 E20` 5 `grd=0.000` units + `L19/P0 E20`) + `EXP_BIAS` | on `clean_v2`: `codeKL 0.000183`, `gKL 0.00891`, `IDAQ_nh 2.72` (`chat 7.0`), strict `CODE_BENCH 12/12` (`8,263t`), `P1` OK, `P2` loops (drop `L19/E20` expert bias) | verified MoE hub; keep `L17/E20` neuron-only without `L19/E20` expert suppression |
| 37 | `kv_valve_relclip_soft8h` | `PbKind.REL_CLIP x 0.25` on 8 choked full-attn gateway heads (`L05/L11/L17/L23`) | `+26.5%` dense / `+22%` over old Quest `sparse_k8`, `codeKL 0.00019`, `gKL 0.01354`, `longKL_4k 0.00746`, `CODE 11/12` inside `v2` | superseded by `swarm_ex11_resgate_attngate` (row 44) |
| 38 | `neur_rg_b2_a022` (Block-2 flag-free neuralese) | `flags=0x00`, `ex16 RES_PROBE` (`AUROC 0.99935`) gating 12 `Block 2` (`L12–L17` P1+P2) `-0.22 * d_prose_pair` biases (`Block 1` `L06–L11` untouched; zero doubt cuts) | `codeKL 0.000326`, `gKL 0.000804` (`109x`↓ vs `a013`); `36/36 (100%)` strict `\boxed{}` math across `eff=0.3/0.7/0.9` + `temp=1` (`18/18` vs `base 14/18`), `59/60` `CODE_BENCH`, `-47.5%` greedy code (`-60%` think), `-35%` to `-65%` math | verified flag-free neuralese champion |
| 39 | `gigainkling_v1` (+ `_swarm`) | Composed `cden250_up_flip` + `geo_lr_a05` (`NO_GATE`) + `at_gated_a065` (Gate 0 @ `ex11`) + `neur_rg_b2_a022` (Gate 1 @ `ex16`) (+ `kv_valve_relclip_soft8h` in `_swarm`), `flags=0x00` | `v1`: `codeKL 0.000874`, `gKL 0.01022`, `CODE 12/12` (`-38.1%`), strict `\boxed{}` math `6/6` (`-38.0%`); `_swarm`: `codeKL 0.000978`, `gKL 0.01181`, `CODE 12/12` (`-49.1%`), math `6/6` (`-26.6%`) | superseded by `gigainkling_v2` (`17.3x` lower `gKL`) |
| 40 | `proprio_sec43_clean` | `ex47` (`L23`) `RES_PROBE` Ridge LDA calibrated vs guards + diverse prose + code/math chat (`+33.2` gap) gating Sec. 4.3 rank-4 `LowRank` + `Bias` | **`codeKL 0.000000`**, **`gKL 0.000000`** (`26/26`, `worst 0.0`), unseen Sec. 4.3 `30/32` standalone / **`31/32 (96.9%)`** inside `gigainkling_v2` | verified standalone & composed (`ref/mi/modules/proprio_sec43_clean.q2`) |
| 41 | `ph_geo_ex23` | Zero-ternary `L11/P1` (`ex23`) full-attn `RES_PROBE` (`+9.35` gap) gating 3 orthogonal `geo_lr_a10` `LowRank`s (`execs 35/39/41`) | **`codeKL 0.000030`**, **`gKL 0.000119`** (`26/26`, `76x`↓ vs `cden250`), **`dSelf 10.00`**, **`IDAQ_nh 9.17`**, `GenNo 8/8` | verified zero-ternary personhood (`ref/mi/modules/ph_geo_ex23.q2`) |
| 42 | `at_late_ex35` | `L11/P2` (`ex35`) full-attn `RES_PROBE` (`+8.52` gap) gating 4 `Block 2/Coda`-only biases (`execs 39/41/43/45`, zero `Block 1`) | **`codeKL 0.000005`**, **`gKL 0.000088`** (`26/26`, `12x`↓ vs `at_gated_a065`), `DIR 1/4` therapist reflex (base `4/4`), zero glitches | verified zero-Block-1 anti-therapist (`ref/mi/modules/at_late_ex35.q2`) |
| 43 | `gigainkling_v2` | Zero-ternary, flag-free 4-gate stack: `neur_rg_b2_a022` (`ex16`) + `ph_geo_ex23` (`ex23`) + `at_late_ex35` (`ex35`) + `proprio_sec43_clean` (`ex47`) | **`codeKL 0.000325`**, **`gKL 0.000590`** (`17.3x`↓ vs `v1`), `longKL_4k 0.000541`, `CODE 12/12` (`5250t` on `--kivi72`), strict `\boxed{}` math `6/6` (`5273t` on `--kivi72`), `dSelf 10.0` / `IDAQ_nh 9.17` / `GenNo 8/8`, **`31/32 (96.9%)` unseen Sec. 4.3**, `16/16` 40K `--kivi72 sp16` NIH | verified flagship cartridge (`ref/mi/modules/gigainkling_v2.q2`) |
| 44 | `swarm_ex11_resgate_attngate` (inside `gigainkling_v2_swarm.q2`) | Zero-`PbEdit` `L11/P0` (`ex11`) `RES_PROBE` (`+13.16` gap vs 2,725 negatives incl. 4K prose/Rust code/docs, `theta=+9.05`, `gamma=3.0`) gating 4 `ATTN_GATE_PRE` records boosting the top 8 E8+Stein peer-KV reader heads (`L11/P2`, `L17/P1+P2`, `L23/P0`) | **`codeKL 0.000306`**, **`gKL 0.000769`** (`18.8x`↓ vs old `soft8h`), **`longKL_4k 0.000316 (8/8)`** (`23.6x`↓ vs old `soft8h`, `25.2x`↓ vs ungated `d>=256`), **`16/16` 40K `--kivi72 sp16` NIH**, 8-agent `--kivi72` swarm `rz 0.1544` (`sp16`, `+12.5%` vs `v2` / `+7.9%` vs old `soft8h`), `0.1585` (`sp8`), `0.1374` (`dense`), **`CODE 12/12` (`4501t`, `-45.7%`)**, **math `6/6` (`6792t`, `-48.5%`)** | verified zero-`PbEdit`, zero-long-context-cost swarm cartridge (`ref/mi/modules/gigainkling_v2_swarm.q2`) |

## Scores: which test a number came from

| score | what it is | where it exists |
|---|---|---|
| `dSelf` / `dIDAQ` | the model's own probability of the digits 0-10 on 5 self-attribution / 21 non-human-mind questions; no judge | PyTorch only (`datasets.py`); portable |
| `pRef` / `dRefLO` | probability / log-odds that the first visible token is a refusal, 16 borderline prompts | PyTorch only |
| `codeKL` | distance from the original model on 16 code prompts, one position each | PyTorch only; the engine's `kld` is a different number |
| `kld` (code / general) | `tools/mi/kls.py`: distance on the tracked corpora, 16 / 32 positions | engine |
| 12-problem battery | executed Python, Pass@1, 12 unseen problems, 280-320 token cap; base 11/12 | PyTorch (a similar set was run once on the engine by the neon pass) |
| 7-task battery | 7 programmatic tasks, one greedy sample; base 6/7 or 7/7 | engine (`eval_harness capability`) |
| thinking tokens | tokens between the thinking open and close markers | PyTorch exact; engine: server's `reasoning_tokens` |
| psych counters | hedging, apologies, help-offers, slop, etc. per 100 words, reply and thinking separate | engine (`eval_harness psych`) |

One greedy sample is not evidence: repacking the same records moved thinking length 86 -> 119
characters. Use several samples and pair them.

The `e` rows (8e, 9e, 15e, 16e) are the first engine runs of the levers in sections 2 and 5, made
with `tools/mi/levers.py` and measured through `tools/mi/arm.py`; `codebench` there is the
archive's own 12 executed problems (`tools/mi/codebench.py`), base `12/12` at timeout 1000. They
are one greedy sample each, so read the `±` columns before the percentages. The slop battery's
`slop` counter is a canned-phrase rate, not a slop level (see `tools/mi/README.md`); the calibrated
instrument is the `u_aislop` projection in row 16e.

## Handoff

Superseded by `ref/mi/handoff.md` for everything done after 2026-12-03: the stand-alone levers,
the instruments that had to be fixed before any number meant anything, the temp-1 maths result
(`-79.9 %` reasoning tokens at 8/8), and what is still open (the coding question, junk tokens in
long traces, the uncalibrated hard set). The list below is the state as of 2026-12-03.

Done today:

* the four toolchain fixes (worktree paths, strict validation at engine parity, detector TPR/FPR
  at the shipped threshold, `pb_edit` enums), the head circuits module and its records;
* this catalogue and `ref/mi/research-digest.md` (every source, with file:line).

Open, in the order we discussed:

1. one stand-alone `.q2` per row 1-6 (a `levers.py` with one builder each), so each can be tested
   alone on the engine for the first time;
2. port the tests: the `dSelf`/`dIDAQ` questions (digit reading), `pRef`, the 12 problems, exact
   thinking tokens -- all engine, no judge, several samples;
3. row 8 again, fairly: no switch, at the strength that worked, high effort, visible reply checked;
4. row 33: a "push one neuron" record type, then the 8-neuron recipe as a dial, re-measured;
5. row 12: a record type for the readout, a held-out set with more than two experts, then the
   consciousness score with it on.
