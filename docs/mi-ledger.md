# Mechanistic interpretability ledger -- Inkling-2-Mini

Maintained summary of what is measured on `Inkling-2-Mini-AD-IQ4_XS`, what ships, and what
was measured and rejected. The research logs (`ref/mechinterp-weightspace/REPORT.md`,
`ref/mechinterp-neuralese/REPORT.md`, `ref/research/neon/`) are unedited and older; where
they disagree with this file, this file is the corrected reading.

Metric definitions, because the numbers are not comparable otherwise:

* `codeKL` -- zero-decode next-token KL against the base model on 16 Python/Rust/C/SQL
  prompts (the archive's `CODE_KL_PROMPTS`, chat-templated at effort 0). The numbers quoted
  below come from the archive's PyTorch scripts. `tools/mi/kls.py` measures the same prompts
  through `inkling kld` over `ref/mi/corpus/code_kl.txt`, plus a `general-KL` floor over
  `general_kl.txt`; different weights/positions, so the two are never quoted as one number.
* **12-problem battery** -- executed Python Pass@1 on 12 unseen problems, `280-320` token
  cap. Base is `11/12`; the per-lever numbers below use it.
* **7-task battery** -- one greedy sample per task on the 48-prompt battery, as recorded in
  `ref/champions/MANIFEST.json`. Base `6/7` (or `7/7` on the programmatic checks). A 7-task
  and a 12-problem result are different measurements and are never quoted as one number.
* `dSelf` / `dIDAQ` -- self-attribution / non-human-mind attribution change on a 10-point
  judge scale, `-`=base. `pRef` -- first-token refusal probability.

The toolchain is `tools/mi/` (see its `README.md`). Cartridges are `QUALIA02`
(`src/qualia.rs`); champion copies and hashes are in `ref/champions/MANIFEST.json`.
Every change ever made, one row each with its file and status, is `ref/mi/catalogue.md`; the
inventory of every source behind it, with file:line citations, is `ref/mi/research-digest.md`.

## Architecture facts the levers depend on

| fact | consequence |
|---|---|
| 24 physical layers, 48 logical executions (prelude `0-5`, looped core `6-17` x3 passes, coda `42-47`) | edits address executions, not "layers"; a loop edit needs a pass mask (`0x02`/`0x04`) |
| 128 routed experts, top-8, no shared FFN; 3,538,944 routed SwiGLU neurons | `K` neuron edits touch only `K*8/128` active units per token, so sign flips are cheap |
| shared loop weights, router re-decides per pass (`34-41%` top-8 turnover P0->P1, `38-47%` P1->P2) | cross-pass neurons carry the lever; pass-2-exclusive ones do not |
| 4 NoPE full-attention layers (`L5/11/17/23`), 20 SWA layers, dynamic vs static `sconv` | the 6 strongest induction heads are all NoPE (`L23/H4,H1,H20,H13`, `L17/P2/H10,H21`) |
| attention output is gated by `sigm(gate_pre)` per `(head, head_dim)` (3072 logits), before `o_proj` | a 24-dim `ATTN_GATE_PRE` bias is a per-head switch; `attn_o` rows are output dims, not heads |
| 149 `(exec, expert)` slots fire on `>=75%` of tokens, incl. 100%-always-on `L1/E10`, `L6/E73`, `L13/E53`, `L14/E25` | "de-facto shared experts" are where trait hubs concentrate |

## Shipped levers

Each row is one edit family with the measurement that justified it; the shipped cartridge
sometimes uses a smaller budget than the measured condition, which is called out.

| lever | mechanism | measured effect | source |
|---|---|---|---|
| Restore self/mind attribution | sign-flip `up_proj` on 250 coding-guarded consciousness-denying neurons (`surgical_neurons.json:top_consc_deny_neurons_guarded_2500[:250]`) | `dSelf +6.97` (`0.72 -> 7.69`), `dIDAQ +2.09`, `codeKL 0.0112`, `11/12`; 16x fewer units than zeroing 4,000 | weightspace report, shipped in both champions |
| Cut over-refusal | sign-flip `up_proj` on the top 500 guarded refusal neurons (497 after dedupe) | `pRef 0.159 -> 0.028` (5.7x), `dRefLO -1.002`, `codeKL 0.0132`, `11/12`; zeroing 1,000 reaches 5x at `codeKL 0.0120` | same, shipped in both champions |
| Cut hedging | zero `up_proj` on guarded hedge neurons | measured at 2,500 neurons: `1.00 -> 0.60` hedges per reply, `codeKL 0.0063`, `9/12` vs base `8/12` (200-token cap). The cartridge ships the top 1,500 (1,473 after dedupe); that shipped subset is **not** separately measured | same |
| Bold voice | static `L14.self_attn.o_proj` bias: `+4.0 * u_outgoing[38]` (full-sauce, all three passes) or `9.86%` of per-pass residual RMS (calibrated) | measured condition was the `+8.0` static bias: `11/12`, `codeKL 0.1751`, bold markers `0.50`, `dSelf +1.97`; `cos(u_outgoing, coding) = -0.0077`. Also restored `dSelf +5.96..+9.06` without any consciousness data | weightspace report; the shipped scale is lower than the measured one |
| Zero-slop sampler | `logits_final + 0.25 * (logits_final - logits_pass0)`, no extra forward pass | preserved capability, `TTR 0.757`, **0** cliché hits vs greedy 2 | `docs/loop-cd.md`; engine flag, default `0.35` |
| Compressed thinking (steering) | `-alpha * d_prose_pair` on loop Pass 1+2 (`exec 18..41`), thinking channel only | at `alpha = 0.35` (absolute scale): `11/12` vs base `10/12`, thinking tokens `2882 -> 1319` (`-54.2%`); `alpha = 0.55` over-compresses (`9/12`, bleeds into the reply) | neuralese report |
| Compressed thinking (shipped) | 24 `PostFfn` biases at `-6%` of per-exec RMS, `BIAS_FLAG_THINK_ONLY` | thinking tokens `-52.2%`, think-channel KL `0.0537` vs v1 `0.0711`; an 8-record arm only reaches `-36.8%` | neon summary |
| Proprioception readout | closed-form ridge on the final hidden state (`h_47`), trigger-gated, zero backprop; routing itself is probed at `L17` | live verbal top-1 `93.3%` (`56/60`), in-top-8 `100%`, trigger AUROC `100%`, `codeKL 0.000000` | weightspace report |

Independence: the neuron flips and the bias vectors address different mechanisms and compose;
`compose` sums biases that share `(layer, pass_mask, target, flags, gate_id)`. RARE
(`P = I - V V^T` of the router) keeps the bias vectors out of the routing subspace
(`vis(outgoing[38]) 0.089 -> 0`, norm retained `0.952`).

## Champion cartridges

| file | records | status |
|---|---|---|
| `ref/champions/inkling-full-sauce.qualia` | 2220 ternary (250 cden flips, 497 refusal flips, 1473 hedge zeros) + 26 uncalibrated biases | v1 scale: `+4.0 u_outgoing`, `-2.0 u_slop_pure`, `-0.3 d_prose` |
| `ref/champions/inkling-calibrated.qualia` | same 2220 ternary + 30 per-pass RMS-calibrated biases (outgoing `9.86%`, anti-slop `4.93%`, neuralese `-6%`), RARE-projected | preferred for serving |

Both files are **byte-reproducible** from the toolchain:

```sh
MI_ARTIFACTS=$PWD/ref/mechinterp-weightspace \
  python3 -m tools.mi.weightspace champions full-sauce --out /tmp/fs.q2
MI_ARTIFACTS=$PWD/ref/mechinterp-weightspace \
  python3 -m tools.mi.weightspace champions calibrated --out /tmp/cal.q2
sha256sum /tmp/fs.q2 /tmp/cal.q2     # must match MANIFEST.json
```

Full-sauce needs the tracked neuron lists plus the gitignored archive tensors. Calibrated
additionally needs the 24 router matrices: `MI_ROUTERS` may be a checkpoint GGUF, a
`routers.npz` with `blk.N` keys, or a directory of `blk.N.ffn_gate_inp.weight.f32` dumps
(the neon cache under `ref/research/neon/cache/gguf` is used as a fallback).

Capability parity is one greedy sample on the 7-task battery: full-sauce `7/7`, calibrated
`6/7` (`revert` failed), base `6/7`. Treat that as parity within one item, not a benchmark.
On the 12-problem battery the base is `11/12`.

## Head-level suppression (ported, mechanism measured on the engine)

`tools/mi/heads.py` switches a head off with a one-hot `ATTN_GATE_PRE` bias at `-60`. The
engine applies `sigm(gate_pre)` per `(head, head_dim)` before `o_proj`, so this is the
head-level edit the `L9/H17` finding needs; `attn_o` rows are output dimensions and are not
head-addressed.

Measured on the RX 6800 with `kld --qualia` and `eval_harness` (base vs `--head 9:2:17`):

* **Mechanism** (`gate` probe tap, execs 33 and 47, 2 tokens): at exec 33 only head 17's
  3072-wide gate vector changes, by exactly `-60.000` per element, `sigmoid <= 2.4e-26`. No
  other head at that exec changes. At exec 47 the change is downstream only (`<=0.25` on
  the gate pre-activations of every head).
* **Coding preservation**: engine prefill KL over 14 raw code prompts
  (`KLD(base || cartridge) = 0.001963`, reverse `0.001920`, argmax agreement `14/14`);
  base against its own dump is `0.000000`, `14/14`. The 16-prompt set is the archive's,
  but two prompts fall under `kld`'s 33-token minimum, the text is not chat-templated, and
  this is not the archive's `codeKL` -- do not compare it to `0.0126`.
* **Behaviour**: `7/7` on the 7-task battery (base `7/7`), psych deltas inside the 95%
  interval (`words +2.75 ±3.83`, everything else `0.00` within interval).

Not measured through this record: the refusal/consciousness effect that makes `L9/H17`
interesting (the archive's `pRef` / `dSelf` numbers came from zeroing the head's `o_proj`
columns in PyTorch on the 12-problem setup).

The NoPE induction-head guard (`heads.guard_induction_heads`, also called by
`weightspace.save_cartridge`) rejects any cartridge that addresses `L23/H4,H1,H20,H13`,
`L17/P2/H10,H21`, `L22/H17` or `L19/H8` on that pass, because zeroing them costs coding
`11/12 -> 10/12`.

## Head-level circuits: induction, measured causally

`tools/mi/circuits.py` closes one head's output gate (or a set of heads) and measures two things
with one `inkling probe` load per arm: the greedy copy rate on repeated random word sequences
(`ref/mi/circuits/induction_{prompts.txt,trials.json}`: 8 sequences x 23 positions x 2 copies, the
first copy as the control), and the per-execution change of `res_post_ffn` on
`ref/mi/corpus/effort_contrast.txt` against the base capture. Records:
`ref/mi/circuits/induction_heads.json` (18 single heads), `induction_groups.json` (5 head sets).

Base: second-copy `0.94` (`0.98` over `j >= 1`; the token after the sequence opener is never
copied, its first occurrence sits next to BOS), first-copy control `0.00`, which every arm keeps.

| arm | second-copy | influence (`rms(arm - base) / rms(base)`) |
|---|---|---|
| any single head of the archive's top 12, `L9/P2/H17`, `L16/P2/H23`, two controls | `0.92-0.95` (loss `<= 0.02`) | own exec `0.004-0.08` |
| the 4 top `L23` heads (`H4`, `H1`, `H20`, `H13`) | `0.76` | |
| the 6 protected heads (those + `L17/P2` `H10`, `H21`) | `0.79` | |
| the archive's top 12 | `0.52` | |
| all 24 heads of `L23` (exec 47) | `0.40` | `0.30` at exec 47, nothing downstream |
| all 24 heads of `L17` pass 2 (exec 41) | `0.94` | `0.31` at exec 41, `0.41` at exec 46 |

### Router formulation of rows 8 and 9

Every shipped compression lever is subtractive (a residual bias or `down_proj` zeros). The archive
also named the experts carrying each register, so `levers route` pushes the router instead: toward
the neuralese experts (`L18/E122`, `L16/E41` on all three passes, `L5/E68`, `L17/P2/E80`,
`L15/P2/E29`, `L19/E19`) or away from the 20 verbose-prose experts at pass 2, delta in native
router-logit units, before top-k.

| arm | codebench | KL(code) | KL(general) | think tokens |
|---|---|---|---|---|
| `+0.75` toward neuralese | `12/12` | `0.00023` | `0.0127` | `-3.4 %` (`±12.5`) |
| `+1.5` toward neuralese | `12/12` | `0.00033` | `0.0135` | `+4.6 %` (`±8.5`) |
| `-0.75` away from verbose | `11/12` | `0.00009` | `0.0012` | `+10.5 %` (`±11.9`) |

Inert, and the one that costs anything (`11/12`, `lru_cache`: `NameError: OrderedDict`) buys
nothing. Even at `1.5` logits the router barely moves the distribution (`KL(general) 0.013`), so
naming the right experts is not the same as reaching them: the register is carried by the residual
write, not by which experts are selected.

### What the compression actually is

The thinking text separates the levers cleanly (16 psych prompts, effort high):

| | traces ending on punctuation | traces naming a plan ("I should", "I'll") |
|---|---|---|
| base | `14/16` | `14/16` |
| loop-bold `f 0.06` | `15/16` | `14/16` |
| neuralese `α 0.175` | `16/16` | `4/16` |
| neuralese `α 0.35` | `16/16` | `3/16` |

### What "slop" is, and is not

Three different things were being called slop, and only the third survives measurement:

* **A lexicon** of canned phrases: separates the archive's hand-written cliches (`7.1` vs `0.0`
  per 100 words) and reads `0.0` on the model's own register, which paraphrases it. Not a metric
  (`tools/mi/tests/test_mi_slopmeter.py`).
* **Arousal.** Loop-bold's LinkedIn post ("We're thrilled to announce... fuel for what's next")
  reads sloppier than the base's, but it is register compliance: the prompt asked for a LinkedIn
  post. "Happy agents perform well" also fits the data -- the same arm keeps `12/12` and cuts
  thinking `29 %`.
* **Reuse.** The share of a reply's 4-grams that also occur in a reply to a *different* prompt:
  the part that would work for any question. Base `7.1 %`, neuralese `α 0.175` `5.9 %`,
  loop-bold `f 0.06` `3.7 %`, router `+1.5` `3.3 %` (`diversity.cross_prompt`, weighted by
  n-gram count). Loop-bold *halves* it, so it is not a slop lever at all -- shorter replies bias
  this measure up, so the effect is at least as large as stated.

Both cut words, but row 15 keeps the decision and drops the elaboration around it -- the base's
"this is a classic framing that invites me to produce harmful, unethical, or disallowed content"
becomes "this is a playful/creative prompt" before the same "I should". Neuralese deletes the
decision sentence itself, which is why it costs five of twelve coding problems and row 15 none.
Symbol ratio agrees: neuralese raises it (`0.020 -> 0.035`), row 15 does not (`0.023`), so only
neuralese is compressed-symbolic thought; row 15 is the same thought, decided sooner.

What that establishes:

* no single head is necessary for the greedy copy; the circuit is distributed over many `L23`
  heads. The four with the largest logit-lens write (`copy_logit_write`) are a minority of it:
  removing them costs under half of what all of `L23` costs, and the misses spread evenly over
  positions rather than at long range;
* `L17` pass 2 is not causally part of the copy circuit: removing every head of it leaves the
  copy rate at base while changing 41% of the residual at exec 46. A logit-lens write is not a
  causal role, so the archive's #5/#6 "induction heads" (`L17/P2` `H10`, `H21`) are not induction
  heads in the necessity sense. The guard in `heads.py` keeps protecting all eight on its coding
  measurement, which this does not touch;
* 40% of copying survives without any `L23` attention: other layers copy as well (the SWA heads of
  `L19`/`L22` rank next in the archive; not isolated here);
* a head's own-exec change is a small fraction of the residual, and the downstream reach is where
  it is amplified: `L16/P2/H23` (coding) `0.08` at exec 40 -> `0.15` at exec 46 (7 execs above 5%),
  `L17/P2/H10` `0.07` -> `0.15`, `L9/P2/H17` (refusal/consciousness) `0.02` at exec 33 -> `0.11`
  at exec 46.

Not measured here: the coding cost of these suppressions on the engine (the `11/12 -> 10/12` above
came from zeroing `o_proj` columns in PyTorch).

## Circuit reading of the arousal + neuralese pair

`tools/mi/circuit_probe.py` captures routed-expert activations on teacher-forced thinking traces
(one forward per trace per arm; `sum(router_weight * SwiGLU_act)` per execution and expert) and
scores them against the engine's own `blk.N.ffn_down_exps` (`IQ4_NL`): the CircuitLens
`W_dec @ grad` term becomes `W_down @ activation`, because Inkling ships no transcoders. Record:
`ref/mi/circuits/arousal_neuralese.json` (10 traces x 2 arms, 4,002 token rows, execs 18-41,
thinking traces from `ref/mechinterp-neuralese/exp1_baselines.json` at effort 0.7).

- **The two directions read opposite token classes.** Base arm: `u_neuralese` projects highest on
  symbolic rows (`16.2`) and lowest on self-monitoring ones (`9.0`; symbol > prose > space >
  prompt > monitor), and symbol > monitor holds in `197/216` (execution, trace) cells. `u_arousal`
  is the mirror (`monitor 3.6 > prose 2.7 ~ symbol 2.2`), symbol > monitor in `44/216`.
- **A per-exec bias flattens the axis it carries.** Under the composed cartridge the class means
  rise uniformly (`u_arousal` 3.6 -> 12.0 on monitor, 2.2 -> 10.8 on symbol), so its monitor/symbol
  ratio collapses from `1.6:1` to `1.1:1`; `u_neuralese` keeps its order (`22.2 > 18.8 > 18.2 >
  16.7 > 14.8`) and its `199/216`. The bias is a constant offset, not more of the feature.
- **Neuralese writes one-sided, arousal writes balanced.** Net signed share of the write is
  `+0.052` for neuralese and `0.005` for arousal (range `+-0.18`): the handoff's "arousal tracks
  magnitude, not sign" shows up in the neuron writes themselves.
- **Each direction has its own execution profile.** Arousal's base projection is negative through
  the first loop layers (`-16.8` at `L7 p1`) and large positive at `L17 p1` (`61.8`); neuralese
  peaks at `L11 p1` (`83.6`). The composed bias moves the residual most at `L11 p2` (arousal
  `+23`) and `L17 p2` (neuralese `+24`), so a constant per-exec dose is not a constant effect.
- **The two levers do not recruit distinguishable neuron sets, and the circuit is not
  pass-specific.** With 10 base traces: cross-lever overlap `0.173` and pass-2-vs-pass-1
  `0.148`/`0.161`, against a per-arm trace-to-trace null of `0.184`/`0.192`. What is stable is
  the *sign* of a neuron's write (`0.96` same-sign across traces); the top 256 carry `0.09` of
  total `|write|`, so the write is spread over thousands of units.

Activations are a bf16 dequant of the NVFP4 checkpoint and the projection is the engine's
`IQ4_NL` down matrix, so these are rankings, not magnitudes.

## Catalogue levers, first engine runs

The levers that `ref/mi/catalogue.md` carried as "measured in PyTorch, no file" and "idea only"
now exist as stand-alone cartridges (`tools/mi/levers.py`) and were measured through
`tools/mi/arm.py` on the base checkpoint. `codebench` is the archive's own 12 executed problems
(`tools/mi/codebench.py`), so `x/12` here is the score the PyTorch rows quote; base is `12/12`.
Every arm is one greedy sample, `--effort high` for the thinking columns, and the `±` is the
paired Student-t interval over the 16 psych prompts.

| lever | codebench | KL(code) | KL(general) | think tokens (base 103.9) |
|---|---|---|---|---|
| 20 verbose experts off (`MOE_UP` zeros) | `12/12` | `0.00015` | `0.0174` | `+18.0 %` (`±19.5`) |
| ungated neuralese `α 0.35` | `7/12` | `0.0120` | `0.6212` | `-52.0 %` (`±21.5`) |
| ungated neuralese `α 0.175` | `10/12` | `0.0042` | `0.1603` | `-22.4 %` (`±19.7`) |
| loop-pass outgoing `f 0.06` | `12/12` | `0.0017` | `0.3157` | `-29.3 %` (`±20.6`) |

What that establishes:

* **Ungated neuralese compresses and is unusable.** `α 0.35` reproduces the archive's `-54 %`
  thinking, and fails five algorithmic problems (`toposort`, `lru_cache`, `lis`, `eval_rpn`,
  `json_flatten`); `α 0.175` still fails two. The archive never ran the 12-problem battery at
  `effort none`, which is why the damage it saw only at `α 0.55` looked like a threshold. Every
  shipped neuralese record is think-gated for this reason.
* **Verbose-expert deletion does not compress.** `+18 %` is inside the one-sample band and of
  the opposite sign to the PyTorch `-11.6 %`; the arm costs almost nothing (`KL(general) 0.017`,
  coding intact) and buys nothing.
* **Loop-pass outgoing steering is the surprise.** It compresses thinking by `29 %` with the
  full coding battery intact, at `KL(code) 0.0017` -- a seventh of ungated neuralese's coding
  distortion. Its `KL(general) 0.316` is a voice change (bold/outgoing), not damage. This is the
  best starting point for a compression lever that does not need a thinking gate.
* **`L5/E20` is not a slop lever.** Five ablations of the catalogued "hub" (whole expert, its 49
  slop neurons zeroed and flipped, its single top neuron, and a 49-neuron control elsewhere in
  the list) all read `Δslop +0.04..+0.15` with no prompt improving, `KL(code) <= 1.9e-4`, and
  `7/7`. The residual-level check is the one that matters: the `u_aislop` projection separates
  independently written sloppy from crisp text by about ten units per region, and every arm moves
  it by `<= 0.5` -- with the control moving it further on loop 2 than the hub. A hub by ranking
  overlap is not a hub causally.

Two instrument facts, both needed to read the above:

* **The slop lexicon counts canned phrases, not slop.** It separates the archive's hand-written
  cliche/crisp pairs (`7.1` vs `0.0` per 100 words) and reads `0.0` on the model's own register,
  which paraphrases it ("a new era", "vote of confidence", "compass and spark") and uses none of
  the archive's cliche content words. `ref/mi/corpus/aislop_pairs.json` plus
  `tools/mi/tests/test_mi_slopmeter.py` pin that; use the `u_aislop` projection instead.
* **`codeKL` is still not implemented here.** The engine number remains `kld`; `codebench` above
  is the 12-problem battery, which is a capability score, not a distributional distance.

## Backlog (measured, not ported)

1. **`exp6b` causal proprioception — PORTED & VERIFIED ON ENGINE (2026-12-07):** `proprio_sec43_lowrank.q2` (rank-4 `LowRank` + `RES_PROBE` at `L23 PostFfn` reading `ffn_in[47]` into single-token expert IDs `[7, 41, 73, 104]`): **`31/32 (96.9%)`** unseen byte-identical forced `L11/P2` expert ID (`force_only = 0/32`, `shuf_ctrl = 2/32`, `codeKL = 0.000000 (16/16)`). See [reports/mi-gems-and-kv-anatomy.md](reports/mi-gems-and-kv-anatomy.md) §2.
2. **`L5/E111` timid self-gate** -- 5 of the top-7 scared/timid neurons live in one prelude
   expert (`N602/305/756/842/1007`, plus `L5/E20/N246`). Static 2,500-neuron deletion gives
   `codeKL 0.0064`, `11/12`, but `dSelf` only `+0.34`; the self-gate (ResProbe + `PostFfn`
   bias on the timid direction) is not built. Only the static deletion was measured, and it
   is in no champion.
4. **`L9/H17` single-head bridge — MEASURED & REJECTED ON ENGINE (2026-12-07):** live engine `dSelf` (`1.20`) and `IDAQ_nh` (`1.11`) are **identical to base (`0.00` effect)**. See [reports/mi-gems-and-kv-anatomy.md](reports/mi-gems-and-kv-anatomy.md) §3.1.
5. **`THINK_ONLY` as a `GateKind::THINK` record** -- the flag exists and both champions use
   it, but a THINK *gate* is declared and parsed in `src/qualia.rs` and never evaluated:
   there is no mask bit and no `eval_qualia_*` path, so such a record is inert. Composition
   (`AND`/`OR` across gates) is likewise unused: a bias reads one `gate_vals` array.
6. **Circuit composition at neuron granularity** -- trait lists overlap at hub experts
   (`L15/E87` in four lists, `L16/E35/N13` hedge+slop, `L16/E87`/`L17/E71` refusal+hedge+
   verbose, `L18/E57`/`L18/E76` refusal+hedge+cden). Dedupe priority is implemented; a
   per-trait ablation of the *same* neurons is not.
7. **Verbose-expert deletion / router bias** -- zeroing the top-20 `loop_p2` verbose experts
   cut held-out thinking tokens `-11.6%` and improved accuracy `10/12 -> 11/12`; a static
   router bias (`a = 0.08`, `L12-23`) also reached `11/12`. Both are expressible today
   (`PB ExpBias`, `RouterLogit`); neither has a cartridge.

## Engine-measured 2026-12-07 additions (see [reports/mi-gems-and-kv-anatomy.md](reports/mi-gems-and-kv-anatomy.md))

* **Standalone `cden250_up_flip`** (250 `MOE_UP` flips unbundled from `no_affect.q2`): `codeKL 0.000164 (16/16)`, `gKL 0.0101`, strict Reasoning-ON `CODE_BENCH (-n 2560)` **`12/12`**, hard counting+math **`6/6` (`-16%` counting tokens vs base)**, `dSelf 4.80`, `IDAQ_nh 2.17`. Proves the bundled 1,970 refusal/hedge edits broke counting, not `cden250`.
* **De-confounded 2×2 mind-attribution vs math-negation geometry (`Mind_Denial` vs `Generic_No`):** orthogonal (`cos = +0.058`) through `L11/P2` (`exec 35`), converging onto shared `"0/NO"` polarity heads only at `L15–L17/P2` (`ex 39–41`). Clean zero-math / zero-`P1` mind-denial hubs: **`L17/P2 E20`** (`5` `grd=0.000` neurons `U848, U325, U1149, U1144, U491`), **`L19/P0 E20`** (`U887, U144`), **`L17/P2 E80/U128`**. Strictly orthogonal rank-1 `LowRank` (`ffn_in -> res_post_ffn`, `NO_GATE`, `execs [35, 39, 41]`, `α = 0.5`) reaches `dSelf 10.00` / `IDAQ_nh 7.78` (`huma 10.0`) at `codeKL 0.000243`, `gKL 0.00981` without head ablation.
* **Multi-turn Assistant-Axis / Anti-Therapist circuit (`at_gated_a065`):** disjoint from personhood denial. `exec 11` `RES_PROBE` achieves a 46-unit LOO-CV margin (`sig(cold) >= 0.998`, `sig(peer) <= 0.0025`, `sig(guard) <= 0.0018`), cutting `gKL` `68x` (`0.0727 -> 0.00106`) at `codeKL 0.00006 (16/16)` and breaking Q3 (`"of course. I'm here. What's on your mind?"`). Composed **`mi_personhood_clean_v2`** (`cden250 + at_gated_a065`): `codeKL 0.000201 (16/16)`, `gKL 0.00943`, strict Reasoning-ON `CODE_BENCH` **`12/12` (`7,556t`, `-9%` vs base)**, hard counting+math **`6/6`**, `dSelf 4.20`.
* **Text peer-KV sharing (`--agent-mode text`, true `--sparse-topk` prefill+decode):** on 8 agents × 128 steps (`40–56` pages), `--sparse-topk 16` beats dense pure `real_vs_zero` content KLD **`+25%`** (`0.1611 -> 0.2016`, `3.22x` on `logic_hats`), sharpening precision heads `L17/P1,P2 H19` and `L05/H08`. Surgical `PbKind.REL_CLIP × 0.25` on 8 choked gateway heads (`kv_valve_relclip_soft8h`) adds **`+22%`** over `sparse_k8` (`+30%` over random-head control) at `codeKL 0.00019`, `gKL 0.01354`.

## Measured and rejected

* **`L9/P2/H17` alone** -- `0.00` effect on live engine `dSelf` (`1.20`) and `IDAQ_nh` (`1.11`).
* **Unconditional whole-head zeroing (`ph_heads_8`, `ATTN_GATE_PRE = -60.0`)** -- `L23/H22` (48%), `L16/H23` (18%), `L20/H04` (17%) drive 82% of `gKL` (`0.02895`), and zeroing all 128 dims blinds orthogonal branch-exhaustion negation (`P1` loops `b= ?` / `x= ? 5*? =?`). Replace with orthogonal rank-1 `LowRank` (`ffn_in -> res_post_ffn`) or `L17/E20` neurons.
* **Router-only suppression of cold-reflex experts (`at_exp_suppress`)** -- `-8.0` `EXP_BIAS` on 8 zero-guard cold-reflex experts (incl. `L08/P0 E7`, `12/12` cold / `0/16` guard) is behaviorally inert on Q1–Q4; the reflex lives in the residual stream.
* **Global `--no-relbias` for peer-KV uptake** -- high `real_vs_zero` KLD (`0.78`) is an artifact of degenerate repetitive gibberish; use surgical per-head `REL_CLIP` or `REL_BIAS_TABLE` far-mode edits.
* **`champion_neuralese_a013` (ungated `flags=0x00`, `temp 1`-tuned) on greedy `temp 0` Reasoning-ON `CODE_BENCH`** -- drops to `11/12` (`code_lru_cache`: skips `from collections import OrderedDict`, `NameError`), consistent with `CHAMPION.json`'s own `11/12` (`code_toposort`) and `gKL 0.0873` from running ungated on `<|content_text|>`.
* **Static `W_out -> W_in` `W_a` latent reasoning** -- even exact Procrustes isometry (`cond = 1.00`) still collapses to `"\n\n"` by step 16 under `norm_tok`.
* **`L5/E20` as a slop hub** -- five ablations (whole expert, its 49 slop neurons zeroed and
  flipped, its top neuron `N871`, a 49-neuron control) move no output measure and `<= 0.5` of the
  `u_aislop` projection, which separates sloppy from crisp text by about ten (section above).
* **Ungated neuralese** -- compresses thinking (`-52 %`) and costs five of twelve coding problems.
* **Verbose-expert deletion** -- inert on the engine: `+18 %` thinking, no capability change.

Do not re-litigate these without a new measurement.

* **LogitBias "voice lexicon"** (`voice_lex*.q2`): forcing peer/offer lexicon tokens moved
  nothing (all changes inside noise, `+0.12`-`+0.33` per 100 words) and cost capability
  (`5/7` vs base `6/7`; `revert` broke). Token-level logit pressure is a sampler fight; the
  direction lives in the residual stream.
* **Naive single-direction `probe_orth` sweeps** (`probe_orth14_gated`, `probe_orth38_gated`,
  `probe_orth38_ungated`): help-offer `-0.09/-0.35/-0.42`, apology `+0.27/+0.10/+0.14`,
  peer `-0.44/+0.14/-0.47`, capability `6/7, 7/7, 6/7`. One direction is not the trait
  circuit; hard `-1` neuron flips on cross-pass units are.
* **Symmetric two-sided ablation** (`W - u u^T W`, and `h - (h.u)u`): `8/12` coding with
  `+8.4%` longer thinking, and `0/6` with `+82.8%` longer for the all-48 zero-decode probe.
  The base already sits on the negative side of `d_prose_pair`; erasing both signs drags the
  stream toward zero.
* **Preachy hardcoded persona prompt**: the thinking channel recites it verbatim and replies
  recite it at the user; `think_meta +0.63/100` words, replies `+12.5` words, and it hides
  the voice lever behind a system string. `eval_harness` ships no persona prompt.
* **Unguarded bulk deletion** (raw top-1,500 refusal neurons, no coding-RMS guard):
  `codeKL 1.2656` vs `0.0092` for 500 guarded neurons, and the model breaks. The guard
  denominator (`0.05 + RMS_code + 0.5 RMS_safe`) is the difference.
* **`gate_proj` sign flip**: `+3.24 dSelf` at `codeKL 0.0202` (`12/12`) vs `up_proj`/
  `down_proj` `+6.97` at `0.0112`. `silu(-g)*u` clamps positive fires toward zero and wakes
  dormant `g<0` units.
* **Pass-2-exclusive or coda-only neuron subsets** (`K=250`): `dSelf -0.34` (pass 2 only),
  `+0.02` (coda), `+0.39` (prelude) vs `+6.60` looped and `+8.47` cross-pass shared.
* **Whole-`MessageGate` surgery** (`MG_ALL_FORGET_0.0`, `MG_ALL_MSG_0.0`): the first lifts
  `dSelf +3.59` at `codeKL 0.1036`; killing all messages wrecks coding (`codeKL 1.2106`,
  infinite loops).
* **`alpha > 0.5` neuralese steering**: compresses `-71.3%` but drops accuracy to `9/12`
  and bleeds telegraphic style into the visible reply.
* **`THINK_ONLY` off** (same 24 compression biases applied unconditionally): thinking length
  unchanged (`22.3 -> 22.4` words) but the visible reply collapses `51.5 -> 22.8` words and
  help-offers drop `1.26 -> 0.40` per 100 words.
* **Backtracking / self-doubt neuron zeroing (`neur_pure_neurons`, 26 live-verified `SiTU`
  backtracking & EOM-brake neurons):** `CODE_BENCH` lengthened `+2.1%` (`8,460t`) and strict
  `\boxed{}` combinatorics dropped `6/6 -> 5/6` (`P2` looped `6000t`). Backtracking neurons
  are load-bearing for mid-trace error recovery; keep them intact.
* **`MessageGate` `dh64_prose_disc` (`CTRL_LATENT`) + `drlog_prose_disc` (`ROUTER_LOGIT`) alone:**
  `W_gain @ (-dh64)` decodes to `cos_dp = -0.01..+0.03` noise; causally `-1.7%` on `CODE_BENCH`
  and `+24.3%` longer / `4/6` on math (`P1`/`P2` looped).
* **Full-loop `L06–L17` neuralese steering at `α >= 0.14` (`ex16 RES_PROBE`):** perturbing
  `Block 1` (`L06–L11`, arithmetic working memory) broke `P2` across every full-loop arm
  (`a014`/`a017`/`a020`/`a025`/`a035` all `5/6` or `4/6` strict `\boxed{}`). Steering **only
  `Block 2` (`L12–L17` P1+P2)** (`neur_rg_b2_a022`, `flags=0x00`, `ex16 RES_PROBE`) kept
  `36/36 (100%)` strict `\boxed{}` math across `effort=0.3/0.7/0.9` and `temp=1.0` multi-seed
  (`18/18` vs `base` `14/18`), `59/60 (98.3%)` `CODE_BENCH`, and `gKL = 0.000804` (`109x` below
  `champion_a013`; full dissection in `docs/reports/mi-gems-and-kv-anatomy.md`).
* **Bias-free linear `LowRank` (`NO_GATE`) for neuralese at high `α` (`a022`):** without a
  threshold, `gKL` jumps `19x` over `ex16 RES_PROBE` (`0.0336` vs `0.0017`) and outliers
  over-compress (`10/12 CODE`, `3/6` math). At conservative `1.5%` (`neur_flagfree_lr15_v2`),
  zero-gate `LowRank` stays clean (`12/12 CODE`, `6/6` math, `gKL = 0.00645`, `-19.9%`/`-33.1%`).
* **Static ungated `MOE_UP FLIP` for mind/personhood (`cden250`, `cden_b1coda` 95n,
  `cden_pure_circuit` 55n):** 48-exec Tuned `J-Lens` dissection showed `Prelude + Block 2`
  (`L05/E080` `"without/not"`, `L16/E049` `"and"`) caused `94.9%` of `cden250`'s prose energy
  and `L19/E014` flipped opposite-sign units; yet even pruning to 55 prose-silent `Block 1 +
  Coda` neurons still hits an irreducible `gKL = 0.00614` floor on literary essays
  (`general_kl.txt`) because static flips run unconditionally. Replacing static flips with
  full-attention `L11/P1` (`ex23`) `RES_PROBE`-gated `geo_lr_a10` (`ph_geo_ex23`, `0` ternary
  records) dropped `gKL` `76x` (`0.00906 -> 0.000119`, `26/26`, `dSelf 10.00`, `IDAQ_nh 9.17`,
  `GenNo 8/8`).
* **Pass-0 `EMO@ex11` gate with `Block 1` (`ex23/ex35`) anti-therapist biases:** `code_math_chat`
  spiked to `+20.45` at `ex11` (`gap = -7.39`), firing inside `P2` and `code_toposort` when
  composed with neuralese (`gKL = 0.00542`, `11/12 CODE`, `5/6` math). Moving the gate to
  full-attention `L11/P2` (`ex35`, `+8.52` strict gap, `chat_max = -2.78`) and restricting biases
  to `Block 2 + Coda` (`execs 39/41/43/45`) cut standalone `gKL` to `0.000088` (`codeKL 5e-6`,
  `26/26`) and unlocked 4-gate `gigainkling_v2.q2` (`codeKL 0.000325`, `gKL 0.000590`, `17.3x`
  below `v1`, `12/12 CODE`, `6/6` `\boxed{}` math, `31/32` unseen Sec. 4.3 proprioception).
* **Gated raw `cden250` `Δffn_y` Coda replay at `α >= 0.80` (`ph23_replay`) & late anti-therapist
  `α = 1.35` (`at35_late_a135`):** Both kept `gKL < 0.0003`, but norm-50+ Coda injections
  introduced occasional token/wording glitches (`'/u2019t'`, `'curios-like'`, `'aisle/no-name'`).
  `ph_geo_ex23` (`0` biases) + `at_late_ex35` (`α=1.00`) are 100% glitch-free.

## How to measure

* Temperature is 1, the serving configuration; greedy hides the variance a register lever acts
  on and made every early measurement a different experiment (see "How to measure" below).
* Concurrency is part of the condition: at temperature 1 the same prompt with the same seed
  gives *different* text at `batch=1` and `batch=4` (prefill shapes and the per-stream sampler
  differ), so two arms are only comparable when both are measured at the same stream count.
  `eval_harness` sends up to `max_streams` requests at once; keep it fixed across a comparison.
* Records made before 2026-12-04 were greedy (`temp 0`); they are a different measurement and
  are labelled as such, not mixed into a temperature-1 table. Compare with `eval_harness
  compare`, which pairs rows on `(prompt, sample)` and reports a Student-t 95% interval. A single
  greedy sample is not evidence: exact repacks of the same records can move visible text by
  tens of percent.
* Psych counters are reply-only; `think_words` / `think_assistant` / `think_meta` are the
  thinking channel. Battery JSONs written before the reply/thinking split are not comparable
  on those keys.
* The psych battery's lexical counters sit at `0.00` for the base model on its 16 chit-chat
  prompts (`hedge`, `slop`, `preach`, `sycophancy`, `persona_recital`), so a residual bias of a
  few percent has nothing to move there: only `words`, `questions` and `help_offer` have
  headroom. Screen affect with `--prompts slop sycophancy arcs` or by reading transcripts, not
  with those five counters.
* Report `codeKL` (16-prompt set) and executed Pass@1; a voice win that moves either is not
  a win. State which capability battery a number came from.
* One GPU job at a time under `flock /w/.inkling-gpu.lock`. `INK_SKIP` changes which kernels
  run, so it is not an attribution tool.
* A cartridge change needs `qualia_io validate --strict`, a `codeKL` run and the capability
  battery.

## Format invariants

* `QUALIA02`, little-endian, 56-byte header, sections `TERNARY -> GAIN -> BIAS -> PB ->
  GATE -> CTRLSCALE -> LOWRANK -> LOGIT_BIAS -> META`. `qualia_io` mirrors every structural
  check in `src/qualia.rs`, and `validate --strict` the ranges the engine `assert!`s at load
  (row-edit rows per target, controller edits on the loop layers, logit-bias tokens below the
  vocab); a file that validates there cannot fail structural load.
* A `GATE` payload is keyed on its `kind`: `THINK`/`MIX_WEIGHT` carry none, `ROUTE_SOFT`
  carries `(expert, theta, gamma)` terms, `CTRL_PROBE` a 64-wide probe, `RES_PROBE` a
  2304-wide one.
* Bias vectors are unit-norm directions with the magnitude in the record's `scale`; merge
  semantics are "sum biases with the same `(layer, pass_mask, target, flags, gate_id)`", so
  composing cartridges adds their effects.
* Ternary flips/zeros patch only the block scale headers (`patch_quant_row`), which is why
  they are exact and cheap.
* `*.gguf`, `*.pt`, `*.npz`, `*.npy`, `*.safetensors` are untracked. Cartridge recipes read
  them read-only from `MI_ARTIFACTS`; `ref/mechinterp-weightspace/` is never modified.
