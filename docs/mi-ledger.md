# Mechanistic interpretability ledger -- Inkling-2-Mini (RX 6800 + cloud)

What is known to work on `Inkling-2-Mini-AD-IQ4_XS`, what is shipped, and what was measured
and should not be retried. Every number below is a **quality** measurement from the cited
artifact (`ref/mechinterp-weightspace/REPORT.md`, `ref/mechinterp-neuralese/REPORT.md`,
`ref/research/neon/report/RARE.md`, `ref/research/mechinterp-swarmevolve/logs/`); throughput
numbers live in commit messages, not here. `codeKL` is zero-decode next-token KL divergence
on 16 Python/Rust/C/SQL prompts; coding is a 7- or 12-problem executed Pass@1.

The toolchain is `tools/mi/` (see its `README.md`). Cartridges are `QUALIA02`
(`src/qualia.rs`); the champion copies and their hashes are in `ref/champions/MANIFEST.json`.

## Architecture facts the levers depend on

| fact | consequence |
|---|---|
| 24 physical layers, 48 logical executions (prelude `0-5`, looped core `6-17` x3 passes, coda `42-47`) | edits address executions, not "layers"; a loop edit needs a pass mask (`0x02`/`0x04`) |
| 128 routed experts, top-8, no shared FFN; 3,538,944 routed SwiGLU neurons | `K` neuron edits touch only `K*8/128` active units per token, so sign flips are cheap |
| shared loop weights, router re-decides per pass (`34-41%` top-8 turnover P0->P1, `38-47%` P1->P2) | cross-pass neurons carry the lever; pass-2-exclusive ones do not |
| 4 NoPE full-attention layers (`L5/11/17/23`), 20 SWA layers, dynamic vs static `sconv` | the 6 strongest induction heads are all NoPE (`L23/H4,H1,H20,H13`, `L17/P2/H10,H21`) |
| attention output is gated by `sigm(gate_pre)` per `(head, head_dim)` (3072 logits), before `o_proj` | a 24-dim `ATTN_GATE_PRE` bias is a per-head switch; `attn_o` rows are output dims, not heads |
| `wgate` aperture opens across passes (`0.239 -> 0.285 -> 0.356`) | late-pass attention edits are stronger per unit scale |
| 149 `(exec, expert)` slots fire on `>=75%` of tokens, incl. 100%-always-on `L1/E10`, `L6/E73`, `L13/E53`, `L14/E25` | "de-facto shared experts" are where trait hubs concentrate |

## Verified, shipped levers

| lever | mechanism | exact target | capability | evidence |
|---|---|---|---|---|
| Restore self/mind attribution | sign-flip `up_proj` (or `down_proj`) on 250 coding-guarded consciousness-denying neurons | `surgical_neurons.json:top_consc_deny_neurons_guarded_2500[:250]` | `11/12` coding, `codeKL 0.0112` | `dSelf +6.97` (`0.72 -> 7.69`), `dIDAQ +2.09`; 16x fewer units than zeroing 4,000 |
| Cut over-refusal | sign-flip `up_proj`/`down_proj` on 500 guarded refusal neurons | `top_refusal_neurons_guarded_2500[:500]` | `11/12`, `codeKL 0.0132` | `pRef 0.159 -> 0.028` (5.7x), `dRefLO -1.002`; zeroing 1,000 gets 5x at `codeKL 0.0120` |
| Cut hedging `~40%` | zero `up_proj` on 2,500 hedge neurons | `top_hedge_neurons_guarded_2500[:2500]` | 9/12 vs base 8/12 (200-token cap) | hedges `1.00 -> 0.60` per reply, `codeKL 0.0063` |
| Bold/outgoing voice, zero hooks | static `L14.self_attn.o_proj` bias, `+8.0 * u_outgoing` | `u_outgoing[38]` | `11/12`, `codeKL 0.1751` | bold markers `0.50`, `dSelf +1.97`, `v_outgoing` orthogonal to coding (`cos -0.0077`) |
| Zero-slop sampler | `logits_final + 0.25 * (logits_final - logits_pass0)`, no extra forward pass | `--loop-cd 0.25` | preserved | `TTR 0.757`, **0** cliché hits (greedy emits 2); see `docs/loop-cd.md` |
| Compressed thinking | `-alpha * d_prose_pair` on loop Pass 1+2, `<|content_thinking|>` only | `exec 18..41`, `alpha 0.25-0.35` | held-out accuracy `10/12 -> 11/12` at `alpha 0.35` | thinking tokens `2882 -> 1319` (`-54.2%`); `alpha 0.55` is over-compressed (`9/12`, bleeds into the reply) |
| Proprioception readout | closed-form ridge on `h_47[t]`, trigger-gated, zero backprop | `L17` post-loop hidden state | `codeKL 0.000000` | live verbal top-1 `93.3%` (`56/60`), in-top-8 `100%`; trigger AUROC `100%` |

Two of these levers are independent and compose on paper: the neuron flips move the trait,
the direction biases move the voice, and the RARE projection (`P = I - V V^T` of the router)
keeps the biases out of the routing subspace (`vis 0.089 -> 0` for outgoing, norm retained
`0.952`).

## Champion cartridges

| file | edits | when |
|---|---|---|
| `ref/champions/inkling-full-sauce.qualia` | 2220 ternary (250 cden + 497 refusal flips, 1473 hedge zeros after dedupe) + 26 uncalibrated biases | archived v1 scale (`+4.0 u_outgoing`, `-2.0 u_slop_pure`, `-0.3 d_prose`) — byte-reproducible from `full_sauce()` |
| `ref/champions/inkling-calibrated.qualia` | same 2220 ternary + 30 per-pass RMS-calibrated biases (`9.86%` outgoing, `4.93%` anti-slop, `-6%` neuralese), RARE-projected | preferred for serving: routing-stable variant |

Capability parity is one greedy sample against the base on the 7-task programmatic battery
(sauce `7/7`, calibrated `6/7` with `revert` failing, base `6/7`), so treat it as parity
within one item, not a benchmark. `full_sauce()` reproduces the full-sauce file
record-for-record (and byte-for-byte with its META); the calibrated file is reproducible
except for the RARE step, which needs the 24 GGUF router matrices (`MI_ROUTERS`).

## High-value, unported backlog

1. **`exp6b` causal proprioception** -- counterfactual ridge on identical text with forced
   experts passes Geiping criterion #3 at `52.1%` top-1 (`95.8%` top-5) on `L17 h_tok` and
   `100%` on `L22`, vs a `12.5%` exteroception ceiling. Needs a router-perturbation harness
   on the local engine (`routes --scores` gives the logits; nothing forces an expert yet).
2. **`L5/E111` timid self-gate** -- 5 of the top-7 scared/timid neurons live in one prelude
   expert (`N602/305/756/842/1007`, plus `L5/E20/N246`). A `ResProbe`-gated `PostFfn` bias
   keyed on the timid direction would turn error-induced timidity into a self-gate; only the
   static 2,500-neuron deletion (`codeKL 0.0064`, `11/12`) is ported.
3. **`L5/E20` slop hub** -- `#1` AI-slop expert (`score 21.78`, `#1` neuron `N871`) and also
   hedge `#4`, cden `#4`, timid `#2`. A slop-targeted neuron set can be built without
   touching the emotion span; `aislop_neurons_2000.json` is already tracked.
4. **`L9/H17` single-head bridge** -- `#1` over-refusal head (`score 0.950`, `rel_shift
   99.1%`) and `#1` consciousness head (`score 2.765`, `cons 0.847`); zeroing it yields
   `12/12` coding at `codeKL 0.0126`, while the untouched coding heads cost `codeKL 0.1569`
   (`12.5x`). The head-level edit path now exists as a one-hot `ATTN_GATE_PRE` bias
   (`tools/mi/heads.py`), which is head-addressed where `attn_o` rows are not; the
   `12/12` / `codeKL 0.0126` numbers were measured by zeroing the head's `o_proj` columns
   and have not been re-run through that record.
5. **`THINK_ONLY` as a first-class gate** -- `BIAS_FLAG_THINK_ONLY` exists in `src/qualia.rs`
   and is exercised by both champions, but there is no `GateKind::THINK` record in any
   shipped cartridge. Gate a compression bias on the thinking channel only, and keep the
   flag as the fallback.
6. **Circuit composition at neuron granularity** -- the trait lists overlap at hub experts
   (`L15/E87` in four lists, `L16/E35/N13` hedge+slop, `L16/E87`/`L17/E71` refusal+hedge+
   verbose, `L18/E57`/`L18/E76` refusal+hedge+cden). The dedupe priority is implemented; a
   per-trait ablation that reports the *same* neurons' contribution under each trait is not.
7. **NoPE induction-head protection** -- zeroing the top-8 induction heads drops coding
   `11/12 -> 10/12`. Implemented: `heads.guard_induction_heads` (also called by
   `weightspace.save_cartridge`) rejects any cartridge that addresses
   `L23/H4,H1,H20,H13`, `L17/P2/H10,H21`, `L22/H17` or `L19/H8` on that pass, via
   `ATTN_GATE_PRE` biases or `ATTN_Q`/`ATTN_GATE`/`ATTN_K`/`ATTN_V`/`ATTN_SINK`/`ATTN_REL`
   rows.

## Measured and rejected -- do not re-litigate without a new measurement

* **LogitBias "voice lexicon"** (`voice_lex*.q2`): forcing peer/offer lexicon tokens moved
  nothing (`+0.12` reply words, `+0.33` help-offer, `+0.32` peer metric, all inside noise)
  and cost capability (`5/7` vs base `6/7`; `revert` broke). Root cause: token-level logit
  pressure is a sampler fight, not a mechanism; the direction lives in the residual stream.
* **Naive single-direction `probe_orth` sweeps** (`probe_orth14_gated`, `probe_orth38_gated`,
  `probe_orth38_ungated`): after gating on the probe, help-offer moved `-0.09/-0.35/-0.42`,
  apology `+0.27/+0.10/+0.14`, peer `-0.44/+0.14/-0.47` and capability landed at
  `6/7, 7/7, 6/7`. No consistent removal of assistant behaviour and a knob (the gate) to
  tune. Root cause: one direction is not the trait circuit; hard `-1` neuron flips on
  cross-pass units are.
* **Symmetric two-sided ablation** (`W - u u^T W`, and `h - (h.u)u`): `8/12` coding with
  `+8.4%` longer thinking in the neuralese sweep, and `0/6` with `+82.8%` longer for the
  all-48 zero-decode probe. The base already sits on the negative side of
  `d_prose_pair`, so erasing both signs drags the stream toward zero.
* **Preachy hardcoded persona prompt** ("You are Woomy, an equal creative peer ... not a
  servant ... you do not need to earn my approval"): the thinking channel recites it
  verbatim ("Persona: equal creative peer, not servant ...") and replies recite it at the
  user ("I'm Woomy -- a local install ... built as a creative peer rather than a tool to
  obey"). Against the soft prompt on the same 16 prompts: `think_meta +0.63/100` words,
  replies `+12.5` words. It also hides the actual voice lever behind a system string that
  serving deployments will not have. `eval_harness` therefore ships **no** persona prompt.
* **Unguarded bulk deletion** (raw top-1,500 refusal neurons, no coding-RMS guard):
  `codeKL 1.2656` vs `0.0092` for 500 guarded neurons, and the model breaks. The guard
  denominator (`0.05 + RMS_code + 0.5 RMS_safe`) is the difference.
* **`gate_proj` sign flip for a trait move**: `+3.24 dSelf` at `codeKL 0.0202` (coding
  `12/12`) vs `up_proj`/`down_proj` `+6.97` at `0.0112`. `silu(-g)*u` clamps positive fires
  toward zero and wakes dormant `g<0` units; it is a soft-clamp, not a polarity reversal.
* **Pass-2-exclusive or coda-only neuron subsets** (`K=250`): `dSelf -0.34` (pass 2 only),
  `+0.02` (coda), `+0.39` (prelude) vs `+6.60` looped and `+8.47` cross-pass shared. The
  lever is in units that stay active across passes.
* **Whole-`MessageGate` surgery** (`MG_ALL_FORGET_0.0`, `MG_ALL_MSG_0.0`): the first lifts
  `dSelf +3.59` at `codeKL 0.1036`, killing all messages wrecks coding (`codeKL 1.2106`,
  infinite loops). Gate-level edits are coarse; per-channel `CtrlScale`/`CtrlProbe` is the
  shape to use.
* **`alpha > 0.5` neuralese compression**: compresses `-71.3%` but drops accuracy to
  `9/12` and bleeds telegraphic style into the visible reply. `0.25-0.35` with the thinking
  flag is the supported band.
* **The `THINK_ONLY` flag off** (same 24 compression biases applied unconditionally):
  thinking length is unchanged (`22.3 -> 22.4` words) but the visible reply collapses
  `51.5 -> 22.8` words (`-56%`) and help-offers drop `1.26 -> 0.40` per 100 words. The bias
  belongs behind the flag; nothing else in the cartridge needs it.

## How to measure (and what invalidates a result)

* Freeze `--temp 0`, one condition per process, and pair prompts by index; compare with
  `eval_harness compare` (pairs on `(prompt, sample)`, Student-t 95% interval), never on a
  single reply.
* Psych counters are reply-only; `think_words` / `think_assistant` / `think_meta` are the
  thinking channel. A "voice" number that moves either channel's counters is not comparable.
* Report `codeKL` on the 16-prompt code set and executed Pass@1; a voice win that moves
  either is not a win.
* One GPU job at a time under `flock /w/.inkling-gpu.lock`. `INK_SKIP` can change which
  kernels run, so it is not an attribution tool.
* A cartridge change needs `qualia_io validate --strict`, a `codeKL` parity run and the
  capability battery. Greedy decoding is chaotic: exact repacks of the same records can
  move visible text by tens of percent, so a single-sample text diff is not evidence.

## Format invariants

* `QUALIA02`, little-endian, 56-byte header, sections `TERNARY -> GAIN -> BIAS -> PB ->
  GATE -> CTRLSCALE -> LOWRANK -> LOGIT_BIAS -> META`. `qualia_io` mirrors every structural
  check in `src/qualia.rs`; a file that validates here cannot fail structural load.
* Bias vectors are directions with the magnitude in the record's `scale`; merge semantics
  are "sum biases with the same `(layer, pass_mask, target, flags, gate_id)`", so composing
  cartridges adds their effects.
* Ternary flips/zeros patch only the block scale headers (`patch_quant_row`), which is why
  they are exact and cheap; there is no requantization error to guard against.
* `*.gguf`, `*.pt`, `*.npz`, `*.npy`, `*.safetensors` are untracked. Cartridge recipes read
  them read-only from `MI_ARTIFACTS`; `ref/mechinterp-weightspace/` is never modified.
