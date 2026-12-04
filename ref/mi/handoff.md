# Handoff: levers, instruments and what they actually showed

Written at the end of one long session on branch `feat/mi-levers` (main checkout
`/w/erisinky`). Everything below is either a measured number with its protocols named, or a
statement of what is still unknown. Where the two regimes differ the record says so, because
they are not comparable: **records before `929d550` are greedy (`temp 0`); records after it are
`temp 1`**, and concurrency is also part of the condition (see "Instruments").

## What exists now that did not before

| file | what it gives you |
|---|---|
| `tools/mi/levers.py` | one stand-alone cartridge per catalogue row: `slop_hub`, `verbose_experts`, `neuralese`, `loop_bold` (`--passes`), `route` (toward/away from named experts) |
| `tools/mi/influence.py` | where a cartridge moves the residual: per-exec `rel`, cosine and projection against a direction bank, teacher-forced, reply-row selection |
| `tools/mi/diversity.py` | sample-set diversity + `cross_prompt` reuse ("boilerplate"), `--seed-base` for a noise floor |
| `tools/mi/mathbench.py` | exact-answer maths sets; `PROBLEMS_EASY` (saturated, kept as record), `PROBLEMS_HARD` (10^5-10^7 scale) |
| `tools/mi/codebench.py` | the archive's 12 executed problems, so `x/12` is the ledger's number |
| `tools/mi/sauce.py` | stored arms rendered side by side, for reading rather than scoring |
| `tools/mi/gpuq.py` | the GPU lock with a sign on the door (owner/eta/note; `gpuq status`) |
| `tools/mi/ptfile.py` | a plain-tensor `torch.save` file as numpy, without torch |
| `tools/mi/coding_eval.py` | one cartridge through the agent harness (memo supplied, or the task is unsolvable) |
| `tools/mi/route_delta.py` | which experts a lever recruits, from `sel` captures (no GPU) |
| batteries in `eval_harness` | `slop`, `codebench` (effort high), `mathbench` (temp 1, `--samples`), `coding` (agent harness) |
| engine | `--logits-dump` (per-step distribution, single-stream); `INK_SERVE_LOG` per-request line; `clamp_max_new` (output limit = window) |

## Results, with the protocol attached

**Row 16 (L5/E20 "slop hub") is dead.** Five ablations (whole expert, its 49 slop neurons zeroed
and flipped, its single top neuron, a 49-neuron control): `Δslop +0.04..+0.15` with no prompt
improving, `KL(code) <= 1.9e-4`, `7/7`. Residual-level: the `u_aislop` projection separates
independently written sloppy from crisp text by ~10 units per region; every arm moves it `<= 0.5`
and the control moves loop-2 further than the hub. A hub by ranking overlap is not a hub.

**Rows 8/9/15, greedy era, `codebench` at `effort none` (wrong channel), treat as historical:**
ungated neuralese `-52.0 %` thinking but `7/12` coding; `α 0.175` `-22.4 %`, `10/12`; verbose
experts off `+18.0 %` (inert); loop-bold `f 0.06` `-29.3 %`, `12/12`.

**The headline, temp 1, robust-ish:** the eight-problem maths set (probed) at `effort high`,
`batch 4`, 8/8 for every arm:

| arm | maths | reasoning tokens | vs base |
|---|---|---|---|
| base | 8/8 | 8907 | -- |
| neuralese `α 0.16` (ungated) | 8/8 | 4201 | -52.8 % |
| arousal `+0.04` | 8/8 | 3445 | -61.3 % |
| arousal `-0.04` | 8/8 | 3007 | -66.2 % |
| composed (`α 0.16` + `+0.04`) | 8/8 | 1791 | -79.9 % |

Same answer, a fifth of the trace. Reading one trace pair (`2^1000 mod 1009`): base spends ~85 %
of its words on self-monitoring ("let's be careful", "double-check to avoid sign error", a second
power table); the composed arm keeps only the derivation. So the compression deletes redundancy,
not computation -- on this set.

**The two axes are near-orthogonal:** `cos(d_prose_pair, u_outgoing) = 0.044` mean (max 0.111)
over loop passes, and 0.09-0.18 against `u_aislop`. They are not one mechanism.

**Arousal is not directional at this scale:** at |f| = 0.06, `+0.06` and `-0.06` both give
thinking 79.2 (from 121.8). The effect tracks magnitude, not sign, at least there.

**Router formulation is inert:** pushing toward the neuralese experts `+0.75` / `+1.5` gives
`-3.4 %` / `+4.6 %` thinking; pushing away from the verbose experts `+10.5 %` and costs one
coding problem. At `1.5` logits `KL(general)` is still `0.013`: naming the experts is not
reaching them.

**"Slop" is reuse, not a lexicon and not arousal:** the 21-phrase lexicon separates the archive's
own cliches (`7.1` vs `0.0` per 100 words) and reads `0.0` on the model's register, which
paraphrases it. Cross-prompt 4-gram reuse: base `7.1 %`, neuralese `5.9 %`, loop-bold `3.7 %`.

## Instruments: the four things that made numbers incomparable

1. The slop lexicon counts canned phrases (`tests/test_mi_slopmeter.py` pins the blind spot).
2. `codebench` ran at `effort none` -- coding benched with the thinking channel switched off.
3. `max_tokens` covered thinking *and* answer, so a cap decided the comparison; `finish_reason`
   was dropped entirely, so truncation was invisible.
4. `batch()` was a serial loop against a `-b 4` engine (4x wall clock), and batching is *not*
   free at temp 1: same prompt, same seed, `batch=1` vs `batch=4` give different text. Concurrency
   is part of the condition; fix it across a comparison.

Fixed, but note the consequence: **every number in this file's "greedy era" rows is a different
experiment from the temp-1 rows** and must not be tabulated together.

## Open, in the order I would do it

1. **The coding question is unanswered.** Composed arm, one seed, 6 turns, `effort high`, memo
   supplied: peak 2690 tokens/turn (base needed 20000 in one turn) -- and `0/39`,
   `compile_ok: false`. It rewrote `src/lib.rs` wholesale each turn, never ran `cargo test`, then
   removed `eval` in a "fix". Base: `0/39`, `compile_ok: true` (compiles, wrong semantics). Both
   zero, different failure modes, 6 turns too few. The repo's protocol is `--effort low`,
   `8192/turn`, 6 turns (`tools/bus_task/run_eval.sh`) -- that is the untested baseline.
2. **Junk tokens in long traces.** Turn 4 of the composed coding run emitted
   `Some(&Tok::Op("(",*p?0:0))||false{unreachable!()}` and base's maths trace contained a stray
   CJK character. Unknown whether that is the model or an engine/tokenizer artifact; long
   generations are exactly where it would matter, so settle it before trusting long-trace results.
3. **Calibrate the hard maths set.** `PROBLEMS_HARD` (10^5-10^7 scale: hyperbola divisor sum
   725364, totient prefix 552392, coprime pairs 30397485, lattice 64947403, Beatty 522, omega-3
   250853, `Σ floor(10^5/p)` 266400, square-root count 10394) has never been probed against base.
   If base solves them all, the battery is a sufficiency guard, not a discriminator, and the
   `-79.9 %` result above still cannot rule out lossy compression.
4. **The sign question.** A same-magnitude grid `{−0.10, −0.06, −0.03, +0.03, +0.06, +0.10}` at one
   protocol has never been run; `±0.06` agreeing suggests magnitude, but that is two points.
5. `feat/logit-dump-prod` (`/w/logitwt`, `83f29ba`) has an on-device `k_logit_stats` and per-stream
   recording for the batched and spec paths, CPU-tested but **never executed on GPU**. It needs:
   pipelined-buffer timing, `lp` vs the emitted token under seeded spec decode, and agreement with
   the host reduction.
6. Row 12 (proprioception readout) needs a new record kind: `exp_tok_ids` are ten digit tokens
   (15..24) plus 118 scattered ones (68026..73129), *not* `0..127` as the digest says, and the
   injection is `50*(W h - mean)` over 128 logits with a per-token capture -- `LOGIT_BIAS` is a
   constant per token and `LOWRANK` feeds the residual.

## Mechanics that cost hours, so they do not cost them again

* `gpuq` holds the lock and exports `MI_LOCK_HELD=1`; `LocalServe` takes the lock only when unset.
  Two ladders at once each `_kill()` the other's server on the shared port.
* A wall-clock timeout kills the client but not `docker exec`'d `serve-paged`; the orphan holds
  ~16 GB and the next arm dies in `hipMalloc`. Kill by port before every arm.
* The real bound on a generation is the window, not a clock: `[serve] req done: ... gen N tok
  (max X), why stop|length|tool_calls` says which. Read it before changing anything.
* `flock` is not FIFO, and the lock file is root-owned `0644`: open it read-only to flock.
* The main checkout is shared: commit with explicit paths, never `git commit -a`.

## Reproduce the two central numbers

```sh
# -79.9 % at 8/8 (temp 1, batched, 4 arms + composed)
python3 -m tools.mi.arm run --name math_happy --skip-kl --prompts mathbench capability \
    --effort high --max-tokens 0 --ctx 32768 --temp 1.0 \
    --qualia target/mi/levers/m_happy_n016_a004.q2 --out target/mi/arms/math_happy.json

# the composed cartridge itself (row 8 + row 15 composed by summing same-key biases)
python3 -m tools.mi.levers neuralese --alpha 0.16 --out /tmp/n016.q2
python3 -m tools.mi.levers loop_bold --f 0.04 --out /tmp/a004.q2
python3 -m tools.mi.qualia_io compose /tmp/happy.q2 /tmp/a004.q2 /tmp/n016.q2
```
