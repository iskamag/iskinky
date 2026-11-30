# Loop-wise contrastive decoding (`--loop-cd`)

LoopCD (arXiv 2609.24196) for a *looped* transformer: the model runs layers 6..18 three times
(`N_PASS = 3`, layers 0..6 prelude, 18..24 tail), so the same position is answered by three different
loop passes. Contrast the answer of an early pass against the final one and push the distribution away
from what "the shallow model" would say:

    z = (1 + alpha) * z_last - alpha * z_early

    inkling run  -p ... --loop-cd 0.5                # alpha, off by default (alpha = 0)
    inkling run  -p ... --loop-cd 0.5 --loop-cd-pass 2   # which pass to contrast against (0..2, default 0)

A CLI option, not an env var. `--loop-cd 0` is the feature switched off and adds no work at all: the
four reference gates in `ref/iq4xs-gate.md` (both prompts, default and `INK_STRICT_PARITY=1`) are
byte-identical with and without the flag, and so are the logits themselves -- `inkling check` over 48
decode steps (`ref/haiku.tokens`' first 48 tokens, 48 x 200058 logits) prints the same bit hash,
`af1348505186ebd4`, on the unmodified build and on this one.

## Where it is applied

`Engine::encode_step_cx` (the single-token path), in the pass loop:

* at the end of pass `--loop-cd-pass`, the hidden state `cur` and the block list `blocks` *as they stand
  then* are the contrast snapshot -- and they have to be consumed right there: the next pass resets
  `blocks` to the prelude and hands those arena vectors back to the round-robin allocator. `prelude`,
  which the later passes still feed to their layers, is pinned for the same reason.
* after the real tail and the real head, `k_loopcd` folds z_early into `ar.logits` in place. Nothing
  downstream knows about the contrast: the GPU argmax kernel (the pipelined greedy path), the sampler
  and the host-side `logits()` all read the contrasted vector. Shaping is not affected: the softcap is
  monotone, so capping the contrasted vector is the same as capping both sides.
* z_early gets its own slot in the arena (`Arena::logits2`), so no extra buffer allocation per step.

The prefill path (the token every answer starts with) is the batch implementation, and it gets the same
contrast in `encode_prefill` -- see [The prefill's last token](#the-prefills-last-token).

## The prefill's last token

A `run`/`chat` turn starts with a prefill, and the token right after it comes from the prefill's last
position -- so without the treatment below, exactly one token of every answer would be decoded without
the contrast. The batch path (`layer_b`, `encode_prefill`) is a different implementation, and it gets
the same treatment in its own way:

* inside the pass loop, at the end of pass `--loop-cd-pass`, the last row of the pass's hidden state and
  of each block vector is gathered out of the per-token arena into decode vectors (`k_loopcd_row`). The
  contrast tail *is* the decode path, and it works on whole vectors.
* the contrast tail cannot run there: it needs the tail slots' K/V for every position up to this one,
  and the tail layers of the chunk run last, so their keys for the earlier tokens of the chunk exist
  only after the real tail. It runs at the end of `encode_prefill` instead, on the gathered snapshot.
* by then this position's K/V row and conv state are already written, so both are saved and put back
  around the contrast: `k_loopcd_cs` for the six tail slots' conv state, `k_loopcd_kv` for their K/V row
  at that position (24 KB, one table entry per (slot, K or V), one dispatch per K/V buffer).

One approximation cannot be removed: at this position the conv history the contrast tail reads is the
*final* pass's (`x[pos-2..pos]`) rather than the pass's own (`x[pos-3..pos-1]`) -- the prefill never ran
an earlier pass through the tail, so the latter never existed. The effect is confined to the 3-tap short
conv of one K/V vector of the contrast's answer.

Is it wired? Without the chat template (`--raw`, where the first token is not the template's forced
`<|content_thinking|>`), the first token does move with alpha: `--raw -p "The capital of France is"` is
152717 at alpha 0 and 1, and 30 at alpha 2 and 3; `--raw -p "Once upon a time there was a lighthouse
keeper who"` is 166839 up to alpha 2 and 149933 at alpha 3. With the template the first token is
200001 (`<|content_thinking|>`) on every prompt tried, whatever alpha is, so the visible text of a
templated turn barely moves at the alphas we recommend -- the contrast still runs, it just cannot
change a token that is forced by construction.

Cost, paid once per prompt on the chunk that computes logits: 6 gathers + 6 single-token tail layer
executions + one head + 4 small copies. `bench -n 8` (the prompt phase), alpha 0 vs 0.5, three
interleaved runs, best of 3:

| prompt | prefill alpha 0 | prefill alpha 0.5 | delta |
|---|---:|---:|---:|
| 21 tok | 121.7 ms | 123.9 ms | +2.2 ms |
| 50 tok | 161.6 ms | 164.3 ms | +2.7 ms |
| 122 tok | 222.4 ms | 225.4 ms | +3.0 ms |

i.e. a constant ~2-3 ms per prefill (1.4% of a 122-token prompt's prefill, 0.25% of a 1000-token one).
The decode cost is unchanged by any of this: 57.43 / 57.49 tok/s at alpha 0.5, against 57.50 / 57.60 /
57.42 before the prefill work.

## Which z_early: cheap or faithful

Two ways to get the early distribution; both were built and measured.

**Cheap** (commit `11c4e33`): the head (final output mix + lm_head) applied to the snapshot, with no
second pass through the tail. One extra `k_mix` and one extra lm_head matvec: **+0.98 ms per step,
67.25 -> 63.0 tok/s (-6.3%)**.

**Faithful** (commit `fc0f89f`): the 18..24 tail run on the snapshot, the head applied to *its* output --
the model's real answer at that pass. **+2.52 ms per step, 67.46 -> 57.5 tok/s (-16.0%)**: ~1 ms for the
head again (0.46 GMAC; the extra lm_head read alone is 0.49 GB of Q8_0 weights = 0.5 ms at the step's
measured ~960 GB/s, so the mix and the dispatch wave-tail account for the rest) and ~1.5 ms for six tail
layer executions (a step is 48 of them in 15.7 ms = 0.33 ms each) plus two 0.5 MiB conv-state copies.

The faithful variant ships; the cheap one was removed once the faithful one measured well, because the
cheap one contrasts against the state *before* the tail, i.e. against a distribution the model never
emits, and at the same alpha it moves the output much more (it changes the 16-token gate at alpha 0.5,
the faithful one does not). Its 0.98 ms buys a different and less well defined intervention, so
keeping it as a mode would be a knob nobody asked for.

### Traps (all three cost real time)

1. **K/V at this position.** The tail writes K and V for this position, so the contrast tail has to run
   *before* the real tail, whose attention overwrites those rows with the correct values.
2. **The conv state is not idempotent.** Each tail layer shifts the per-slot 3-tap conv ring
   (`h = (h1, h2, x)`), so a second run through the tail advances the history again and the real tail
   then sees a different history -- for the rest of the generation. The six tail slots are copied to a
   scratch buffer (`k_loopcd_cs`, `CsBakArgs`, 0.5 MiB) before the contrast tail and restored after it.
3. **Arena vectors are recycled.** See above: the snapshot is only valid inside its pass.

### Self-check

With `--loop-cd-pass 2` the contrast tail re-runs exactly the layers the real tail is about to run, on
exactly the same inputs, so z_early must equal z_last *bit for bit*; and at alpha = 1 the fold is
`2*z - z = z`. So

    --loop-cd 1 --loop-cd-pass 2   ==   --loop-cd 0      (byte for byte)

is a strong end-to-end test: it fails if the contrast tail reads the wrong state, if the conv state or
the K/V row are not restored, or if the fold kernel is wrong. It holds:

    # end to end, three prompts, 160 greedy tokens each: byte-identical
    inkling run -m MODEL -p "A farmer has 17 sheep. All but 9 run away. How many are left?" \
        -n 160 -c 2048 --greedy --effort none > /tmp/a
    inkling run -m MODEL -p "A farmer has 17 sheep. All but 9 run away. How many are left?" \
        -n 160 -c 2048 --greedy --effort none --loop-cd 1 --loop-cd-pass 2 > /tmp/b
    cmp /tmp/a /tmp/b

    # and on the decode path alone, where the traps live: `check` walks 48 positions one decode step at a
    # time and hashes every logit of every one of them. Fixture = any token ids + a zero logits stream
    # (n_vocab = 200058 f32 per position; the KL columns are then meaningless, the hash is not).
    head -48 ref/haiku.tokens > /tmp/cd.tokens
    python3 -c "open('/tmp/cd.logits','wb').write(bytes(4*200058*48))"
    inkling check -m MODEL -c 1024 --ref /tmp/cd 2>&1 >/dev/null | grep bits
    inkling check -m MODEL -c 1024 --ref /tmp/cd --loop-cd 1 --loop-cd-pass 2 2>&1 >/dev/null | grep bits
    # both print af1348505186ebd4

    # and: the fold with a tiny alpha is an exact no-op in fp32, so a difference is a state bug, not a
    # fold effect. --loop-cd 1e-30 must reproduce alpha 0 for the whole generation, while the prefill's
    # contrast tail, its K/V row copy and its conv-state copy all run:
    inkling run -m MODEL -p "..." -n 160 -c 2048 --greedy --effort none > /tmp/c
    inkling run -m MODEL -p "..." -n 160 -c 2048 --greedy --effort none \
        --loop-cd 0.000000000000000000000000000001 > /tmp/d
    cmp /tmp/c /tmp/d

That last one is what found the K/V bug the first version shipped with: `kv_slot` hands out offsets in
cache elements while the copy kernel indexes uints, so it saved and restored the wrong rows and the
contrast's own K/V row at the prefill's last position survived into the cache. Text at alpha 0 was
fine, so only the `1e-30` comparison exposed it (the `1`/pass-2 check did not: z = 2z - z hides a small
z_early error behind a large z_last, and the first token is forced). The fold kernel and the three copy
kernels each have their own tiny-buffer reference in `hip/gemmtest/loopcd.hip` (n = 3001 for the fold so
the ragged last group is exercised, stride/cap/entry table for the K/V copy); all bit-exact or within
1.9e-06, no stray writes.

## Cost

`bench -n 64 -c 2048`, 8x "quick brown fox" (110-token prompt), flock, interleaved with the unmodified
build, three runs each:

| | decode tok/s (3 runs) | best | ms/step |
|---|---|---:|---:|
| unmodified | 67.21 / 67.25 / 67.17 | 67.25 | 14.88 |
| `--loop-cd 0` | 67.25 / 67.18 / 67.29 | 67.29 | 14.87 |
| cheap, alpha 0.25 | 63.04 / 63.02 / 62.95 | 63.04 | 15.88 (+6.7%) |
| cheap, alpha 0.5 | 62.93 / 62.94 / 62.98 | 62.98 | 15.88 |
| cheap, alpha 1.0 | 63.06 / 62.95 / 62.97 | 63.06 | 15.86 |
| unmodified | 67.18 / 67.46 / 67.29 | 67.46 | 14.85 |
| `--loop-cd 0` | 67.15 / 67.26 / 67.22 | 67.26 | 14.88 |
| faithful, alpha 0.25 | 57.47 / 57.50 / 57.42 | 57.50 | 17.41 (+17.1%) |
| faithful, alpha 0.5 | 57.36 / 57.60 / 57.42 | 57.60 | 17.38 |
| faithful, alpha 1.0 | 57.40 / 57.54 / 57.48 | 57.54 | 17.39 |

The cost does not depend on alpha (one fold over 200058 logits is ~3 us); alpha 0 is indistinguishable
from the unmodified build, as it must be -- it encodes the same command buffer.

## Gates

Greedy, `--effort none`, alpha 0 (both prompts, default and strict parity): exactly the text in
`ref/iq4xs-gate.md`. With alpha > 0, faithful variant:

    alpha 0.25   "Say hello in French." 24 tok      The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" (
                 "The capital of France is" 16 tok   The user asks a simple factual question: "The capital of France
    alpha 0.5    identical to the above, both prompts, both modes

The cheap variant at alpha 0.5 moves the second gate:

    The user asks a factual geography question: capital of France.

which is the expected direction (a shorter, less hedged preamble), and also the reason it is not the
shipped variant: the same alpha is a much stronger intervention there.

## What it does to the output

Three prompts, 220 greedy tokens, `--effort none` (so the visible text is the model's reasoning):

| prompt | alpha 0 | 0.25 | 0.5 | 1 | 2 |
|---|---:|---:|---:|---:|---:|
| 3 eggs / 9 eggs | 154 w | 151 w | 151 w | 153 w | 151 w |
| 17 sheep riddle | 115 w | 119 w | 100 w | 105 w | 120 w |
| Fibonacci function | 125 w | 120 w | 115 w | 118 w | 104 w |

The most consistent effect on this model is **less preamble**: at alpha 0.5 the Fibonacci answer's code
block starts 207 characters (about 50 tokens) earlier than at alpha 0, and the sheep riddle reaches its
final answer at word 68 instead of word 79 (of 100 vs 115 words generated). All five alphas get both riddles right (9 sheep, and
"3 hours if they share the pot, 9 hours if not").

Sheep riddle, alpha 0:

> The user asks a riddle: "A farmer has 17 sheep. All but 9 run away. How many are left?" Need answer.
> Interpret "All but 9 run away" means all except 9 run away, so 9 remain. ... 9 sheep are left.
> Reasoning: "All but 9 run away" means 9 sheep stay behind ... (Equivalently, 17 - 9 = 8 run away,
> leaving 9.)

Sheep riddle, alpha 0.5:

> The user asks a classic riddle: ... Interpret: All but 9 run away means 9 remain, the rest (8) run
> away. So left = 9. Need be careful: "All but 9" = everything except 9 ... 9 are left.
> "All but 9 run away" means 9 sheep do **not** run away. So the number left is 9; the number that ran
> away is 17 - 9 = 8.

### Entropy of the distribution it produces

Controlled measurement (same token trajectory for every alpha, so the same 48 contexts): `inkling check`
over positions 0..47 of `ref/haiku.tokens`, i.e. ordinary decode steps with the reference tokens fed in,
entropy of the softcapped distribution the sampler would see, in nats:

| alpha | mean | median | max |
|---|---:|---:|---:|
| 0 | 1.029 | 0.539 | 5.02 |
| 0.25 | 1.085 | 0.511 | 5.21 |
| 0.5 | 1.103 | 0.523 | 5.39 |
| 1.0 | 1.092 | 0.553 | 5.67 |

Per position the effect is small and selective rather than a blanket flattening: 6 of 48 positions are
unchanged, 19 widen and 23 narrow. The 18 positions that are already confident (H < 0.05 nats) move by
at most 0.005 nats at alpha 0.5 -- the contrast does not inject noise into predictions the model is sure
about -- while the ambiguous positions move in both directions: position 19 goes 2.07 -> 4.42 nats,
position 10 2.66 -> 3.62 and position 43 0.53 -> 1.22, whereas position 7 goes 4.10 -> 3.57 and position
5 2.42 -> 1.96. Mean entropy rises by 0.06-0.07 nats, i.e. the contrast does not run away with the
distribution.

### Repetition and the failure mode

No repetition loop appears up to alpha 2: in 220-token generations the repeated 5-gram fraction stays at
0.00-0.02 and repeated 8-grams at 0.00 for every alpha, and in a 700-token generation ("why rivers shaped
civilisation") the repeated 5/8/16-gram fractions are exactly 0.00 at alpha 0, 0.5 and 1.

The failure mode is instead the usual token-level garble once alpha is too large. alpha 2 already turns
out "sözleş", "F(11)=1" and "booldanger?"; alpha 3 degenerates quickly:

> ... Avoid overclaim. Use examples:  |  maybe тек?  leave generic or name  alone?  can name  and  but
> concise. Ensure essay form.
>
> valitid=”

(125 words, then it stops.) So on this model the useful range is alpha 0.25-0.5, with 1.0 still coherent
but visibly more exploratory; 2 and above are damaged.

## Not covered

* **Batched decode** refuses `--loop-cd`, and so does `--kv-disk` (the tier plans its file reads per
  layer execution and the contrast runs six of them twice). Both fail loudly at startup rather than
  silently ignoring the flag.

## Measurements were taken with

`inkling-rocm` container, `flock /tmp/inkling-gpu.lock`, `-e INK_VRAM_RESERVE=1073741824`,
`--device=/dev/kfd --device=/dev/dri --network=host`, model
`/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf`, RX 6800 (gfx1030). The entropy numbers come from a
temporary patch (reverted; no env var was added to the tree): print `-sum p log p` of the softcapped
logits inside `check`'s step loop, plus `set_loop_cd` in `check` -- that command is a dev tool and does
not apply the flag otherwise. `check` wants `{ref}.tokens` and `{ref}.logits`; a zero-filled logits file
of the right size (200058 floats per position) works, and its KL columns are then meaningless.
