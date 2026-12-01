# Loop-wise contrastive decoding (`--loop-cd`)

`z = (1 + alpha) * z_last - alpha * z_early`, where `z_early` is the logit vector implied by an earlier pass of
the looped block (arXiv 2609.24196). Off by default: `--loop-cd <alpha>`, `--loop-cd-pass <p>` (default 0).

## Which z_early

The FAITHFUL one is the only one kept: the tail (layers 18..24) is re-run on the snapshot of the chosen pass, so
`z_early` is a real logit vector. The cheap alternative -- the head applied straight to a pre-tail hidden state
-- was measured, was cheaper, and was removed: it contrasts against a state the model never emits, and at
alpha 0.5 it moves a gate that the faithful variant leaves alone.

### Traps (all three cost real time)

* the tail writes this position's K/V, so the contrast tail must run BEFORE the real tail and the real one must
  overwrite it;
* the per-slot 3-tap conv ring is not idempotent -- save the six tail slots' conv state and restore it, or the
  real tail reads a history advanced twice;
* the next pass recycles the snapshot's arena vectors -- consume the snapshot inside its own pass and pin
  `prelude`.
* `kv_slot` hands out offsets in K/V cache *elements* while the copy kernel indexes uints; saving by element
  offset silently restores the wrong rows.

## Self-check

Three runnable forms, cheapest first. They exist because the traps above are invisible in the output otherwise:

* `--loop-cd 1e-30`: the fold is an exact fp32 no-op, so the whole machinery (contrast, K/V save/restore, conv
  state) runs while the output must still equal alpha 0. This is the one that caught the element/uint offset bug.
* `--loop-cd 1 --loop-cd-pass 2`: re-runs exactly the layers the real tail is about to run, so `2z - z = z` and
  the output must equal alpha 0 byte for byte. Note this form HIDES a small `z_early` error, which is why
  `1e-30` exists.
* `inkling check` honours `--loop-cd` and walks 48 positions one decode step at a time, hashing every logit;
  the hash must match the unmodified build at alpha 0 and differ at alpha 0.5 (so the check is sensitive).

## Paged K/V and batched decode

The paged cache and the batched decode path keep both self-check forms exact; `tests/paged_batch.rs`
runs the 4 x 64-step comparison for alpha 0, `1e-30` and `1 --loop-cd-pass 2` (fp16 and `--kv8`).

* **Prefill** on pages: the contrast tail runs the *decode* path at the chunk's last position, so
  that position's K/V row is snapshotted through the page table (`k_loopcd_kv_paged`, raw byte copies
  -- a kv8 row moves whole) and the tail slots' conv state is saved and restored, exactly as in the
  dense path. Both step-parity page tables must hold the chunk's mappings before the tail runs,
  because a decode step reads the table of parity `pos & 1`.
* **Decode** on pages needs no row backup: the contrast tail runs before the real tail, which
  overwrites the same page row. Only the conv state is saved/restored.
* **Batched decode** runs the tail once for every stream (`contrast_logits_batch`), keeps one conv
  state backup set per stream, writes the contrast logits into each stream's arena slice and folds
  them per stream before the per-stream argmax.
* `--kv-disk` stays refused with `--loop-cd`: the disk tier plans its file reads per layer execution,
  and the contrast runs the tail a second time in the same step.

## Where it is applied

Decode, every token, and the prefill's last token (the pass's last row is gathered out of the per-token arena
and the contrast tail runs at the end of the chunk). With the chat template that token is the forced
`<|content_thinking|>`, so a templated turn barely moves; with `--raw` it does.

Not covered: batched decode and `--kv-disk` refuse `--loop-cd` at startup. The conv history the prefill contrast
reads at that position is the final pass's, since the prefill never ran an earlier pass through the tail.

## Cost and behaviour

Cost is measured, not fixed here: see the commit messages. In shape, the extra work is one more `lm_head` plus
six more tail layer executions per token, and alpha does not change it (the fold is microseconds).

The effect is less preamble for the same answers, with the distribution widened at the positions that were
ambiguous and untouched at the confident ones. Useful range 0.25-0.5; alpha 2 starts garbling tokens and alpha 3
degenerates. No repeated n-grams up to alpha 1 over long generations.
