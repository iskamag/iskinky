# Loop-wise contrastive decoding (`--loop-cd`)

`z = (1 + alpha) * z_last - alpha * z_early`, where `z_early` is the logit vector implied by an earlier pass of
the looped block (arXiv 2609.24196). Enabled by default (`--loop-cd 0.35`, `--loop-cd-pass 0`); pass
`--loop-cd 0` to disable (required to match the llama.cpp reference gate).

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

The paged cache, the batched decode path, and both `--kv-disk` tiers (dense and paged, fp16 and
`--kv8`) keep both self-check forms exact; `tests/paged_core/streams_snap_batch.rs`, `tests/disk_tier_e2e/dense_disk.rs`
and `tests/disk_tier_e2e/paged_disk.rs` run alpha 0, `1e-30`, `1 --loop-cd-pass 2` and the default alpha.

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
* **Disk tiers (`--kv-disk`)** work on both dense rings and paged caches (fp16 and `--kv8`): dense
  `step_on` inserts the contrast tail (`LOOP_END..N_PHYS`) into its per-execution cold-read plan at
  `cd_pass` (54 executions instead of 48), and paged `pg_step_on` replays the cold rounds for the
  full-attention tail layer (layer 23); in both, the real tail overwrites the current position's K/V
  after conv state is restored. Prefill always leaves the disk tier first (`tier_leave`), so prefill
  contrast runs against the in-memory cache.

## Verify of a multi-token block

`verify_batch_multi` runs the real tail first and the contrast tail after it, so the block's K/V rows are
the target's when the contrast runs. The contrast tail is one packed pass for the block, and that makes
it an approximation of decode in the contrast term: token `b` reads the contrast K/V rows the pass wrote
for the tokens below it, where a decode step reads the real ones. Everything else about the block (the
real tail, the lm head, the accept/reject) is the target's. Measured against sequential decode on a
4-token block: 3.4e-2 KLD worst position, argmax equal at 4/4; over a 10-token boundary/rollback walk,
one position in ten moves. Rollback itself stays exact (the reference geometry reproduces a clean run
bit for bit), and spans of a single token -- the shape batched serving verifies -- cannot read each
other, so they are unaffected.

Walking the block one token at a time with the real rows and the real conv state under each token is
decode-identical but costs one tail pass per token, which is why it is not the shipped path.

## Where it is applied

Decode, every token, and the prefill's last token (the pass's last row is gathered out of the per-token arena
and the contrast tail runs at the end of the chunk). With the chat template that token is the forced
`<|content_thinking|>`, so a templated turn barely moves; with `--raw` it does.

Note: the conv history the prefill contrast reads at that position is the final pass's, since the
prefill never ran an earlier pass through the tail. The upstream Metal `BatchEngine` does not
implement `--loop-cd`.

## Cost and behaviour

Cost is measured, not fixed here: see the commit messages. In shape, the extra work is one more `lm_head` plus
six more tail layer executions per token, and alpha does not change it (the fold is microseconds).

The effect is less preamble for the same answers, with the distribution widened at the positions that were
ambiguous and untouched at the confident ones. Useful range 0.25-0.5; alpha 2 starts garbling tokens and alpha 3
degenerates. No repeated n-grams up to alpha 1 over long generations.
