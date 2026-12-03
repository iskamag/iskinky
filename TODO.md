# TODO

Open, verified issues after the `serve`/pack cleanup. Each entry has the repro and what is already known.

## 1. `specdec_exact` kv8: loop-cd verify diverges from sequential decode

Repro:

```
tools/inkdev.sh test specdec_exact
```

Observed (`--kv8`, default `loop_cd=0.35`):
- `argmax exact=false` and `rollback_vs_clean_diff=2.46e-1`.
- With `loop_cd=0`: `argmax exact=true`, rollback trace still `2.05e-1`.
- With `INK_STRICT_PARITY=1`: rollback trace `0`, argmax still diverges (`vs_step_diff=6.4e-1`).

Root cause (confirmed by diagnostics):
- The **rollback trace is a default-geometry artifact**, not a rollback bug: the clean and
  rolled-back runs use different verify block shapes, so the non-strict batched kernels differ.
  Strict makes it exactly `0`.
- The **argmax divergence is a real loop-cd verify bug**: the contrast tail in `verify_batch_multi`
  runs over the whole packed block (`contrast_logits_verify_multi`), so the contrast at token `b`
  reads the *contrast* K/V rows written for tokens `< b` in the same block, instead of the target's
  real K/V rows. Sequential `step_on` always reads real rows. Splitting a verify block into
  single-token verifies makes the argmax exact, which confirms this.

Exact fix sketch (not implemented):
- Run the real tail packed first (already done; `save_hist=true` records real `HIST`).
- For each verified token `b` (ascending):
  - `k_spec_cs_restore(acc=b_local, slice0=span.slice0)` to put the 48-slot CS at the real state
    for `pos0+b`.
  - `kv_row_bak(seq, pos, 0)` to save the real K/V row at that position (tail slots).
  - copy the cd-pass `cur`/`blocks` vectors from batch slice `b` into the single arena and run
    `contrast_logits` (single-token contrast, writes `ar.fout2`), then copy `fout2` back to slice
    `b`; `kv_row_bak(seq, pos, 1)` to make the contrast row invisible to later tokens.
  - Save/restore `done` and the qualia think mode/mask around `contrast_logits`, as
    `prefill_contrast` does.
- Restore the final real CS (`k_spec_cs_restore(acc=ntok)` per span) after the loop.
- Disable `dual_tail` for `total_ntok > 1` in this mode (it has the same intra-block read).
- Cost: the tail contrast becomes per token (up to 8x the 6 tail layers); prelude/loop passes stay
  packed. Keep the existing packed contrast path for `total_ntok == 1`.

Files: `src/engine/verify.rs` (`verify_batch_multi` tail block, `contrast_logits_verify_multi`),
`src/engine/decode.rs` (`contrast_logits`, `kv_row_bak`), `src/engine/prefill.rs`
(`prefill_contrast`, as the copy-in/out reference).

## 3. `superseded_by_own_decode` can drop a reusable prefix too

`src/serve/cache.rs` (`evict_one_lru`, seam spill branch). The `superseded_by_gpu` drop was removed
because a longer entry that merely starts with a shorter one does not supersede it for prefix lookup
(a later turn can diverge after the shared prefix). `superseded_by_own_decode` has the same logical
flaw: the decode-end entry (`prompt + output`) is not a prefix of a *different* later turn, so
dropping the prompt entry loses the match. It is kept for memory reasons; decide whether to drop it
and spill both, or add a bounded "keep the shortest N prefixes" policy.

## 4. Audit remaining `--loop-cd 1e-30` identity assertions

The blend is `y0 - alpha*y1`; with `alpha=1e-30` a logit that is exactly `0` becomes `~-7e-30`, so
bit-exact identity is wrong. `tests/paged_core/streams_snap_batch.rs` now compares with `1e-20`
tolerance for that case. Audit other tests that assert `0e0` for `--loop-cd 1e-30`
(`tests/disk_tier_e2e/kv4_sparse.rs`, `tests/serve_e2e/paged_serve.rs`) and use the same tolerance.
