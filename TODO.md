# TODO

Open, verified issues after the `serve`/pack cleanup. Each entry has the repro and what is already known.

## 1. `--spec-loop` still runs the packed loop-cd contrast tail

`verify_batch_multi` (specdec `verify_batch_on`, the scheduler's batched verify, and
`Session::generate_spec`) now runs the contrast tail one token at a time after the real tail, so every
verified token reads the real K/V rows of the positions before it. `Engine::spec_loop_round_on`
(`src/engine/verify.rs`, `--spec-loop`) keeps its own packed contrast (`contrast_logits_verify`) and
therefore keeps the intra-block read for `ntok > 1`: token `b` reads the contrast rows the tail wrote
for tokens `< b`.

Not reproducible as a token divergence yet: `check_spec_loop_all_modes` in `tests/specdec_exact.rs`
runs 48 greedy tokens through L2t/L02/L0 in the kv4 hybrid engine and matches plain decode token for
token. The per-token fix needs the `cd_pass` state per verified token: the kept-prefix case
(`!is_l2t && cd_pass == 0`) already has it per slice in the batch arena (the draft loop copies each
draft's arena into slice `b`), a later `cd_pass` only has it live and would need spare slices, as
`verify_batch_multi` does.

## 2. Whole-suite runs die with `HIP error in k_embed: invalid device function (98)`

Running a full suite binary (e.g. plain `tools/inkdev.sh test serve_e2e` or `disk_tier_e2e`) loads
several 14 GiB engines in one process; the 2nd or 3rd engine fails on its first kernel launch.
Every test passes in its own process (the suite headers already say "1 engine per test").

Options:
- Find the lifetime bug (the `dlopen` handle in `src/hip.rs::Gpu` is never closed; the fp16 and kv8
  `.so`s export identical symbols and `dlsym` may resolve across the `RTLD_GLOBAL` scope; function
  handles are cached per `Gpu`). Reproduce with two engines in one process, second using the other
  `.so`.
- Or make `tools/inkdev.sh test <suite>` run each test in its own process (enumerate via `--list`),
  which matches the documented usage.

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
