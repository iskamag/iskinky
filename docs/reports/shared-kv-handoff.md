# Shared K/V: handoff

Branch `feat/kv-native-store` (based on `rocm` @ `eb0ee53`), not merged. The design is
`docs/shared-kv.md`; this file is the state and the work that is left.

Read this together with:

- `docs/shared-kv.md` — the protocol (page table, plan steps, readers, padding, sparse visibility).
- `src/kv_native.rs` — the request plan (`Write` / `Map`) and `demand`.
- `src/serve/cache.rs` — the store (`CacheEntry`, `ChunkCache` = `SharedKv`).
- `src/serve/scheduler.rs` — admission (`try_fit_queued`), mounts (`admit_peer_bus`), `KvNative`
  (`kv_serve` at the bottom).

## 1. One map, one reader interface

A stream is its page table plus `n_pos`; in the engine that is `PagedKv.seqs[seq].{full,swa}` and
`n_pos`. There is no second page map.

- A **request plan** is a flat sequence `Write(tokens) | Map{span,...}` that tiles `[0, len)`. It
  starts a stream; it does not edit one.
- `resolve(plan)` returns `mounts` and `gaps` (writes); `demand` charges only the gaps.
- **A read is over a page set**: `Contiguous` (identity list, fully mapped) or `Listed` (an
  ascending set of mapped pages). The list never contains an unmapped page, so no attention kernel
  tests `INVALID`, carries a `holes`/`is_sparse` flag, or masks a key.
- `--sparse-topk` builds a listed set from Quest scores. A stream with absent pages builds a listed
  set from its mapped pages. When the list is every page in order, the reader is `Contiguous`.
- An edit of a live stream is an engine operation on its page table (for example `unset(page) +
  release(pid)`); the next reader simply gets a smaller set.

The placement edit algebra (`splice` / `forget` / `truncate` / `Part` / `Hole`) and its shadow
`BTreeMap` were deleted. Production editing lives in `ChunkCache::edit` → `eng.scr_apply`, which is
the implementation with row relocation and the tests. `kv_native` is now only the request plan.

## 2. Decisions

- **No `injected` gate, no `INK_SPAN_INJECT`.** Mounting another producer's pages is the bus's
  normal mode. `context_digest` survives as *ordering* (prefer same-path candidates), never as a
  filter.
- **No needle, no forced `sel` inclusion.** A written page needs nothing; a mounted page needs a
  Quest summary, which the pid-keyed table gives it. Visibility is observed, not enforced.
- **Padding over refusal.** A boundary page costs ≤ `KV_BLK-1` neutral tokens; pads are
  model-contract, not a fallback (`pad_token()` must be infallible).
- **The reader interface is a page set.** Contiguous and listed are compile-time instantiations of
  one implementation, not two readers.
- **Metrics describe actions**: `prefilled_tokens`, `mounted_pages`, `padded_tokens`; `cached` at
  most as a display derivation.
- **Stays model-specific:** NoPE + relative bias, `.ikv` position 0 / BOS sink, conv seam + 4-token
  replay, quantised row layouts, sink/recent page policy, a published span being fully mapped,
  `n_sel ≤ 4096`.

## 3. Remaining work, in order

**A. Quest summaries keyed by pid. [landed]**

- `SparseState.sum_buf` is `[n_pages][n_full][NKV]`: `pool_pages` when resident, `max_ctx/32` in the
  disk tier (pids are transient there, so its key is the logical page). It is constructed after the
  pool and charged in the page budget (`full_pb + n_full*NKV*264` per full page).
- The three Quest kernels index by the page's stable key; `max_pages` became `n_slots` and the score
  kernel takes `key_by_pid`/`pt_wrap` with the ptab bound at slot 10 (unbound before the selector).
- `summarized_to` stays a per-stream high-water. `sync_stream_tables` resets it only for the pid key;
  the disk table is invariant across edits and residency. Detach still publishes tables as before.
- Validated: `unit` (121 lib + 5 stress), `harness paged` (fp16/kv8/kv4/vmulti), `gate` 4/4 MATCH,
  `serve_e2e` `production_stack_unified_e2e` (kv4 + `--sparse-topk 8`, B=1..8).

**B. One reader implementation: contiguous and listed. [decode/verify landed]**

- `k_attn_paged_d_impl<LISTED>` is one implementation for the contiguous and listed page sets; the
  duplicate fp16 sparse kernel is gone. `k_attn_paged_kv4_core<LISTED>` replaces the runtime
  `is_sparse` bool. The sparse decode, batched decode and multi-span verify wrappers are the listed
  instantiations; nothing tests `INVALID` and no kernel has a hole flag.
- Remaining: the prefill tile has only the contiguous instantiation. A live stream with an absent
  range that is then prefilled needs `LISTED` on `at_stage_t`/the kv4 tile (key position =
  `sel[i/32]*32 + i%32`) and the host's page-set choice. No current path creates such a range (a
  plan has no absence step; `forget` has no endpoint), so the contiguous precondition holds.
- Also remaining: the `candidate_range`-gated short-context route still picks the contiguous
  instantiation (correct, and no longer a different reader); collapsing the batch `any_sparse` fork
  is a separate simplification.

**C. Tier-independent identity: dropped.** Summaries are recomputed with the rows on promotion, so
pid stability is not needed for them; the token index already covers host entries; the only cost is
the dedup false negative §2 accepts. Pinning pids through demotion would make the VRAM pool a
reservation cache for cold entries.

**D. Placement-shaped serving.**

- `CtxAttach` gains an offset (`at`); `admit_peer_bus` fills the gaps instead of assuming the bus is
  the prefix (`assert_eq!(at, bus_len)` and `set_tokens_on(slot, bus_len, …)` are the prefix shape).
- Accounting from the plan: `prefilled_tokens` / `mounted_pages` / `padded_tokens`; delete
  `cached ⊆ prompt` and the `prompt − cached` subtractions in `ActiveDemand`;
  `SeqOutcome.cached_tokens`.
- `kv_publish` already takes a range (`start`); carry `first_logits` so a plan may end on a mount and
  sample from it (`pin_prefix` already fills the field).
- `capture_prefix_from_slot` publishes any range; a seam is only valid at the current frontier, so a
  non-tail capture publishes `seam = false`.
- The `Unsupported(…)` guard and the `Page::Write` last-page check are gone; the real invariant is
  "every page in a read's set is mapped", and that belongs in tests.

**E. Ancestor lookup for SCR.** `find_ancestor` uses `head_index` + LCP from 0, so an edit only finds
an ancestor whose *prefix* matches. `anchor_index` already gives the general form.

**F. Builder API: dropped.** A placement-shaped request is a `MountPlan { at }`; the plan builder is
append/map, and offset mounts are expressed by appending the gap first.

**G. Pads as a kind.** Pads are ordinary `Write` tokens today, so they cannot be dropped later,
counted, or excluded by a second reader. A `Step::Pad` (or a per-token mask) is the general form.
Keep the pad's token vector so positions and sampling stay right; report it separately.

**H. Window for a range's own tail.** `attach_range` installs SWA rows only when the range reaches
the *span's* tail (`from_page + pages == np`); a mid-span slice has no seam, so the following written
token's conv history and window are wrong. That is a correctness prerequisite for D: replay up to
`EXT` tokens after a mid-span mount (`skip_full_kv_write`), exactly as `.ikv` v2 does.

## 4. Known traps

- `demand.swa` is the **prefill peak**, not the decode footprint; `seq_page_demand(len).0` is smaller.
- A *partial* last page is legal only at the end of a stream; anywhere else it shifts positions.
- `Placement::map` fails unless the plan ends on a page boundary — append the boundary tokens first.
- `sel_buf` is sized `sel_slots * max_pages`; with pid keying the summary buffer is sized by the pool,
  but the selector's index space is still logical pages.
- `apply_scr` / `scr_serve` rely on `swa_min_kpos`; it is a transient window floor for a replay, not
  a row of the page table.

## 5. Validation

CPU (no GPU lock): `tools/inkdev.sh unit` → lib + `kv_native_stress` (plan tiling, content, `demand`
against an independent page-table replay, unaligned mount refusal, control-lane mapping).

GPU, paged: `tools/inkdev.sh test kv_native --paged`, `shared_kv`, `serve_e2e` (includes
`--sparse-topk` and `.ikv`/host spill), `swarm_core`.

Kernel edits: `tools/inkdev.sh harness paged` + `tools/inkdev.sh gate` (+ `--kv8` where the change
touches both layouts).

Final gate: `tools/inkdev.sh nobs-e2e` — live agent tool-calling against `serve-paged --kv4`.

## 6. Merge

`rocm` has not moved since `eb0ee53`, so a `--no-ff` merge is a byte-identical tree; verify with
`git diff --exit-code feat/kv-native-store rocm`.
