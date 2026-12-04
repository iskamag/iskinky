# Shared K/V: handoff

Branch `feat/kv-native-store` (based on `rocm` @ `eb0ee53`), five commits ahead, not merged.
The design is `docs/shared-kv.md`; this file is the state, the decisions, and the work that is left.

Read this together with:

- `docs/shared-kv.md` — the protocol (page map, spans, padding, forget, sparse visibility).
- `src/kv_native.rs` — the algebra; `impl Placement` is the whole model (~330 lines of code).
- `src/serve/cache.rs` — the store (`CacheEntry`, `ChunkCache` = `SharedKv`).
- `src/serve/scheduler.rs` — admission (`try_fit_queued`), mounts (`admit_peer_bus`), `KvNative`
  (`kv_serve` at the bottom).

## 1. What landed

| commit | what |
|---|---|
| `2b23a38` | one page-addressed store; serving charges placements |
| `ed262f4` | active sequences and stitched spans are charged their gaps |
| `e4ec2fb` | admission charges the page-exact candidate; a tier is storage, not geometry |
| `1fa1d0d` | a stream is a page map; an edit re-addresses, never recomputes |
| this | doc: pid-keyed summary table, hole exclusion, handoff |

The model, in one paragraph: **a stream is a sparse map `logical page → Write(tokens) |
Map{span, src_page}`**. `resolve` gives mount runs, written runs and holes; `demand` is the pages the
stream writes; a mount is a refcount and a table write. Rows carry no position (NoPE), so a mount is
re-addressable, never recomputed. Rows are not history-free, so sharing another producer's span is
the approximation the protocol makes on purpose (docs §1) — the engine's obligation is that the page
is *attended* (a scored Quest candidate with a real summary), not that it was computed here. Page
alignment is normalised with the model's pad token (`tokenizer.ggml.padding_token_id`, the one
`swarm::aligned` already uses); `forget` is the dual: unmap page-granular, zero shift, no padding.

## 2. Decisions and why (the ones that will be questioned)

- **No `injected` gate, no `INK_SPAN_INJECT`.** Mounting another producer's pages is the bus's normal
  mode; a same-path check forbids exactly the feature. `context_digest` survives as *ordering*
  (prefer same-path candidates), never as a filter. Dropping this also changes chunk stitching: a
  repeated passage matched at another offset is now reused by default.
- **No needle, no forced `sel` inclusion.** A written page needs nothing; a mounted page needs a
  Quest summary, which the pid-keyed table gives it for free. Visibility is observed (a harness query
  that matches a mount must select it), not enforced.
- **Padding over refusal.** A boundary page costs ≤ `KV_BLK-1` neutral tokens, and a splice spends up
  to three such runs (the page `at` falls inside, the parts' alignment, the tail's first page). The
  tail's sub-page suffix is *written* (that is the only recompute an edit does, ≤ 31 tokens) because a
  page table cannot address a suffix. Pads are model-contract, not a fallback: `pad_token()` must be
  infallible (assert at load, next to the NoPE check).
- **`forget` is zero-shift.** Unmapping pages keeps every position and every other page intact, so
  there is no padding and no re-addressing; the forgotten tokens are no longer attended while the rows
  computed after them keep their influence (pruning, not time travel).
- **Metrics describe actions, not prefix fractions**: `prefilled_tokens`, `mounted_pages`,
  `padded_tokens`; `cached` at most as a display derivation.
- **The chat/OpenAI surface is a special case of the contract** (an adapter that builds a prefix
  placement), not a second shape inside the engine.
- **Stays model-specific:** NoPE, `.ikv` position 0 / BOS sink, conv seam + 4-token replay, quantised
  row layout, sink/recent page policy, a *published* span being dense, `n_sel ≤ 4096`.

## 3. Remaining work, in order

**A. Summary table keyed by pid + hole exclusion (in flight, kernels).**

- `SparseState` (`src/engine/mod.rs`): `sum_buf` currently `[streams][n_full][max_pages][NKV]` × 264 B,
  i.e. ~16.5 KB per (stream, logical page) — gigabytes at a large `-c`. It must become
  `[pool_pages][n_full][NKV]`, with `pool_pages = paged.full.n_pages`, which means constructing
  `SparseState` *after* the page pool (move it into the `if paged_mode` block; the struct field is
  already `RefCell<Option<SparseState>>`).
- `k_summarize_full_pages` (`src/hip_kv4.hip:1020`): write at `SUM + (pid * n_slots + slot) * NKV + g`
  instead of `(slot * max_pages + page)`; return early on `pid == INVALID`; `QuestSumArgs.max_pages`
  becomes `n_slots`.
- `k_score_pages_quest` (`:1074`): page → pid via the page table (bind it at a free slot, pass
  `pt_wrap`), summary at the pid index, `-INFINITY` for a hole or an invalid summary.
- `k_select_sparse_pages_gpu` (`:1139`): sinks and recent are emitted unconditionally today — skip
  unmapped pages (needs the same table + `pt_wrap`). The picked set is already safe if holes score
  `-inf`.
- `sparse_select_gpu` (`src/engine/kv.rs:1418`): `n_sel` is currently static
  (`c0 + top_k.min(n_cand) + total - c1`) and feeds the split geometry and `AttnArgs.nkeys`. With
  holes it must be the **mapped** count of those three ranges, computable host-side from
  `p.seqs[seq].full` (no sync, and identical today when nothing is a hole).
- The CPU fallback `sparse_score_and_select` (`kv.rs:1477`) reads `sum_buf` per `(seq, page)`; same
  pid translation.
- `summarized_to` can stay as "pages this stream wrote that still need a summary" — with pid keying a
  reset is harmless (it re-sweeps, but mounted pages already carry valid pids); the end state is to
  summarize the written range of each prefill chunk and delete the mark.
- Validate: `tools/inkdev.sh harness paged` and `tools/inkdev.sh gate` (hand-written kernel edits),
  plus `serve_e2e` (`production_stack` runs `--sparse-topk 4`).

**B. Hole-aware reads, then allow `forget` in serving.**

- Sliding-window read and dense (`top_k == 0`) full read walk the page table directly: add the
  "mapped?" check where they already read the entry (`INVALID` is `u32::MAX`).
- `summarize_full_pages`' sweep must skip INVALID pages (pid keying handles it).
- `kv_serve` (`scheduler.rs`, bottom): drop the `Unsupported("serving a placement with holes")` guard.
  The sampler needs the frontier position, not `prompt.len()` (`flat` is the token vector and must
  not be assumed to be the stream when holes exist).
- Delete `swa_min_kpos`: it is a hole range `[0, min_kpos)` expressed as a special case.

**C. Tier-independent identity.** GPU entries are keyed by their pid list, Host entries by their token
vector, because demotion releases pids (`CacheTier::Host{full_pages: Vec<Vec<u8>>}`). One key for both
means the pool slot survives demotion (bytes move, pid stays reserved) — which is also what the
pid-keyed summary wants.

**D. Placement-shaped serving.**
- `CtxAttach { id, gain }` → an offset (`at`), so a context mounts mid-stream; mount offsets resolved
  once at admission and stored on the queued request; `admit_peer_bus` prefills the gaps and mounts at
  `at` (its `assert_eq!(at, bus_len)` and `set_tokens_on(slot, bus_len, …)` are the prefix shape).
- Accounting from the placement: `prefilled_tokens` / `mounted_pages` / `padded_tokens`; delete
  `cached ⊆ prompt` and the `prompt − cached` subtractions in `ActiveDemand`; `SeqOutcome.cached_tokens`.
- `kv_publish`: take a range, not `0..tokens.len()`; carry `first_logits` (the seam already has the
  field, `pin_prefix` already fills it) so a placement may end on a mount and sample from it.
- `capture_prefix_from_slot` publishes `0..n_past` with a `swa_min_kpos == 0` guard — capture any
  range.
- `assert_dense` / `assert_mounted_dense` / `assert_nope` call sites / `KvError::Hole` in the attention
  path: delete (the model is NoPE; a hole is legal; the real invariant is "every page in `sel` is
  mapped", and that belongs in tests).
- `SparseCfg` sink/recent stay policy.

**E. Ancestor lookup for SCR.** `find_ancestor` uses `head_index` + LCP from 0, so an edit only finds
an ancestor whose *prefix* matches — the "rewrite only, never insert into an existing context" limit.
`anchor_index` already gives the general form.

**F. Builder API.** `Placement` can express a hole at the front; the API (`append`, `map` at the end,
`splice`) cannot. Add `map_page(p, …)` / `write_page(p, …)`.

**G. Pads as a kind.** They are ordinary `Write` tokens today, so they cannot be dropped later, counted,
or excluded by a second reader. A `Page::Pad` (or a mask bit) is the general form.

**H. Window for a range's own tail.** `attach_range` installs SWA rows only when the range reaches the
*span's* tail (`from_page + pages == np`); a mid-span slice therefore needs a post-mount replay of up
to `EXT`. `.ikv` v2 already rebases its window pages onto the reader's offset — do the same here.

## 4. Known traps

- `demand.swa` is the **prefill peak**, not the decode footprint; `seq_page_demand(len).0` is smaller.
- A mount's last page may extend past `Resolved::len` (rows past the end are never read); any consumer
  tiling `[0, len)` must clip the final mount.
- A *partial* `Page::Map` is legal only as the stream's last page (`truncate` uses it); anywhere else
  it silently shifts positions.
- `Placement::map` fails unless the stream ends on a page boundary — pad first (`splice` does).
- `sel_buf` is sized `sel_slots * max_pages`; with pid keying the summary buffer is sized by the pool,
  but the selector's index space is still logical pages.
- `sum_buf` currently costs ~16.5 KB per (stream, logical page): `--sparse-topk` with a large `-c` is
  where the current sizing hurts first.
- `apply_scr` / `scr_serve` rely on `swa_min_kpos`; do not delete it before SCR is ported to holes.

## 5. Validation

CPU (no GPU lock): `tools/inkdev.sh unit` → lib 127 + `kv_native_stress` 9 (page-map tiling, content,
`demand` against an independent page-table replay, unaligned edits, forget, truncate, control-lane
refusal).

GPU, paged: `tools/inkdev.sh test kv_native --paged` (4), `shared_kv` (6), `serve_e2e` (8, includes
`--sparse-topk` and `.ikv`/host spill), `swarm_core` (3).

Kernel edits: `tools/inkdev.sh harness paged` + `tools/inkdev.sh gate` (+ `--kv8` where the change
touches both layouts).

Final gate: `tools/inkdev.sh nobs-e2e` — live agent tool-calling against `serve-paged --kv4`. It is
the only test that exercises the stack the way it is used; run it after the serving surface (D) lands.

## 6. Merge

`rocm` has not moved since `eb0ee53`, so a `--no-ff` merge is a byte-identical tree; verify with
`git diff --exit-code feat/kv-native-store rocm`.
