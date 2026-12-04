# Shared K/V: handoff

Branch `feat/kv-native-store` (based on `rocm` @ `eb0ee53`), not merged. Code state:

| commit | what |
|---|---|
| `5863b2d` | one page map, one reader; page-keyed Quest summaries |
| `1071124` | the listed value pass reads the owned row at its listed position |
| `c720b2f` | `gpuq` keeps a nested `--` |
| `caea145` | chunked Quest candidate scoring (one-off perf, not a workstream) |

The design is `docs/shared-kv.md`; this file is the state and the open design work.

Read this together with:

- `docs/shared-kv.md` — the protocol (page table, plan steps, page-set readers, padding, sparse
  visibility).
- `src/kv_native.rs` — the request plan (`Write` / `Map`) and `demand`.
- `src/serve/cache.rs` — the store (`CacheEntry`, `ChunkCache` = `SharedKv`).
- `src/serve/scheduler.rs` — admission (`try_fit_queued`), mounts (`admit_peer_bus`), `KvNative`
  (`kv_serve` at the bottom).

## 1. The model, as built

A stream is its page table plus `n_pos`: `PagedKv.seqs[seq].{full,swa}`. There is no second page map.

- A **request plan** is a flat sequence `Write(tokens) | Map{span,...}` that tiles `[0, len)`. It
  starts a stream; it does not edit one. There is no absence step.
- `resolve(plan)` returns `mounts` and `gaps`; `demand` charges only the gaps.
- **A read is over a page set**: `Contiguous` (identity list, fully mapped) or `Listed` (an ascending
  set of mapped pages). The list never contains an unmapped page, so no attention kernel tests
  `INVALID`, carries a `holes`/`is_sparse` flag, or masks a key.
- `--sparse-topk` builds a listed set from Quest scores. When the list is every page in order, the
  reader is `Contiguous`. A live edit of a stream (`unset(page) + release(pid)`) merely gives the
  next reader a smaller set.
- **One implementation per dtype, two instantiations**: `k_attn_paged_d_impl<LISTED>` (fp16/kv8) and
  `k_attn_paged_kv4_core<LISTED>` (kv4). The duplicate fp16 sparse kernel and the runtime
  `is_sparse` bool are gone.
- **Quest summaries belong to the page**: `[n_pages][n_full][NKV]`, keyed by pid while pool-resident
  and by logical page in the single-stream disk tier; sized by the pool (or one context on disk) and
  charged in the page budget. `summarized_to` is only a per-stream sweep high-water.
- **The prefill tile takes a page set too**: one implementation,
  `k_attn_b_tile_t<QT, TH, RS, LISTED>`, over the dense rings, the fp16/KV8 pool and the WHT-KV4 pool
  (the arithmetic is the same for all three, so they are bit-identical on the same rows). The host
  chooses `Contiguous` or `Listed` from the page table, never the kernel; a `forget`ed range is simply
  absent from the next chunk's set and nothing re-allocates it (`tests/paged_core/prefill_page_set.rs`).
  `INK_PF_LISTED=1` (or `Engine::set_prefill_listed`) hands every paged prefill its identity list, which
  makes the listed instantiation a differential of the contiguous one.

The placement edit algebra (`splice` / `forget` / `truncate` / `Part` / `Hole` / `Skip`) and its
shadow `BTreeMap` are deleted. Production editing is `ChunkCache::edit` → `eng.scr_apply` on the
engine page table, one implementation with row relocation and the tests. `kv_native` is only the
request plan.

## 2. Decisions (the ones that will be questioned)

- **No `injected` gate, no `INK_SPAN_INJECT`.** Mounting another producer's pages is the bus's normal
  mode. `context_digest` survives as *ordering*, never as a filter.
- **No needle, no forced `sel` inclusion.** A written page needs nothing; a mounted page needs a
  Quest summary, which the page-keyed table gives it. Visibility is observed, not enforced.
- **Padding over refusal.** A boundary page costs ≤ `KV_BLK-1` neutral tokens; pads are
  model-contract, not a fallback (`pad_token()` must be infallible).
- **The reader interface is a page set.** Contiguous and listed are compile-time instantiations of
  one implementation.
- **Metrics describe actions**: `prefilled_tokens`, `mounted_pages`, `padded_tokens`; `cached` at
  most as a display derivation.
- **Stays model-specific:** NoPE + relative bias, `.ikv` position 0 / BOS sink, conv seam + 4-token
  replay, quantised row layouts, sink/recent page policy, a published span being fully mapped,
  `n_sel ≤ 4096`.

## 3. Open work, in order

**1. Collapse the batch `any_sparse` fork.** The batched decode still gates on `any_sparse` and
dispatches the listed instantiation per stream. The reader interface is already per-stream; the
remaining work is grouping the batch by page-set kind so a mixed batch does not need two code paths.
`VerifyAttnMultiArgs` already carries per-span `n_sel`/`sel_stride`.

**2. Placement-shaped serving (D).**
- `CtxAttach` gains an offset (`at`); `admit_peer_bus` fills the gaps instead of assuming the bus is
  the prefix (`assert_eq!(at, bus_len)` and `set_tokens_on(slot, bus_len, …)` are the prefix shape).
- Accounting from the plan: `prefilled_tokens` / `mounted_pages` / `padded_tokens`; delete
  `cached ⊆ prompt` and the `prompt − cached` subtractions in `ActiveDemand`;
  `SeqOutcome.cached_tokens`.
- `kv_publish` takes a range (`start`) today; carry `first_logits` so a plan may end on a mount and
  sample from it (`pin_prefix` already fills the field).
- `capture_prefix_from_slot` publishes any range; a seam is only valid at the current frontier, so a
  non-tail capture publishes `seam = false`.
- The real invariant is "every page in a read's set is mapped"; assert it in tests, not in the
  engine.

**3. Mid-span window replay (H).** `attach_range` installs SWA rows only when the range reaches the
*span's* tail (`from_page + pages == np`); a mid-span slice has no seam, so the next written token's
conv history and window are wrong. Prerequisite for D: replay up to `EXT` tokens after a mid-span
mount (`skip_full_kv_write`), exactly as `.ikv` v2 does.

**4. SCR ancestor lookup (E).** `find_ancestor` uses `head_index` + LCP from 0, so an edit only finds
an ancestor whose *prefix* matches. `anchor_index` already gives the general form.

**5. Pads as a kind (G).** Pads are ordinary `Write` tokens today, so they cannot be dropped later,
counted, or excluded by a second reader. A `Step::Pad` (or a per-token mask) is the general form.
Keep the pad's token vector so positions and sampling stay right; report it separately.

**6. Summary high-water.** `summarized_to` is a sweep mark, not the table's identity. Producing each
page's summary at write/mount time (and deleting the mark) is the clean end state; it also removes
the O(context) re-sweep that `sync_stream_tables` does on an edit. Not required for correctness today.

**7. The contrast decode takes a page set.** `prefill_contrast` finishes a chunk through the decode
reader (`k_attn_paged_d`), which derives its key range from positions, so a stream with an absent range
must prefill with `--loop-cd 0`. Wiring the stream's page set into that launch (the decode kernel
already has the `LISTED` instantiation; `SparseAttnArgs` carries `n_sel`/`sel_off`) is what closes it.

**8. Residency demotion (§10 of the design) is specified, not implemented.**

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
`--sparse-topk` and `.ikv`/host spill), `swarm_core`; `paged_core` runs `prefill_page_set` (the
engine's listed prefill: identity list ≡ contiguous, then `forget`) and `prefill_bitexact` (dense ≡
paged).

Kernel edits: `tools/inkdev.sh harness paged` + `tools/inkdev.sh gate` (+ `--kv8` where the change
touches both layouts). With `INK_PF_LISTED=1` the same gate and bit-exactness runs read every prefill
through the listed instantiation, so a divergence between the two page-set kinds shows up as a logit
difference.

Final gate: `tools/inkdev.sh nobs-e2e` — live agent tool-calling against `serve-paged --kv4`.

## 6. Merge

`rocm` has not moved since `eb0ee53`, so a `--no-ff` merge is a byte-identical tree; verify with
`git diff --exit-code feat/kv-native-store rocm`.
