# Shared K/V: handoff

The protocol is `docs/shared-kv.md`; this file is where the code stands and what is left.

Both branches are unmerged into `rocm` (`eb0ee53`):

| branch | what |
|---|---|
| `feat/kv-native-store` (`8808333`) | one page map, one reader, page-keyed Quest summaries, one request plan |
| `feat/listed-prefill` (on top) | one prefill tile + the listed reader, for prefill, the single and the batched decode, and verify |

`feat/listed-prefill` also adds `hip/gemmtest/pattnbench.hip` (the tile's throughput probe),
`tests/paged_core/prefill_page_set.rs`, `tests/paged_core/batch_page_set.rs`, and the tile's and the
listed batch's cases in `pagedtest.hip`.

Read in this order: `docs/shared-kv.md` §1/§4.1/§7 → `src/engine/kv.rs` (`page_set`, `page_set_list`,
`span_set_slot`) → `src/engine/prefill.rs` (`encode_prefill_ex`, `encode_prefill_packed_inner`,
`prefill_page_set`) → `src/hip_attn.hip` (`k_attn_b_tile_t`, the row policies) → `src/engine/decode.rs`
(`layer`'s paged attention) and `src/engine/batch.rs` (`attn_batch_group`) → `src/engine/verify.rs`
(`span_read`) → `src/kv_native.rs`, `src/serve/{cache,scheduler}.rs`.

## 1. The model, as built

A stream is its page table plus `n_pos` (`PagedKv.seqs[seq].{swa,full}`). No second page map.

- A **plan** is a flat `Write | Map` sequence tiling `[0, len)`; it starts a stream, never edits one.
  `resolve` returns mounts and gaps; `demand` charges the gaps.
- **A read is over a page set**: `Contiguous` (identity list) or `Listed` (ascending mapped pages).
  The list never holds an unmapped page, so no kernel tests `INVALID`, carries a sparse flag or masks
  a key. The host chooses, never the kernel.
- **Two builders of a list, one pool**: `--sparse-topk` (Quest scores) and `Engine::page_set` (the
  mapped pages of a logical range), both writing `sel_off` pages into `page_sets`. `None` = read
  contiguous. A selection runs only over a range the table maps whole.
- **One implementation per dtype, two instantiations**: the prefill tile
  `k_attn_b_tile_t<QT, TH, RS, LISTED>` (`RS` = dense rings / fp16-KV8 pool / WHT-KV4 pool, same
  arithmetic, bit-identical on the same rows) and the decode `k_attn_paged_d_impl<LISTED>` /
  `k_attn_paged_kv4_core<LISTED>`, each with a thin batched wrapper (`..._b` contiguous,
  `..._listed_b` listed). The duplicate fp16 sparse kernel and the `is_sparse` bool are gone.
- **The single decode takes a page set too**, which is what makes `--loop-cd` work: the contrast
  finishes a prefilled chunk through the decode reader inside the prefill's command buffer, so prefill
  and decode lists use different `page_sets` slots.
- **`INK_PF_LISTED=1`** (or `Engine::set_prefill_listed`) hands every paged prefill's full-attention
  layers their identity list, making the listed instantiation a bit-exact differential of the
  contiguous one. Full attention only: its list grows at the end, so a forced list cannot be seen
  shifting under an in-flight chunk. The SWA tile's listed read is covered by the harness.
- **Quest summaries belong to the page**: `[n_pages][n_full][NKV]`, keyed by pid while resident and
  by logical page in the single-stream disk tier; sized by the pool and charged in the page budget.
  `summarized_to` is only a sweep high-water.
- **Editing** is `ChunkCache::edit` → `eng.scr_apply` on the engine table (row relocation, tested).
  The placement edit algebra and its shadow map are deleted; `kv_native` is only the plan.

## 2. Decisions (the ones that will be questioned)

- **No `injected` gate, no `INK_SPAN_INJECT`.** Mounting another producer's pages is normal.
  `context_digest` survives as ordering, never as a filter.
- **No needle, no forced `sel` inclusion.** A written page needs nothing; a mounted page needs a
  summary, which the page-keyed table gives it.
- **Padding over refusal.** A boundary page costs ≤ `KV_BLK-1` neutral tokens, model-contract, not a
  fallback (`pad_token()` must be infallible).
- **The reader interface is a page set, chosen on the host.** Contiguous and listed are instantiations
  of one implementation, not two kernels to keep in sync.
- **Metrics describe actions**: `prefilled_tokens`, `mounted_pages`, `padded_tokens`; `cached` is at
  most a display derivation.
- **Stays model-specific:** NoPE + relative bias, `.ikv` position 0 / BOS sink, conv seam + bounded
  replay, quantised rows, sink/recent policy, a published span being fully mapped, `n_sel ≤ 4096`.

## 3. Open work, in order

**1. Collapse the batch `any_sparse` fork. Done.** Batched decode builds each token's read on the host
(the Quest selection when the table maps the range whole, else `page_set_list`) and dispatches one
group per kind; `AttnTok.{sel_off, slice}` carry the list and the packed arena slice. Verify does the
same per span in both of its paths, and `sel_buf` is gone: a selection writes the same pool as
`page_set`. A stream whose context no longer covers the range works in a batch now.

**2. Placement-shaped serving (D).**
- `CtxAttach` gains an offset (`at`); `admit_peer_bus` fills gaps instead of assuming the bus is the
  prefix (`assert_eq!(at, bus_len)` and `set_tokens_on(slot, bus_len, …)` are the prefix shape).
- Accounting from the plan; delete `cached ⊆ prompt` and the `prompt − cached` subtractions in
  `ActiveDemand`; `SeqOutcome.cached_tokens`.
- `kv_publish` carries `first_logits` so a plan may end on a mount and sample from it (`pin_prefix`
  already fills the field).
- `capture_prefix_from_slot` publishes any range; a seam is valid only at the frontier, so a non-tail
  capture publishes `seam = false`.
- The invariant "every page in a read's set is mapped" belongs in tests, not in the engine.

Shape it as one request plan: `try_fit_queued` already builds the `Placement` for the prompt, and
every attach path rebuilds the same mounts by hand. Build it once (`RequestPlan { placement,
decision, demand, transient }`), use it for the fit check and for the attach, and store its `Demand`
in `ActiveSeq` so `active_demands` stops deriving the charge from `prompt.len() - cached_tokens`
(`held_written_*` and the output growth stay). A mount at `at` whose span tail is not at `at + len`
needs item 3 first.

**3. Mid-span window replay (H).** `attach_range` installs SWA rows only when the range reaches the
span's tail (`from_page + pages == np`); a mid-span slice has no seam, so the next token's conv history
and window are wrong. Prerequisite for D: replay up to `EXT` tokens after a mid-span mount
(`skip_full_kv_write`), as `.ikv` v2 does.

**4. SCR ancestor lookup (E). Done.** `find_ancestor` scans `anchor_index` for the longest run at
any offset (the opening is one alignment; `head_index` still covers entries shorter than the stride
index), `try_scr_edit` decides on `plan_scr`'s spans (`Span::Compute` before the ancestor's end and
`reused_tokens` after repair) instead of an LCP, and a seam is optional: a chunk entry is a valid
ancestor and its window is replayed. Admission still charges the whole prompt for an edit, so a
tight pool can refuse one SCR could serve; that is item 2's plan accounting.

**5. Pads as a kind (G).** Pads are ordinary `Write` tokens, so they cannot be dropped, counted or
excluded by a second reader later. A `Step::Pad` (or a per-token mask) is the general form; keep the
pad's token vector so positions and sampling stay right.

**6. Summary high-water.** `summarized_to` is a sweep mark, not the table's identity. Producing each
page's summary at write/mount time removes the O(context) re-sweep `sync_stream_tables` does on an edit.
Not needed for correctness today.

**7. Residency demotion** (§10 of the design) is specified, not implemented.

## 4. Known traps

- `demand.swa` is the **prefill peak**, not the decode footprint; `seq_page_demand(len).0` is smaller.
- A partial last page is legal only at the end of a stream; anywhere else it shifts positions.
- `Placement::map` fails unless the plan ends on a page boundary — append the boundary tokens first.
- `page_sets` holds `4 * streams + 2 * MVB_MAX_NT` lists of `list_stride = max_ctx.div_ceil(KV_BLK)`
  pages; the summary buffer is sized by the pool, but the selector's index space is still one
  stream's logical pages.
- `apply_scr` / `scr_serve` rely on `swa_min_kpos`: a transient window floor for a replay, not a row
  of the page table.
- `page_set`'s `kind` is **0 = sliding window, 1 = full attention** (`if l.swa { 0 } else { 1 }`).
  Inverting it silently reads the sliding-window table for a full-attention layer.
- A list offset (`PagedBAttnArgs.sel_off`, `SparseAttnArgs.sel_off`, `VerifyAttnMultiArgs`'s
  `sel_stride`, `AttnTok.sel_off`) is a **page index** into the bound pool (`slot * list_stride`);
  the pool is bound whole and `sel_stride` is `list_stride`, never the slot byte offset.
- `page_sets` is host-pinned and shared by slot: a decode inside a prefill's command buffer must not
  clobber the chunk's list (hence `page_set_slot(.., decode = true)`).
- A list slot is keyed by **reader** (stream+kind, or span), not by layer or step, and is rewritten
  in place. Encoding enqueues launches, so a later step's host write can overlap an earlier step's
  kernel: the bytes the earlier reader takes must not change under it. It takes `nkeys` entries from
  the slot, and the lists that occur in serving are append-only (a full-attention range grows at the
  end) or device-written (the Quest selection, ordered on the queue). A sliding-window list would
  also *lose* pages at the front as the window slides, but a SWA read lists pages only when the
  context does not cover its range, which serving does not produce (the `INK_PF_LISTED` differential
  is scoped to full attention for that reason; the SWA tile's listed read is covered by the harness). `forget` is a turn-boundary operation on a quiesced
  stream, so it never edits a table under an in-flight step. The batch recomputes `maps_range` per
  layer today; the read *kind* is a property of the step's reader, so computing it once per step
  belongs with the step's plan (item 2).
- The batch wrapper still defaults a token's stream to its grid index when `AttnTok.par`'s high byte
  is 0, while `AttnTok.slice` is the arena slice: a caller that packs tokens must set `par`
  (`(seq + 1) << 8`). The engine always does; the harness cases are unpacked.
- `AttnTok.nkeys`/`kps` are **key counts in every instantiation**, fp16/KV8 and WHT-KV4 alike; only
  the sparse wrappers see pages (`SparseAttnArgs.n_sel`/`pps`) and are the one place that multiplies
  by `KV_BLK`. A listed read must name whole pages (`nkeys % KV_BLK == 0`), which the batch gateway
  asserts.

## 5. Validation

- CPU: `tools/inkdev.sh unit` (lib + `kv_native_stress`).
- GPU, paged: `paged_core prefill_page_set`, `batch_page_set` and `prefill_bitexact`; `kv_native`,
  `shared_kv`, `serve_e2e` (`--sparse-topk`, `.ikv`/host spill), `swarm_core`.
- Kernels: `tools/inkdev.sh harness paged` + `gate` (+ `--kv8` if both layouts are touched). With
  `INK_PF_LISTED=1` the gate and `prefill_bitexact` read every full-attention prefill through the
  listed instantiation, so a divergence shows as a logit difference.
- Final gate for serving changes: `tools/inkdev.sh nobs-e2e` (live tool-calling, `serve-paged --kv4`).

## 6. Merge

`rocm` has not moved since `eb0ee53`, so a `--no-ff` merge of `feat/listed-prefill` is a byte-identical
tree: verify with `git diff --exit-code feat/listed-prefill rocm` (or equal `git rev-parse <ref>^{tree}`)
instead of re-running the suites. Re-test after a hand-resolved conflict or if `rocm` moved.
