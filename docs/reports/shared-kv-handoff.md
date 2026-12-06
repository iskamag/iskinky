# Shared K/V: handoff

The protocol is `docs/shared-kv.md`; this file is where the code stands and what is left.

`feat/kv-native-shape` rebases the three branches below from `rocm` (`eb0ee53`) onto
`feat/mi-arousal-neuralese`; their commit content is unchanged and the MI tools survive.

| branch | what |
|---|---|
| `feat/kv-native-store` (`8808333`) | one page map, one reader, page-keyed Quest summaries, one request plan |
| `feat/listed-prefill` (on top) | one prefill tile + the listed reader, for prefill, the single and the batched decode, and verify |
| `feat/request-plan` (on top) | explicit context mounts, plan demand, `first_logits` at a mount |

`feat/request-plan` adds the offset-mount and frontier-logits cases in `shared_kv_serve`/`kv_native`
and the CPU-demotion mount case in `serve_e2e`.

`feat/listed-prefill` also adds `hip/gemmtest/pattnbench.hip` (the tile's throughput probe),
`tests/paged_core/prefill_page_set.rs`, `tests/paged_core/batch_page_set.rs`, and the tile's and the
listed batch's cases in `pagedtest.hip`.

This branch adds the native wire boundary: `POST /v1/kv/serve` parses a `Write`/`Map` plan,
builds `Placement` on the GPU thread, and returns token IDs and the charged cached pages.
`POST /v1/kv/publish` is token-first with explicit `embd` records and encoder fingerprint;
`CacheEntry.keys` carries vision content identity while `tokens` remain the logical model tokens.
`/context/publish` and chat/image input are adapters into it. `src/serve/http/` is split into
routing, parsers, scheduler commands, generation/SSE and I/O; the connection handler only parses
request lines and dispatches a typed `Route`. Validation: `tools/inkdev.sh unit`,
`tools/inkdev.sh build`, both HTTP smoke scripts, `serve_e2e production_stack_unified_e2e`, and
the one-load gate.

It also adds dual top-K (`--sparse-prefetch-k`) as one Quest ranking with two cutoffs: top-K is the
only attention read; the wider cutoff issues `POSIX_FADV_WILLNEED` on cold page blocks. A focused GPU
test asserts that the wide cutoff leaves disk attention bit-identical and issues hints. Fixing the
test exposed a pre-existing rebase fault: `k_score_pages_quest` declares slot 10, but the disk path
left it unbound and HIP launched the 11-argument kernel with 10 arguments. The disk path now binds
an unused slot 10 value and unbinds it after launch.

Residency now has a real VRAM→Host operation. `ChunkCache::demote` copies the span's raw full pages,
window tail, conv seam and first logits to host RAM, releases its pins, and keeps the id, lease and
token indexes. `attach_impl` promotes in place under the same id. `POST /context/demote` and
`GET /kv/{id}` expose the operation and its residency; mounted spans keep their VRAM pages until
detach. Host eviction and release now share one byte-accounting path.

Static admission charges a mounted span for its table edge, not its tokens: `admit_multimodal`
subtracts the spliced span length from the prefill page demand while max-ctx still covers the whole
logical stream.

Not done: persisted snapshot restore with `pages_hash` verify-or-refuse, HTTP endpoint for `forget`.

Completed on `feat/batched-read-grouping` (rebased onto `rocm`):
- **HTTP route/SSE cleanup:** typed routes, `StopWindow`, `ChatSseEmitter`, strict integer parsing,
  413 body cap, `inflight_b1` drain before KV/bus commands.
- **LISTED empty-wave fix & per-pid Quest summaries:** restored empty-wave/tail guards in
  `k_attn_paged_d_impl<true>` (fixing `disk_tier_e2e::kv4_sparse`), added `PageFreelist::gen` and
  direct pid-list summarization in `k_summarize_full_pages`.
- **Hole-free `forget` + `--sparse-topk` composition:** `k_score_pages_quest` and
  `k_select_sparse_pages_gpu` operate on dense mapped candidate/page lists on slot 10 with zero
  `INVALID` hole checks; CPU dual-cutoff selection unified in `src/sparse.rs::select_mapped_dual`.
- **Full-attention shared-PID batched decode:** `k_attn_paged[_kv4]_shared_b` +
  `k_attn_shared_combine_b` partition shared full-attention pids across active batch streams so shared
  KV pages are read once per group; SWA stays private local working memory (prefix forks copy on
  write).
- **One-plan scheduler & unified `kv_serve`:** `try_fit_queued` returns `RequestPlan` executed
  verbatim by `try_admit_fcfs`; all sequence retirements share `finish_active_seq`; `kv_serve_ex` runs
  chunked prefill on `ActiveSeq` with `Step::Pad`, `stop_tokens`, `finish_reason`, `publish_output`
  (`span_id`), and action metrics (`mounted_pages`, `prefilled_tokens`, `padded_tokens`); load-time
  `padding_token_id` validation; `Engine::forget` + `PagedBatchEngine::forget`.
- **3-tier residency & real `KvStats`:** `CacheTier::Disk` (`.ikv` v2 spill/load + cleanup on drop and
  release), `demote_to` (`VRAM <-> Host <-> Disk`), unified `promote` / `promote_host_prefix`,
  `POST /context/demote` `"tier": "host" | "disk"`, residency fields on `GET /kv/{id}` / `GET /context`
  / `GET /stats`, and real cumulative `KvStats` counters.

Read in this order: `docs/shared-kv.md` §1/§4.1/§7 → `src/engine/kv.rs` (`page_set`, `page_set_list`,
`span_set_slot`) → `src/engine/prefill.rs` (`encode_prefill_ex`, `encode_prefill_packed_inner`,
`prefill_page_set`) → `src/hip_attn.hip` (`k_attn_b_tile_t`, the row policies) → `src/engine/decode.rs`
(`layer`'s paged attention) and `src/engine/batch.rs` (`attn_batch_group`) → `src/engine/verify.rs`
(`span_read`) → `src/kv_native.rs`, `src/serve/{cache,scheduler}.rs`.

## 1. The model, as built

A stream is its page table plus `n_pos` (`PagedKv.seqs[seq].{swa,full}`). No second page map.

- A **plan** is a flat `Write | Map` sequence tiling `[0, len)`; it starts a stream, never edits one.
  `resolve` returns mounts and gaps; `demand` charges the pages written plus the final window a seam
  does not supply. `ActiveSeq` stores that demand.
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
- **A plan may end on a mount**: the span's `first_logits` seeds the first token
  (`kv_publish`/`publish_context` fill them; `.ikv` does not persist them).
- **A demoted stream** copies its rows into the CPU state and detaches its mounts; promotion
  continues from the copy, not from a re-mount.
- **A mount that stops short of its span's tail replays**: `attach_impl` re-runs the range's last
  ≤ `EXT` tokens with `skip_full_kv_write` (the mounted rows stay, the window and conv state are
  rebuilt), so every `attach_*` leaves a stream that can continue. `Mount { tail, seam, replay }`
  says what happened; a control span is refused mid-range, `Far` replays nothing.
- **Editing** is `ChunkCache::edit` → `eng.scr_apply` on the engine table (row relocation, tested).
  The placement edit algebra and its shadow map are deleted; `kv_native` is only the plan.

## 2. Decisions (the ones that will be questioned)

- **No provenance gate on a plan.** Mounting another producer's pages is normal; `context_digest` is
  ordering, never a filter. The serving stitcher keeps `span_inject` as a reuse policy (default off)
  for spans it finds by token prefix; an explicit mount is not gated.
- **No needle, no forced `sel` inclusion.** A written page needs nothing; a mounted page needs a
  summary, which the page-keyed table gives it.
- **Attention is MoE over memory.** Page summaries are router logits, top-K is the gate, the listed
  page set is dispatch, attention is the combine. Top-K keeps the K/V read path saturated with
  high-value pages. Mapped, resident and selected are separate states; selection grants no lifetime
  and changes no page table. Dual top-K ranks once and splits it: top-K is the only attention read,
  the wider cutoff issues host read-ahead hints under `--kv-disk`.
- **Padding over refusal.** A boundary page costs ≤ `KV_BLK-1` neutral tokens, model-contract, not a
  fallback (`pad_token()` must be infallible).
- **The reader interface is a page set, chosen on the host.** Contiguous and listed are instantiations
  of one implementation, not two kernels to keep in sync.
- **Metrics describe actions**: `prefilled_tokens`, `mounted_pages`, `padded_tokens`; `cached` is at
  most a display derivation.
- **Stays model-specific:** NoPE + relative bias, `.ikv` position 0 / BOS sink, conv seam + bounded
  replay, quantised rows, sink/recent policy, a published span being fully mapped, `n_sel ≤ 4096`.

## 3. Open work, in order

**0. Route batched reads for saturation. Done (full-attention shared-PID grouping).**
Full-attention batched decode partitions shared pids across streams (`build_shared_read_plan` /
`attn_batch_shared_group` -> `k_attn_paged[_kv4]_shared_b` + `k_attn_shared_combine_b`) so shared
context pages are read once per group while private pages use the standard listed kernel. SWA
(`EXT = 1024`, 33 pages) stays private local working memory and is never scraped for sharing.

**1. Collapse the batch `any_sparse` fork. Done.** Batched decode builds each token's read on the host
(the Quest selection when the table maps the range whole, else `page_set_list`) and dispatches one
group per kind; `AttnTok.{sel_off, slice}` carry the list and the packed arena slice. Verify does the
same per span in both of its paths, and `sel_buf` is gone: a selection writes the same pool as
`page_set`. A stream whose context no longer covers the range works in a batch now.

**2. Placement-shaped serving (D). Mostly done.**
- `CtxAttach.at` is required and page-aligned; `from_page`/`pages` (0 = through the end) name a
  page range of a page-aligned context, so `PendingMount` carries the range and every mount goes
  through `attach_range` (a range short of the tail replays its window, item 3; one ending the
  prompt has no `first_logits` and fails with its reason). `admit_multimodal` splices the range's
  tokens into the prompt; `admit_peer_bus` mounts the run at the frontier, queues later mounts in
  `ActiveSeq.pending`, and `advance_pending_mounts` applies them as the prefill reaches each `at`.
  A prefill segment is capped at the next mount. The HTTP layer requires `at` and invents no
  offset; `from_page`/`pages` are optional.
- The charge is the plan's: `try_fit_queued` returns the `Placement`'s `Demand`, `ActiveSeq` stores
  it, and `active_demands` uses it (`held_written_*` and the output growth stay). The final SWA
  footprint keeps the pages a seam does not cover; a NoPE chunk carries no window, so it pays its
  replay. `cached_tokens` is a metric, not a charge input.
- Still one plan: `try_fit_queued` builds the placement once, but the attach paths still re-derive
  their mounts from the cache. `RequestPlan { placement, decision, demand, transient }` remains the
  shape.
- A plan may end on a mount: `kv_publish` carries the publisher's `first_logits` (and
  `publish_context` fills them), so `kv_serve` and `admit_peer_bus` sample the first token from the
  mount. `capture_prefix_from_slot` still captures only `0..n_pos`.

**3. Mid-span window replay (H). Done.** The request surface mounts page ranges too:
`CtxAttach { from_page, pages }` (`CtxAttach::range`; HTTP `contexts[].from_page/pages`, 0 = through
the end), `PendingMount` carries the range, every scheduler mount goes through `attach_range`, the
plan charges it (`Placement::map(from, pages)`), and `attach_impl` treats a range of an unaligned
entry (a captured prefix, whose seam ends past its last full page) as never reaching the tail, so
it replays and never samples that entry's `first_logits`; the surface refuses unaligned contexts.
Validated with `tools/inkdev.sh unit` (`a_range_of_a_context_inserts_only_its_pages`),
`shared_kv_serve` (`a_context_range_mounts_like_a_whole_context`: page 1 of a 4-page context at 32
gives the same 8 tokens as a from-scratch prefill of the same final tokens, 32 cached + 32 replayed,
and a range ending the prompt fails with "no first logits"), `shared_kv`, `kv_native`, `swarm_core`,
`serve_e2e cpu_offload_promote`. Remaining in D: the one-plan refactor (`RequestPlan { placement,
decision, demand, transient }`) and `capture_prefix_from_slot` capturing only `0..n_pos`.

An earlier intermittent fault in `k_packed_kvprep_b` after context mounts was a HIPCC/gfx1030
scheduling hazard: an unreachable branch in that kernel changes the generated schedule and keeps
the KV store in range. `tools/mi/kvprep_fault_repro.sh` is the fresh-process regression check.
 `attach_impl` maps the range's full pages as before and,
when the range does not reach the span's tail (`Aperture::Near`), replays its last `min(len, EXT)`
tokens through `encode_prefill_ex` with `skip_full_kv_write: true`: the mounted rows stay, the
sliding window pages of `[r0, end)` are allocated (checked against the pool before anything is
mapped) and written, and the conv state is rebuilt. At the frontier (`r0 == n_pos`) the replay
continues the stream's conv state; inside the range it starts cold. The replay reads down to the
stream's `swa_min_kpos` (so a written run before the mount supplies the early window rows), and a
replay longer than a window raises the floor to `r0`, which keeps the capture gate
(`swa_min_kpos == 0`) from publishing an approximate window. The stream's token buffer gets the
range's tokens (so the think state scans real tokens). `kv_serve` threads the floor through its
written runs and refuses a plan ending on a range short of the tail (no `first_logits`);
`start_after_mount` requires `tail`. `mount_replayed_tokens` counts the replay (neither prompt nor
cached). Control spans are refused mid-range (`KvError::MidRangeControl`).
Validated with `tools/inkdev.sh unit` (random plans now mount random page ranges against the
page-table oracle; a mid-range mount is charged for the window it replays), `shared_kv` (a 64-token
mid-range mount under the reader's own prefix continues bit-exactly; 33 pages → `EXT` replay, floor
32, KLD vs from-scratch in the bounded-replay range; `Far` and control arms), `kv_native`
(`kv_serve` with a mid-range mount at 0 and after a written run; demand 3 vs the tail range's 1; a
plan ending on a mid-range mount refused with no mount left behind), `shared_kv_serve`, `swarm_core`.

**4. SCR ancestor lookup (E). Done.** `find_ancestor` scans `anchor_index` for the longest run at
any offset (the opening is one alignment; `head_index` still covers entries shorter than the stride
index), `try_scr_edit` decides on `plan_scr`'s spans (`Span::Compute` before the ancestor's end and
`reused_tokens` after repair) instead of an LCP, and a seam is optional: a chunk entry is a valid
ancestor and its window is replayed. Admission still charges the whole prompt for an edit, so a
tight pool can refuse one SCR could serve; that is item 2's plan accounting.

**5. Pads as a kind (G). Done.** `Step::Pad(usize)` + `Placement::pad` / `pad_to_page` +
`resolve_with_pad` / `tokens_with_pad` + `{"pad": N}` on `POST /v1/kv/serve`, backed by load-time
validated `Engine::pad_token()` and reported as `padded_tokens` separately from `prefilled_tokens`.

**6. Summary high-water. Done (per-pid generation tracking).** `PageFreelist::gen` tracks per-pid
generations so `k_summarize_full_pages` summarizes newly written/promoted pids directly via pid list.

**7. Residency demotion. Done (VRAM ↔ Host ↔ Disk).** `CacheTier::Disk` backs cold spans with `.ikv`
v2 files, `demote_to` / `POST /context/demote` accepts `"host"` or `"disk"`, `promote` promotes both
Host and Disk in place under the same id, and `GET /kv/{id}` / `GET /stats` report residency and bytes.

## 4. Contracts

- A read names pages. `page_set` returns `None` when the table maps the range whole (the contiguous
  read), else the ascending mapped pages of the range (the listed read). The list holds logical
  pages; the kernel resolves each through the bound table.
- A list slot belongs to one reader: prefill `2*seq+kind`, decode `2*streams+2*seq+kind`, verify one
  per span. `sel_off` is a page index into the bound pool, `slot * list_stride`; the pool is bound
  whole and `sel_stride` is `list_stride`.
- `page_set`'s `kind` is the layer kind: 0 sliding window, 1 full attention.
- `nkeys`/`kps` are key counts in every layout; `n_sel`/`pps` are page counts, and the sparse
  wrappers are the one place that multiplies by `KV_BLK`.
- A packed batch token names its stream in `AttnTok.par`, `(seq + 1) << 8`, and its arena slice in
  `AttnTok.slice`; `par == 0` means the grid index (an unpacked token).
- A Quest selection runs only over a range the table maps whole; its sink and recent pages are
  emitted by logical index.
- `swa_min_kpos` is a transient window floor for a replay, not a row of the page table.
- A mount leaves a continuable stream: `Mount.tail` (the range reaches the span's tail, so its seam
  and `first_logits` apply), `Mount.seam` (installed), `Mount.replay` (tokens re-run; the range's
  tokens are on the stream's token buffer). A replay past a window sets the floor to `r0`. A range
  of an unaligned entry (a captured prefix) never reaches the tail its seam ends past, so it
  replays and never samples that entry's `first_logits`; the request surface mounts page-aligned
  contexts only.
- `demand.swa` is the prefill peak; `seq_page_demand(len).0` is the decode footprint.
- `page_sets` holds `4*streams + 2*MVB_MAX_NT` lists of `list_stride = max_ctx.div_ceil(KV_BLK)`
  pages. The summary buffer is sized by the pool; a selector indexes one stream's logical pages.
- `INK_PF_LISTED` forces the identity list on full-attention prefills; the SWA tile's listed read
  is covered by the harness.

## 5. Validation

- CPU: `tools/inkdev.sh unit` (lib + `kv_native_stress`, random page-range mounts against the oracle).
- GPU, paged: `paged_core prefill_page_set`, `batch_page_set` and `prefill_bitexact`; `kv_native`,
  `shared_kv`, `shared_kv_serve` (contexts and context ranges at offsets), `serve_e2e`
  (`--sparse-topk`, `.ikv`/host spill, the context-mounted demotion), `swarm_core`.
- Kernels: `tools/inkdev.sh harness paged` + `gate` (+ `--kv8` if both layouts are touched). With
  `INK_PF_LISTED=1` the gate and `prefill_bitexact` read every full-attention prefill through the
  listed instantiation, so a divergence shows as a logit difference.
- Final gate for serving changes: `tools/inkdev.sh nobs-e2e` (live tool-calling, `serve-paged --kv4`).

## 6. Merge

`rocm` has not moved since `eb0ee53`, so a `--no-ff` merge of `feat/request-plan` is a byte-identical
tree: verify with `git diff --exit-code feat/request-plan rocm` (or equal `git rev-parse <ref>^{tree}`)
instead of re-running the suites. Re-test after a hand-resolved conflict or if `rocm` moved.
