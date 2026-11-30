# Paged KV foundation -- design

Status: Phase 0 + 1 + 2 merged as opt-in `INK_PAGED_KV=1` (paged prefill and decode), with fp16 or
`--kv8` pages. Phase 3a (per-sequence state) is merged; Phase 3a' (drop the dense SWA
prefill ring) is next.
This is the first parallelism prerequisite: multi-stream serving, shared-KV swarms, SCR suffix reuse
and on-disk caches all need page tables and refcounted pages. The default cache is still the two dense
position-indexed rings (`kv_swa`, `kv_full`).

## Phases 0 + 1: paged decode

Opt-in `INK_PAGED_KV=1`, **single-stream paged decode**:

- `src/paged.rs`: allocator/page table with refcounts and COW;
- `src/hip_paged.hip`: `k_attn_paged_d`;
- decode is **bit-identical** (same K/V read order; only addressing changes);
- flag off is a no-op;
- the page table is written on the device (`k_pt_set`) so no host->device copy is on the decode path;
  each step reads one of two table buffers, refreshed after the step that last held it has finished;
- the sliding-window page that falls out of the 33-entry table is returned to the allocator only after
  the newest step that could read it (`pos-2`) has completed. Two steps are in flight.

The pool is allocated at load (the context is known), so prefill and decode share it; nothing is
ingested after the prompt and no dense full-attention ring exists in paged mode.

## Phase 2: paged prefill

- **Full-attention slots write and read pages directly.** `k_kvprep_paged_b` is a copy of the
  generated `k_kvprep_b` with the cache row replaced by the page-table row, and `k_attn_b_paged` is
  `k_attn_b_h` with `at_stage` taking the row from the page table. The arithmetic is the generated
  one, so prefill K/V rows, Q/R prep, chunk logits and decode logits are bit-identical.
- **Sliding-window slots keep the existing scratch path**: the dense window ring (one window per
  slot, `EXT` rows) plus the linear arena scratch. After each chunk every sliding-window slot's final
  window is copied ring -> pages (`k_page_ingest`). The ring is the cross-chunk history: with 33 pages
  a chunk of `EXT` tokens recycles every page the chunk's own early queries still need, so a page-only
  sliding-window prefill cannot work without a temporary page set larger than the window. The ring is
  bounded by the window, not the context, and is the only dense K/V left in paged mode.
- Page mapping for a chunk (`PagedKv::prepare_prefill`) happens before the chunk's kernels:
  every full-attention page of the chunk, and only the final-window pages of the sliding-window kind.
  Chunk boundaries are page-aligned except the last chunk of a prompt, whose first/last page may
  already exist. Entries are written to the device (parity 0) in the chunk's own command buffer.
- `Engine::paged_finish_prefill` (end of `Session::prefill`) writes every entry to both decode parity
  tables. `Session::resume` stays rejected; a prefill after a paged decode refreshes the window ring
  from the pages first, so multi-turn sessions work.
- Context is no longer capped at 8K: the dense full-attention ring that forced that is gone. The
  pool costs 32 KiB of full-attention cache per token plus a fixed 33-page window pool and the fixed
  window ring; `weight_budget` accounts for all of it before the weights are placed.

## Layout

- Page = 32 tokens (`KV_BLK=32`).
- 40 SWA slots (window 1024) + 8 full slots (physical layers 5, 11, 17, 23; slot ids
  `{5,11,17,23,29,35,41,47}`).
- 33 SWA pages per sequence (32 visible + one slack page for unaligned windows).
- A page id indexes that page **across all slots of its kind**; one pid shares the 40-slot or
  8-slot block atomically. This is the property that makes prefix sharing and COW simple.

```
kv_swa : [40 slots][swa_cap_pages][2][NKV][32][HD] * elem
kv_full: [ 8 slots][full_cap_pages][2][NKV][32][HD] * elem
```

Per-page bytes are 128 KiB per slot in fp16 and 64 KiB with `--kv8` (a page id spans every slot of
its kind, so its block is 2.5 MiB / 512 KiB for the 40 sliding-window and 8 full-attention slots).
The conv seam is 3.66 MiB per sequence. All page arithmetic is 64-bit.

Page table per sequence: `full_pt: u32[ceil(max_ctx/32)]`, `swa_pt: u32[33]`. Double-buffer the
tables for the two decode steps in flight; never upload a table an in-flight kernel can read.

## Kernels

New in `src/hip_paged.hip` (included at the end of `src/hip_gemm.hip`; its build script entry is in
`build.rs`). Buffer slots follow the engine ABI: the K/V pointer is slot 3, the argument block slot 5,
and the page table is slot 8 for every paged kernel. The sliding-window window commit reads the dense
ring on slot 3 and the pool on slot 8, with the table on slot 9 (the old ingest ABI).

- `k_attn_paged_d` -- decode attention with page lookup; same split-K, softmax and load order as
  `k_attn_d`, so bit-identical. The split's page bases are staged in LDS once per split (a 64-bit
  element offset per page, including the block's group); a row is one LDS read, the K->V constant and
  `off * HD`. The fp16 row the `owns` branch writes is rounded exactly as `k_attn_d`'s codegen rounds
  it (exact product, one conversion); a plain f32 multiply followed by a half conversion double-rounds
  and differs by 1 ulp on a tie.
- `k_attn_b_paged` -- prefill attention over full-attention pages (`PagedBRow`, `at_page_row`); its
  `at_stage` reads an int8 row through the page table in a `-DKV8` build.
- `k_kvprep_paged_b` -- full-slot K/V prep with page writes.
- `k_page_ingest` -- dense ring <-> page rows over a slot range: sliding-window window commit and
  refresh after decode, plus tests. `k_kvcopy_paged` / `k_page_copy` / `k_pt_set` -- one-row
  relocation, page copy (COW, prefix pinning, disk paste) and one page-table entry. Raw byte copies
  for kv8 records; never re-quantize on copy.

Reuse: `k_attn_d`, `k_attn_b`, `k_kvprep_b`, `k_state_upd`, `k_postconv_b`, `k_loopcd_cs`,
`k_mv`/`k_moe_*`/`k_gemm*`. Do **not** port the Metal WMMA/`_sg`/`_h` kernels; shared prefix pages
are just pids in the same table, so the prefix/suffix cascade is unnecessary.

SWA prefill keeps the existing scratch path (a chunk >1024 would wrap the ring before early queries
read their keys) and copies only the final window into pages after each chunk; see Phase 2 above.

## Correctness

- **NoPE**: K/V rows carry no position; relocation is a raw copy. A full-attention page can be
  reused at any logical position and in any order, and a table may be assembled from pages of
  different sources: only the 40 sliding-window slots (the window) and the 3-tap conv seam depend on
  order. Assert the GGUF `rope.dimension_count == 0` before enabling sharing.
- **Relative bias and tau** are recomputed from logical positions at attention time (`d = pos-key_pos`,
  tau on Q/R). Never cache prepared Q/R assuming a position.
- **SWA ring**: 33 pages of 32 tokens; the visible window never aliases the page being written.
  Assert `visible_blocks <= 33`.
- **kv8 scales live inside the row**; page copy/COW/relocate/disk must be byte copies.
- **Conv seam**: snapshot all 48 slots (3.66 MiB) at prefix/suffix boundaries. `W=3` replay is
  conv-exact; longer `W` is a quality heuristic, not exactness.
- **Full slots cannot be reconstructed** from a bounded window; store/compress them.
- Generic `cs_bak` for the whole 48-slot region, not just the six tail slots.
- `--loop-cd` identity tests (`1e-30` and `1 --loop-cd-pass 2`) must still be byte-exact.

## As implemented

- `src/paged.rs`: `PageFreelist` (page ids + refcounts), `PageClass` (pool buffer, slot/page
  addressing), `PageTable` (entries, per-index logical page, wrap and two parity buffers, `mark_all`),
  `SeqSlot`, `PagedKv` (`prepare_prefill`, `prepare`, `clear`, `cow`, `share`, byte accounting).
- `Engine.paged` is allocated at load for the whole context; `paged_decode()` means the pool exists.
  `Engine::paged_finish_prefill` syncs both parity tables after the prompt; `Engine::paged_resync_swa`
  rebuilds the window ring before a prefill that follows a decode.
- Gated while `INK_PAGED_KV` is set: `qcap`, `prune`, `kv_dump`, `kv_screen`, `snapshot`/`restore`,
  `--kv-disk`, `--loop-cd`. `Session::resume` is refused.
- `--kv8` pages are the same layout with `kv_t` = int8 rows: the page buffers are sized with `kvb`
  (1), `k_attn_paged_d` reads the row's in-row scale exactly as `k_attn_d` does, and every ingest,
  relocation and page copy is a whole-record byte copy.
- `Engine::kv_bytes()` adds the paged pools and tables; `paged_bytes()` is the pool+table total.
- Phase 3a, per-sequence state: `PagedKv.seqs` holds one `SeqSlot` (`n_pos`, `cs`, page tables) per
  stream; `Engine::load_with_opts(LoadOpts { max_ctx, kv8, streams })` sizes the CS pool, token rows
  and page tables for `streams` sequences (pools are the context's page count times `streams`; the
  page budget comes with the scheduler). `Engine::cs_off(seq, slot)`, `Session::with_stream`,
  `Engine::reset_stream` and the `*_on(seq, ...)` step/prefill/token entry points carry the stream;
  `load`/`load_with`, `step`, `encode_step`, `encode_prefill`, `set_tokens` and `token_at` stay the
  B=1 presets. Stream B=1 is byte-identical to the merged phase 2.
- Result: dense and paged prefill logits are bit-identical at every chunk boundary at 1K/4K/8K
  (`INK_CHUNK` 256 and 1024), and every cached row matches (all positions of the full-attention slots,
  the final window of the sliding-window slots). Decode logits and all 48 slots' K/V rows are
  bit-identical at 1K/4K. Paged prefill and decode are within noise of dense.

## Tests

    cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o paged pagedtest.hip && ./paged
    hipcc -O3 -DKV8 --offload-arch=gfx1030 -I ../../src -I ../../hip -o paged_kv8 pagedtest.hip && ./paged_kv8

`pagedtest.hip` checks addressing, `k_attn_paged_d` against `k_attn_d` bit for bit (nkeys around
page and window boundaries, split counts 1..8, sliding-window and full tables up to 10K keys and the
table fallback, the written K/V row), `k_kvprep_paged_b` and `k_attn_b_paged` against the dense
prefill kernels, dense->paged->dense row copy, one-row relocation, page copy and the CS
snapshot/restore. `src/paged.rs` has the allocator/table unit tests (`cargo test --lib paged::`).

The kv8-vs-fp16 quality comparison (KLD both ways, max-abs, argmax agreement) for prefill and decode
on wikitext is `tests/kv8_quality.rs` (`KV8Q_PAGED=1` also compares paged kv8 against paged fp16).

End to end, `tests/paged_bitexact.rs` runs dense and paged in separate processes, replays the dense
tokens through paged decode and compares every logit of every step as raw bits, plus every slot's K/V
row at the first decoded position. `tests/paged_prefill_bitexact.rs` does the same for prefill: the
same tokens in the same chunks, comparing every chunk's logits and every cached row
(`PAGED_PF_FULL=1` adds the 8K cases):

    INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
      cargo test --release --test paged_bitexact -- --ignored --nocapture
    INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf PAGED_PF_FULL=1 \
      cargo test --release --test paged_prefill_bitexact -- --ignored --nocapture

`tests/paged_streams.rs` sizes one engine for two sequences, runs each prompt alone and then both
interleaved, and compares every logit bit for bit; it also asserts the two page tables share no page:

    INK_PAGED_KV=1 INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
      cargo test --release --test paged_streams -- --ignored --nocapture

## Phases

1. **Phase 1** -- single-stream paged decode, bit-identical, opt-in. Merged.
2. **Phase 2** -- paged prefill; no ingest, no dense full-attention ring. Merged.
3. **Phase 3** -- multi-stream serving: separate paged batch/scheduler path. `BatchEngine` cannot
   be reused on ROCm (it asserts `hgemm` and its memory limit is wrong for HIP). Phase 3a
   (per-sequence state) is merged.
4. **Phase 4** -- SCR (suffix relocation + repair window), shared-KV swarms, prefix radix, on-disk
   exact paste, kv8 compression (done, opt-in) and WHT-KV4 (not started).

## Blockers / gotchas

- **`--kv8` and `--kv-disk` stay separate**: the disk tier is fp16-only and refuses an 8-bit cache.
  The dev tools that read the fp16 cache fail closed under `--kv8`; `Session::resume` is
  width-agnostic because it trusts the in-process cache.
- `BatchEngine::try_new` asserts `eng.hgemm` (false on ROCm) and its `safe_mem_limit` returns the
  floor on HIP; write a separate paged path.
- Memory with a 512 MiB reserve: the paged pool plus the fixed window ring fits 16K fp16
  single-stream; 32K needs kv8 (the pool and ring halve), and so do several 8K streams.
- The page pool is sized for the whole configured context at load, so a paged run pays its full
  cache up front (dense grows on demand).
- Existing dev paths (`prune`, `qcap`, `kv_dump`, `kv_screen`, `tier`, `--kv-disk`, `--loop-cd`)
  assume dense rings and must be gated while paged.
- On Linux `F_NOCACHE` is zero; the disk tier is not actually uncached. Use `O_DIRECT`/`fadvise`
  for the paged disk cache.

## Acceptance

- `kld` against dense = 0 and max-abs = 0 at 1K/4K/8K, prefill and decode.
- IQ4 gate characters identical, default and strict.
- Decode and prefill A/B within noise.
- `paged_bytes()` matches the layout table; no dense full-attention ring is allocated.
- `hip/gemmtest/pagedtest.hip`: addressing, paged-vs-dense decode and prefill kernels (bit-identical),
  row-copy round trip, CS snapshot/restore, relocation/repair.

## Sources

- Dense KV layout, `kv_slot`, `reserve`, decode/prefill: [engine.rs](../src/engine.rs).
- Metal paged pool/page tables and paged attention: [batch.rs](../src/batch.rs),
  [batch.metal](../src/batch.metal).
- Zero-RoPE paste and master/diff sharing: [kv_share.rs](../src/kv_share.rs).
- Radix prefix table and WHT-KV4: [kv256k.rs](../src/kv256k.rs).
- Decode attention and prefill attention: [hip_attn.hip](../src/hip_attn.hip).
- K/V prep, conv state, post-conv: [kernels.hip](../src/kernels.hip).
- Session pipeline: [session.rs](../src/session.rs).
- Roadmap index and external links: [roadmap.md](roadmap.md).
