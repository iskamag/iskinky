# Paged KV foundation -- design

Status: design, not implemented. This is the first parallelism prerequisite: multi-stream serving,
shared-KV swarms, SCR suffix reuse and on-disk caches all need page tables and refcounted pages.
The current cache is two dense position-indexed rings (`kv_swa`, `kv_full`).

## First PR (Phase 0 + 1)

Opt-in `INK_PAGED_KV=1`, **single-stream paged decode**:

- new `src/paged.rs` allocator/page table with refcounts and COW;
- new `src/hip_paged.hip` with `k_attn_paged_d` and a dense->paged ingest copy;
- dense prefill stays untouched; ingest once after prefill, then shrink the dense cache;
- decode must be **bit-identical** (same K/V read order; only addressing changes);
- flag off is a no-op.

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

Per-page bytes are 128 KiB per slot in fp16; the full 48-slot token row is 192 KiB. The conv seam
is 3.66 MiB per sequence. All page arithmetic is 64-bit.

Page table per sequence: `full_pt: u32[ceil(max_ctx/32)]`, `swa_pt: u32[33]`. Double-buffer the
tables for the two decode steps in flight; never upload a table an in-flight kernel can read.

## Kernels

New in `src/hip_paged.hip`:

- `k_attn_paged_d` -- decode attention with page lookup; same split-K, softmax and load order as
  `k_attn_d`, so bit-identical.
- `k_attn_b_paged` -- prefill attention with page lookup (Phase 2).
- `k_kvprep_paged_b` -- full-slot K/V prep with page writes (Phase 2).
- `k_kvcopy_paged` / `k_page_ingest` / `k_page_copy` -- dense->paged ingest, COW, prefix pinning,
  disk paste. Raw byte copies for kv8/KV4 records; never re-quantize on copy.

Reuse: `k_attn_d`, `k_attn_b`, `k_kvprep_b`, `k_state_upd`, `k_postconv_b`, `k_loopcd_cs`,
`k_mv`/`k_moe_*`/`k_gemm*`. Do **not** port the Metal WMMA/`_sg`/`_h` kernels; shared prefix pages
are just pids in the same table, so the prefix/suffix cascade is unnecessary.

SWA prefill keeps the existing scratch path (a chunk >1024 would wrap the ring before early queries
read their keys) and copies only the final window into pages after each chunk.

## Correctness

- **NoPE**: K/V rows carry no position; relocation is a raw copy. Assert the GGUF
  `rope.dimension_count == 0` before enabling sharing.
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

## Phases

1. **Phase 1** -- single-stream paged decode, bit-identical, opt-in.
2. **Phase 2** -- paged prefill; remove the dense->paged ingest and the double allocation.
3. **Phase 3** -- multi-stream serving: separate paged batch/scheduler path. `BatchEngine` cannot
   be reused on ROCm (it asserts `hgemm` and its memory limit is wrong for HIP).
4. **Phase 4** -- SCR (suffix relocation + repair window), shared-KV swarms, prefix radix, on-disk
   exact paste, kv8/WHT-KV4 compression (quality-gated).

## Blockers / gotchas

- **`--kv8` is currently unsafe**: Rust sets `kvb=1`, but the `.so` is built without `-DKV8`, so
  kernels still write `h16` into half-sized buffers. Do not enable `--kv8` (or paged kv8) until a
  `-DKV8` build exists.
- `BatchEngine::try_new` asserts `eng.hgemm` (false on ROCm) and its `safe_mem_limit` returns the
  floor on HIP; write a separate paged path.
- Memory with a 512 MiB reserve: 16K fp16 single-stream fits; 32K is marginal; more streams need
  kv8/KV4. Phase 1 holds dense+paged during ingest, so cap it at 8K until Phase 2.
- Existing dev paths (`prune`, `qcap`, `kv_dump`, `kv_screen`, `tier`, `--kv-disk`, `--loop-cd`)
  assume dense rings and must be gated while paged.
- On Linux `F_NOCACHE` is zero; the disk tier is not actually uncached. Use `O_DIRECT`/`fadvise`
  for the paged disk cache.

## Acceptance

- `kld` against dense = 0 and max-abs = 0 at 1K/4K (8K if ingest memory is tight).
- IQ4 gate characters identical, default and strict.
- Decode A/B within noise; prefill unchanged in Phase 1.
- `paged_bytes()` matches the layout table; dense buffers shrink after ingest.
- `hip/gemmtest/pagedtest.hip`: addressing, paged-vs-dense attention (bit-identical), ingest/copy
  round trip, CS snapshot/restore, relocation/repair.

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
