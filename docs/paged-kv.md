# Paged KV foundation -- design

Status: Phase 0 + 1 + 2 + 3a + 3a' + `--kv-host` VRAM hot-page cache merged as opt-in `INK_PAGED_KV=1`
(paged prefill, gigadecode, and wide speculative verification), with fp16, `--kv8`, hybrid `--kv4`
(WHT-KV4 full-attention + KV8 SWA), `--kv4-all`, Polarity-Flipped LS-KIVI-64 (`--kivi64`, `--swa-kivi64`),
and LS-KIVI-72 (`--kivi72`, `--swa-kivi72`) pages, Quest `--sparse-topk` paged sparse attention (with
in-place KIVI FP8-header scoring, `--kv-host` zero-sync GPU VRAM hot-page cache `k_hot_cache_plan`/`fill`/`inval`
+ `hot_resolve` across decode/packed prefill/wide verify, and cold-page disk skipping), and `--kv-disk`. The dense sliding-window
prefill ring is gone. The readers that take a page set (the prefill tile and the single decode) are in
[docs/shared-kv.md](shared-kv.md) §4.1.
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
- **Sliding-window slots are page-direct too**: a chunk's queries read their whole window plus the
  chunk's own keys in one attention dispatch, so the sliding-window pool holds `SWA_PAGES` +
  `chunk/32` pages per sequence. K/V prep writes those pages (`k_kvprep_paged_b` with
  `is_full = 0`) and attention reads them through the table (`k_attn_b_paged` with
  `window = EXT`). After a chunk, pages older than the decode window are retired
  (`PagedKv::retire_before`); `paged_finish_prefill` leaves exactly the window mapped. There is no
  dense ring and no dense->paged window copy in the prefill path.
- Page mapping for a chunk (`PagedKv::prepare_prefill`) happens before the chunk's kernels: every
  page of the chunk's read range, for both kinds (sliding-window from its first query's window
  start). Chunk boundaries are page-aligned except the last chunk of a prompt, whose first/last page
  may already exist. When the pool runs low, the engine waits for the queued chunks and retires
  everything older than this chunk's window before mapping. Entries are written to the device
  (parity 0) in the chunk's own command buffer.
- `Engine::paged_finish_prefill` (end of `Session::prefill`) writes every entry to both decode parity
  tables and retires the chunk's own sliding-window pages, leaving the decode window mapped.
  `Session::resume` stays rejected; a prefill after a paged decode reads the same pages, so
  multi-turn sessions work.
- Context is no longer capped at 8K: the dense full-attention ring that forced that is gone. The
  pool costs 32 KiB of full-attention cache per token plus a sliding-window pool of
  `SWA_PAGES + chunk/32` pages per sequence; `weight_budget` accounts for all of it before the
  weights are placed.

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

Per-page bytes per slot (`KV_BLK = 32` tokens, `NKV = 8` KV heads, `HD = 128`):

- `fp16`: 128 KiB/page/slot (256 B/row)
- `--kv8`: 64 KiB/page/slot (128 B/row)
- `--kv4` / `--kv4-all` (WHT-KV4): 34 KiB/page/slot (68 B/row: 64 B packed 4-bit + 4 B scale per row)
- `--kivi64` / `--swa-kivi64` (PF-KIVI-64): **32 KiB/page/slot** (4096 B = 64 cache lines per head, **64 B/row avg**):
  - **Polarity-flipped per kind:** SWA slots pack **K3/V4** (`1792 B K + 2304 B V = 4096 B`), while Full-attention slots pack **K4/V3** (`2304 B K + 1792 B V = 4096 B`), matching the opposite K/V sensitivity asymmetry of NoPE full attention vs relative-bias-anchored SWA.
  - Each 32-token half starts with a 256 B channel-wise FP8 header (`z[128]` E3M4 + `rng[128]` UFP8), followed by 3-bit bit-planed (`2b lo + 1b hi`, 1536 B) or 4-bit nibble-packed (2048 B) integers across the 32 tokens.
  - Because `32 KiB` is exact `4096 B` (`O_DIRECT`) and `64 B` cache-line aligned, there is no WHT-128 rotation, no per-token scale, and sealed KIVI full-attention pages carry their exact channel-wise FP8 `(z, rng)` bounds in-page:
    - When KIVI full pages live in VRAM (`--kivi64`/`--kivi72` + `--sparse-topk`, without `--kv-host`/`--kv-disk`), `k_score_pages_kivi` scores candidate pages directly from K's 256-byte FP8 header (**0 B** separate `PageQuestSum` VRAM, **0** `summarize_full_pages` GPU launches/syncs, exact FP8 bounds with zero int8 re-quantization).
    - When KIVI full pages live in pinned Host RAM (`--kv-host`) or on disk (`--kv-disk`), `--sparse-topk` keeps compact `PageQuestSum` summaries in VRAM (`k_summarize_full_kivi` / `k_score_pages_quest`) so page scoring runs in VRAM with zero PCIe/NVMe reads and only the selected `sink + top-K + recent` pages are fetched.
- `--kivi72` / `--swa-kivi72` (LS-KIVI-72): **36 KiB/page/slot** (4608 B = 72 cache lines per head, **72 B/row**): symmetric **K4/V4** (`2304 B + 2304 B`) using the same page-wise FP8 header and pure-integer decode path.
- **Active KIVI tail buffer:** each KIVI pool appends an active tail region (`[n_seqs][n_slots][2][NKV][40][128]` int8 kv8 rows) holding the current unsealed partial page (`0..31`) plus up to 8 speculative verify tokens (`32..39`). Completed 32-token pages seal on the GPU (`k_kivi_seal_tail` / `k_kivi_seal_prefill` / `k_kivi_seal_packed`); active tails travel across forks, snapshots, CPU offload, `.ikv`, `.inkd`, and SCR.

A page id spans every slot of its kind atomically. The conv seam is 3.66 MiB per sequence. All page arithmetic is 64-bit.

Page table per sequence: `full_pt: u32[ceil(max_ctx/32)]`, `swa_pt: u32[33]`. Double-buffer the
tables for the two decode steps in flight; never upload a table an in-flight kernel can read.

## Kernels

New in `src/hip_paged.hip` (included at the end of `src/hip_gemm.hip`; its build script entry is in
`build.rs`). Buffer slots follow the engine ABI: the K/V pointer is slot 3, the argument block slot 5,
and the page table is slot 8 for every paged kernel. `k_page_ingest`'s dense <-> page direction is a
test/restore primitive (dense ring or linear arena on slot 3, pool on slot 8, table on slot 9); the
prefill no longer uses it.

- `k_attn_paged_d` -- decode attention with page lookup; same split-K, softmax and load order as
  `k_attn_d`, so bit-identical. The split's page bases are staged in LDS once per split (a 64-bit
  element offset per page, including the block's group); a row is one LDS read, the K->V constant and
  `off * HD`. The fp16 row the `owns` branch writes is rounded exactly as `k_attn_d`'s codegen rounds
  it (exact product, one conversion); a plain f32 multiply followed by a half conversion double-rounds
  and differs by 1 ulp on a tie.
- `k_attn_b_paged` -- prefill attention over pages (`PagedBRow`, `at_page_row`), full-attention or
  sliding-window (`window = EXT`); its `at_stage` reads an int8 row through the page table in a
  `-DKV8` build.
- `k_kvprep_paged_b` -- K/V prep with page writes, both kinds (`is_full` selects the tau).
- `k_page_ingest` -- dense <-> page rows over a slot range (tests and restore).
  `k_kvcopy_paged` / `k_page_copy` / `k_pt_set` -- one-row
  relocation, page copy (COW, prefix pinning, disk paste) and one page-table entry. Raw byte copies
  for kv8 records; never re-quantize on copy.

Reuse: `k_attn_d`, `k_attn_b`, `k_kvprep_b`, `k_state_upd`, `k_postconv_b`, `k_loopcd_cs`,
`k_mv`/`k_moe_*`/`k_gemm*`. Do **not** port the Metal WMMA/`_sg`/`_h` kernels; shared prefix pages
are just pids in the same table, so the prefix/suffix cascade is unnecessary.

## Zero-copy pinned Host-RAM full KV (`--kv-host`, `--kv-host-mib`)

`--kv-host` (`INK_KV_HOST=1`) places the paged **full-attention** page pool (`p.full.buf`, including KIVI active tails) in zero-copy pinned Host RAM (`hipHostMalloc`, `Storage::Pinned`) while keeping the bounded sliding-window pool (`p.swa.buf`) in VRAM. Every paged prefill, decode, batched-decode, shared-prefix, verify, `.ikv`, snapshot, and CPU-offload kernel reads and writes the pinned buffer transparently over PCIe, producing bit-identical results to VRAM-resident runs.

- **Weight & pool budgeting:** `weight_budget_with_kv` excludes the host-resident full pool from VRAM so model weights stay GPU-resident even at long single-stream contexts (`-c 32768+`). In page-budgeted multi-stream modes (`batch-paged` / `serve-paged`), `--kv-host-mib N` (`INK_KV_HOST_MIB=N`, default `2048` MiB) sizes the Host-RAM full pool while the entire VRAM page budget is devoted to SWA pages (minus VRAM Quest summaries when `--sparse-topk` is active).
- **Composition with `--sparse-topk` & VRAM hot-page cache (`--kv-host-cache-pages`, `--sparse-prefetch-k`):** Pairing `--kv-host` with `--sparse-topk K` keeps compact `PageQuestSum` summaries (`16.5 KiB` per full page across 8 full slots) in VRAM so Quest scoring touches zero PCIe bytes, and automatically activates a zero-sync GPU-resident **VRAM hot-page cache** (`HostHotCache`, sized by `--kv-host-cache-pages N` / `INK_KV_HOST_CACHE=N`, `0` disables, default auto-sized per stream and capped to spare VRAM):
  - Sealed full-attention pages stay immutable in `p.full.buf` (Host RAM); a compact per-slot VRAM shadow (`hot_buf` + O(1) `pid_to_line` table) caches the hottest pages format-agnostically across all KV formats (`kivi64`, `kivi72`, `kv4`, `kv8`, `fp16`).
  - `k_hot_cache_plan` runs in 1 block (256 threads, zero CPU sync) after the fused batched `k_quest_score_select_b` (1 block per stream, zero global score buffer), deduplicating active pages across all streams in a batch, updating LRU timestamps, and queuing only misses for coalesced `uint4` Host→VRAM copy (`k_hot_cache_fill`). Attention kernels check `hot_resolve` per page (VRAM hit vs seamless Host-RAM fallback; bit-identical to uncached `--kv-host`).
  - With `--sparse-prefetch-k P` (`P > K`), `k_quest_score_select_b` emits the wide `top-K..P` prefetch pages alongside the active set, and `k_hot_cache_fill(publish_map=1)` copies prefetch misses on a dedicated non-blocking HIP stream (`pf_stream`, synchronized purely via GPU `HipEvent`s with zero host sync) overlapped with attention and the next 5 SWA + MoE layers.
  - Recycled/copied/reset physical `pid`s are automatically invalidated via `PageFreelist` hooks → `k_hot_cache_inval` (waiting on `pf_stream` GPU events first) so stale lines are impossible.
- **Accounting & exclusions:** `kv_bytes()` / `paged_bytes()` report VRAM bytes only (including VRAM Quest summaries and VRAM hot-cache when enabled); `kv_host_bytes()` reports pinned Host-RAM full-pool bytes. `--kv-host` composes with all KV formats (`fp16`, `--kv8`, `--kv4`, `--kivi64`, `--kivi72`), `serve-paged`/`batch-paged`, `DSpark`, `.qualia`, `.ikv`, `ChunkCache`, and `--cpu-offload`; it is mutually exclusive with `--kv-disk`.

## Disk tier (`--kv-disk` with `INK_PAGED_KV=1`)

`--kv-disk` on the dense rings keeps the newest positions in memory and streams the older keys from a
file (fp16 or `--kv8` records). The paged version tiers **full-attention pages**, the only K/V a
bounded window cannot rebuild (33 sliding-window pages stay resident); it works with fp16 and `--kv8`
pages and is bit-identical to a fully resident paged run. `src/pgdisk.rs` holds the policy as pure
functions (resident floor, cold boundary, staging rounds, file offsets), `src/engine.rs` the IO.

- **Resident pool.** The full-attention pool is swapped for one of `hold+2` pages (`hold` = half of the
  context's pages, at least 4) when the first decode step past `TIER_MIN` runs, and the pages that do
  not stay resident are written to the file. A page that stays resident is a raw byte copy per slot, so
  a kv8 page keeps its in-row scales. `tier_leave`/`tier_reset` put the whole history back into a
  full-size pool (a prefill attends through it in one dispatch), and the next decode tiers again.
- **Resident floor.** `res_page` is the oldest resident full-attention page; it advances to
  `max(prev, floor(pos/32 + 1 - hold))` (rounded *up* to a whole split's page count) and never past
  `(pos-32)/32`, so an in-flight step cannot read or write a page that just left. Every page at or
  above it is in the pool, every page below it is in the file — never both.
- **Cold boundary.** A step divides its keys into the same splits as a resident run (`split_kps`), at
  or above `res_page * 32`, rounded down to a split boundary. Splits below it are the *cold* part
  (`sp0 = b / kps`), the rest come from the pool; both dispatches write the same split partials, so
  the split combine sees the same numbers in the same order and the logits are identical.
- **Staging.** The cold pages of one slot are read into a two-half staging pool (a pinned host buffer,
  `2 * per_half` pages of one slot) and read through their own page table, one table per step parity;
  `k_attn_paged_d` runs over it unchanged (`n_pages` = the staging pool, `slot` = 0, `pt_wrap` = 0,
  `noown = 1`). Rounds are whole splits: the file read of one round is one contiguous read per slot
  because the file stores a slot's pages adjacently. A half is refilled only after the command buffer
  that last read it has completed (the step spans several command buffers, like the dense tier).
- **File.** `[slot][page]` page blocks of the full-attention kind at the whole context's page stride,
  so its offsets never depend on how many pages are resident; the file can never exceed
  `n_full_slots * ceil(max_ctx/32) * page_bytes` (128 MiB fp16 / 64 MiB kv8 at 4K).
- **pid reuse.** `PageFreelist` is first-in-first-out: a released pid goes to the back, so the page a
  step allocates at a page boundary is never the one released in the same step — with the two spare
  pids of the `hold+2` pool that is two page boundaries (64 steps) of margin, well past the two steps in
  flight. `pg_spill` also only writes pages whose rows are final (`done_page`).
- **Accounting.** `paged_bytes()` follows the pool that exists (it drops by
  `n_full * (ctx_pages - pool_pages) * page_bytes`), `kv_bytes()` adds the staging pool and the two cold
  tables, and `kv_disk_bytes(n)` is exactly the spilled pages. `tests/paged_disk_bitexact.rs` asserts all
  three against `pg_disk_layout()`.
- **Refused:** `--kv-disk` with more than one stream (including `step_batch`), and a context so
  short that `hold` cannot round its floor up to a split (that run stays fully resident and says so).
  `--loop-cd` works with both disk tiers (fp16 and `--kv8`).

SWA prefill runs page-direct: the table holds the window plus the chunk, so a chunk of `EXT` tokens
does not wrap before its early queries read their keys. The dense scratch path is gone.

## Correctness

- **NoPE**: K/V rows carry no position; relocation is a raw copy. A full-attention page can be
  reused at any logical position and in any order, and a table may be assembled from pages of
  different sources: only the 40 sliding-window slots (the window) and the 3-tap conv seam depend on
  order. Assert the GGUF `rope.dimension_count == 0` before enabling sharing.
- **Relative bias and tau** are recomputed from logical positions at attention time (`d = pos-key_pos`,
  tau on Q/R). Never cache prepared Q/R assuming a position.
- **SWA table**: the decode window keeps 33 pages of 32 tokens; a prefill chunk extends the table to
  `SWA_PAGES + chunk/32`. The visible window never aliases the page being written; decode retires
  `page - 33` at each page boundary.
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
  `Engine::paged_finish_prefill` syncs both parity tables after the prompt and retires the chunk's
  own sliding-window pages.
- Still gated while `INK_PAGED_KV` is set: `qcap` and `prune` (they also need the fp16 attention path,
  `hatt`, which the ROCm port does not build); the batched decode path (`step_batch`) while a disk
  tier is on (`--kv-disk` is single-stream). `Session::resume` is refused. `kv_dump`, `kv_screen` and snapshot/restore
  read every layout and record width: the dump and screen through `Engine::kv_rows_bytes`, and the
  snapshot's page tables and allocator travel in a meta blob (`src/kvsnap.rs`) beside the raw
  sliding-window pages.
- `--kv8` pages are the same layout with `kv_t` = int8 rows: the page buffers are sized with `kvb`
  (1), `k_attn_paged_d` reads the row's in-row scale exactly as `k_attn_d` does, and every ingest,
  relocation and page copy is a whole-record byte copy.
- `Engine::kv_bytes()` adds the paged pools and tables; `paged_bytes()` is the pool+table total.
- Page tables are one buffer per step parity (`PagedKv.tables`), holding every sequence's tables of
  both kinds at `[kind][seq][entry]`; `PageTable.off` is the sequence's stripe and `pt_stripe(kind)`
  returns `(base, stride)`. The single-stream path binds its stripe (`Enc::buf` offset), and the
  batched decode attention reaches stream `b`'s table as `base + b * stride` without a bind.
- Phase 3a, per-sequence state: `PagedKv.seqs` holds one `SeqSlot` (`n_pos`, `cs`, page tables) per
  stream; `Engine::load_with_opts(LoadOpts { max_ctx, kv8, streams })` sizes the CS pool, token rows
  and page tables for `streams` sequences (pools are the context's page count times `streams`; the
  page budget comes with the scheduler). `Engine::cs_off(seq, slot)`, `Session::with_stream`,
  `Engine::reset_stream` and the `*_on(seq, ...)` step/prefill/token entry points carry the stream;
  `load`/`load_with`, `step`, `encode_step`, `encode_prefill`, `set_tokens` and `token_at` stay the
  B=1 presets. Stream B=1 is byte-identical to the merged phase 2.
- Sliding-window prefill is page-direct (3a'), so the two pools are the only K/V storage: no dense
  ring is allocated in paged mode, `reserve` does not grow one, and the batch arena's window scratch
  is unused.
- `--loop-cd` runs on pages: the prefill contrast snapshots the chunk's last K/V row through the page
  table (`k_loopcd_kv_paged`, one entry per (slot, K|V), raw byte copies so a kv8 row moves whole) and
  the tail slots' conv state, and it needs both step-parity tables mapped before its tail runs
  (`encode_prefill_on` writes the second parity when the flag is set). The decode contrast needs no row
  backup: it runs before the real tail, which overwrites that page row.
- Result: dense and paged prefill logits are bit-identical at every chunk boundary at 1K/4K/8K
  (`INK_CHUNK` 256 and 1024), and every cached row matches (all positions of the full-attention slots,
  the final window of the sliding-window slots). Decode logits and all 48 slots' K/V rows are
  bit-identical at 1K/4K. Paged prefill and decode are within noise of dense.

## Tests

    cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../src -I ../../hip -o paged pagedtest.hip && LD_LIBRARY_PATH=/opt/rocm/lib ./paged
    hipcc -O3 -DKV8 --offload-arch=gfx1030 -I ../../src -I ../../hip -o paged_kv8 pagedtest.hip && ./paged_kv8

`pagedtest.hip` checks addressing, `k_attn_paged_d` against `k_attn_d` bit for bit (nkeys around
page and window boundaries, split counts 1..8, sliding-window and full tables up to 10K keys and the
table fallback, the written K/V row, the batched decode attention with two tokens of different split
counts), `k_kvprep_paged_b` and `k_attn_b_paged` against the dense
prefill kernels, dense->paged->dense row copy, one-row relocation, page copy and the CS
snapshot/restore. `src/paged.rs` has the allocator/table unit tests and `src/pgdisk.rs` the disk
tier's policy tests (`cargo test --lib 'paged::' 'pgdisk::'`); the latter simulate a streamed run and
check that a pid is never reused while a step could still read it, that the resident floor is a final
split boundary and that the file is bounded by the context.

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

`tests/paged_batch.rs` runs four sequences on one engine, each alone and then all four in one
batched decode dispatch, and compares every logit bit for bit.

`tests/paged_streams.rs` sizes one engine for two sequences, runs each prompt alone and then both
interleaved, and compares every logit bit for bit; it also asserts the two page tables share no page:

    INK_PAGED_KV=1 INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
      cargo test --release --test paged_streams -- --ignored --nocapture

`tests/paged_disk_bitexact.rs` is the disk tier's gate: the same prompt and teacher-forced tokens run
resident and with `--kv-disk`, comparing every logit of every step and the K/V rows of full-attention
slots that were spilled (read back out of the file), plus the three byte counts against the layout. It
covers a pool that starts out holding the whole prompt, a context where several pages are spilled and
a second prompt after a tiered decode (enter -> merge -> enter). `INK_KV8=1` runs the 8-bit pages,
`PAGED_DISK_FULL=1` adds the 2K case:

    INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
      cargo test --release --test paged_disk_bitexact -- --ignored --nocapture

`tests/dense_disk_bitexact.rs` is the same gate for the dense rings' tier (fp16 and `INK_KV8=1`), and
`tests/kvrec_kernel.rs` checks the host record codec (`src/kvrec.rs`) against rows a real prefill wrote:
an fp16 record round-trips through the `h16` conversion, a kv8 record's in-row scale covers its values,
its low-bit parity is the code and re-quantising with that code reproduces the stored integers.

`tests/devtools_kv.rs` runs `kv_dump` and `kv_screen` on the dense rings and on the page pool and
compares them bit for bit (the layout flag of the child processes), also asserting every dumped row
against `Engine::kv_rows_bytes`. `tests/paged_snapshot.rs` snapshots a 1100-token paged cache, reruns
the same 96 decode steps after three restores (one of them from a snapshot taken after a restore) and
compares every logit bit for bit; `INK_KV8=1` runs the 8-bit pages and `SNAP_STREAMS=2` adds two
streams' tables.

## Phases

1. **Phase 1** -- single-stream paged decode, bit-identical, opt-in. Merged.
2. **Phase 2** -- paged prefill; no ingest, no dense full-attention ring. Merged.
3. **Phase 3** -- multi-stream serving: separate paged batch/scheduler path. Phase 3a
   (per-sequence state) and 3a' (page-direct sliding-window prefill, no dense ring) are merged.
4. **Phase 4** -- SCR (suffix relocation + repair window), shared-KV swarms, prefix radix, on-disk
   exact paste, kv8 compression (done, opt-in) and WHT-KV4 (not started). The on-disk piece is done as
   the paged disk tier (a streaming cache, not yet a persisted one: the file is a temporary).

## Blockers / gotchas

- **`--kv8` and the disk tiers.** Both carry kv8 records, because a record move (dense tier) and a
  page move (paged tier) are whole-row byte copies. The K/V dev tools decode rows with
  `src/kvrec.rs`; `Session::resume` is width-agnostic because it trusts the in-process cache.
- `BatchEngine::try_new` asserts `eng.hgemm` (false on ROCm) and its `safe_mem_limit` returns the
  floor on HIP; write a separate paged path.
- Memory with a 512 MiB reserve: the pools fit 16K fp16 single-stream at the default chunk; 32K
  needs kv8 (the pools halve), and so do several 8K streams. The sliding-window pool grows with the
  prefill chunk (`SWA_PAGES + chunk/32` pages per sequence).
- The page pool is sized for the whole configured context at load, so a paged run pays its full
  cache up front (dense grows on demand).
- `prune`/`qcap` assume dense rings and the fp16 attention path; `kv_dump`, `kv_screen` and
  snapshot/restore cover both layouts and both record widths.
- On Linux `F_NOCACHE` is zero; neither disk tier is actually uncached. Use `O_DIRECT`/`fadvise` for
  the paged disk cache (its reads are per-slot page blocks, so they are aligned and direct-IO friendly).
- The paged disk tier's staging is one slot's pages, so the cold history of the eight full-attention
  slots is read eight times per step (the same volume as the dense tier's per-slot records). Reading all
  slots of a round into a wider staging buffer would cut the file reads but not the bytes.

## Acceptance

- `kld` against dense = 0 and max-abs = 0 at 1K/4K/8K, prefill and decode.
- IQ4 gate characters identical, default and strict.
- Decode and prefill A/B within noise.
- `paged_bytes()` matches the layout table; no dense K/V ring is allocated in paged mode.
- `--kv-disk` on the paged cache: logits and spilled K/V rows bit-identical to a resident run, fp16 and
  kv8; no page both resident and in the file; the file bounded by the context's page count.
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
