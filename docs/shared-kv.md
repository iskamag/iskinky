# Shared K/V: one protocol

`src/serve/cache.rs` (`ChunkCache`, aliased `SharedKv`) is the one store; `src/shared_kv.rs` its
mount/lease API; `src/kv_native.rs` the request plan. Serving, `.ikv` and the swarm use it. Sections
say what is implemented; §12 lists what is not. Readers: `Engine::page_set` (§4.1) → prefill tile
`k_attn_b_tile_t` → single decode `k_attn_paged[_kv4]_d` / `..._sparse_d`.

Direction. A request is a placement of written tokens, pad runs, and mapped pages, never a message
history. `POST /v1/kv/serve` takes `steps` (`write`, `pad`, or `map`), optional stop policy (`eos`,
`stop_tokens`), and optional `publish_output`, and returns token IDs, `finish_reason`, action metrics,
and (when requested) a reusable `span_id`; text endpoints render into the same plan and are adapters,
not the source of identity. Publishing accepts `tokens` as well as `text`. In-process identity is the
live page set — two runs that write the same tokens into different pages are different entries, which
is a dedup false negative, never an aliasing bug. Persisted cartridges bind a model/configuration
fingerprint. Residency (VRAM, Host RAM, or `.ikv` on disk) and TTL are properties of one entry with
one refcount; a mismatch verifies or refuses.

The shared pool is the expert store. Attention over it is mixture-of-experts over memory: page
summaries are router logits, top-K is the gate, the listed page set is the dispatch, attention is the
combine (§9.1). A bus adds pages to the pool and table edges to readers; it is a naming convention,
not a transport and not an authority.

## 1. Law

- A stream is positions `[0, n_pos)` plus a page table `logical page -> pid` (`PagedKv.seqs[seq]`).
  Positions are the truth; an unmapped position holds nothing and is never read. No second page map.
- The page table is the per-stream candidate graph. A listed read selects the pages actually read
  from that graph; an unmapped page is neither masked nor skipped — the walker never reaches it.
- A page carries no position: `d = pos - page * KV_BLK`. Mapping a span is a table write, never a
  recompute or a relocation, beyond the sub-page suffix of a boundary page (§4).
- A row was produced by its own causal input; sharing reads exact K/V computed under another prefix.
  That approximation is deliberate: the engine does not verify causality, and what it owes the reader
  is that the page is attended (§8).
- NoPE, not position-blind: the 3-tap conv and `relb[|qpos - kpos|]` depend on distance, so positions
  are semantic and an edit re-addresses pages instead of renumbering them.

## 2. Objects

The store is content-addressed: key = the pages of a page-aligned K/V range (full-attention pid list +
lane), value = `{tokens, pages, seam, first_logits}`. `SharedKv::by_pages` returns the same entry for
the same live pages, so the id is a handle and the pages are the identity.

- A page with `refs > 1` is never written in place (COW), so while shared its pid *is* its content
  name. Same tokens computed into different pages are different entries: a false negative for dedup,
  never aliasing. The token vector is an index, not identity; there is no publication-chain id.
- A published span covers a page-aligned range whose pages are all mapped: a span has no unmapped
  page.
- The **seam** is the window tail (≤ `EXT` = 1024 tokens) plus the 3-tap conv state after the last
  token: what makes continuing cheap. Without one, the continuation is a bounded replay (§4).
- **`first_logits`** is the producer's next-token logits after the range. A plan that ends on the
  mount takes its first token from them; a seam without them still continues, but cannot sample.
  Only a whole-page entry hands its seam to a page-granular mount; an unaligned entry's seam ends
  past the last full page and is not pasted: a range of it never reaches the tail, so it replays
  and its `first_logits` are not a frontier's.
- Storage (VRAM, host, disk) is a **tier of the value**, not a kind of entry (§10); the allocator
  counts references.
- `.ikv` is the same value on disk: `{tokens, pages, seam}` + fingerprint, zero VRAM until a hit,
  slices snap inward, seam only for the tail slice, replay bounded by `nope_replay_start`. It does
  not persist `first_logits`, so a plan that ends on a cartridge mount has nothing to sample.

A **request plan** tiles `[0, len)` with `Write(tokens) | Pad(n) | Map{span, from_page, pages}`:
`Write` and `Pad` are computed by this request, `Map` is a refcount plus a table write. A plan starts
a stream; it does not edit one. A live stream's table may not map every page (after `forget`); that is
the table's property, and the reader is handed the mapped pages (§4.1).

**Padding.** A mount starts page-aligned; a position that is not one gets ≤ `KV_BLK - 1` pad tokens
(`tokenizer.ggml.padding_token_id`) via `Step::Pad(n)` / `Placement::pad_to_page()`. A pad is attended
like any other token and reported separately as `padded_tokens` alongside `prefilled_tokens` and
`mounted_pages`. `padding_token_id` is validated once at `Engine::load` time; there is no fallback.

## 3. Operations

```
Placement::append(tokens)                  -> plan'                                [implemented]
Placement::pad(n) / pad_to_page()          -> plan' (page-aligned pad run)         [implemented]
Placement::map(span, from_page, pages, n)  -> plan' (page-aligned end)             [implemented]
resolve_with_pad(plan, pad_tok)            -> mounts, written runs, padded_tokens  [implemented]
publish(producer, range)                   -> span {tokens, pages, seam, logits}   [implemented]
map(stream, span, at[, from_page, pages])  -> table write + refcount, no alloc; a
                                              range short of the tail also replays
                                              its last ≤ EXT tokens (§4)           [implemented]
kv_serve / kv_serve_ex(plan, opts)         -> ActiveSeq chunked prefill + decode   [implemented]
POST /v1/kv/serve                          -> the same plan, token IDs + span_id   [implemented]
forget(stream, at, remove)                 -> unmap whole pages, length unchanged  [implemented]
```

`serve` finishes a plan that ends on a mount by sampling that mount's `first_logits`.
`forget` is not a plan step: `unset(page)` + `release(pid)` + a device `INVALID`, frontier unchanged
(§7). Mounts end with `detach`, unused entries with `release`.

| mechanism | its plan |
|---|---|
| prefix cache hit | a mapped run at the stream's start |
| chunk stitching | a mapped run at an arbitrary offset |
| `.ikv` cartridge | the same run, tier = disk |
| peer context, swarm bus | produced by another stream's token range |
| next turn of a conversation | produced by this stream one turn ago |
| inserted span | a mapped run between two written runs, tail re-addressed |
| `Zero` / `Header` control | a span whose rows are synthetic (§6) |

## 4. Mounts, alignment, and what a row is

- Padding makes an insertion point never a hard boundary: ≤ `KV_BLK - 1` neutral tokens, no recompute.
- A mount is never refused for its provenance, and nothing downstream of one is recomputed.
- The real boundary is content-local: the 3-tap conv needs the two tokens before a row, so continuing
  after a mount requires the span's seam or a bounded replay (`warm0 = cur - 3`). A mount that does
  not reach the span's tail has no seam, so it replays: the range's last ≤ `EXT` tokens run through
  the prefill with the full-attention writes skipped (`skip_full_kv_write`), which leaves the mounted
  rows and writes the sliding window and conv state those tokens produce. At the frontier the replay
  continues the stream's conv state; inside the range there is none, so it starts cold (the seam is
  three taps deep). A range longer than a window leaves its head without rows, which is what the
  stream's `swa_min_kpos` then says (`r0`). Under the reader's own prefix the replay is a from-scratch
  prefill bit for bit; past a window it is the bounded replay of `.ikv` v2. A `Far` mount carries no
  window and replays nothing; a control span has no rows to replay and is refused mid-range.
- `.ikv` v2 is the proof: window pages with their logical pages, pasted at a rebased offset, seam
  carried, replay bounded — pages more than `EXT` behind the frontier are never read again.

### 4.1 Readers: a read is over a page set

One implementation per dtype, two compile-time instantiations, chosen **on the host** from the table:

```
Contiguous   every page of the range mapped, in order   (the identity list; the normal case)
Listed       an ascending list of the pages that exist  (--sparse-topk, or a range the context lacks)
```

- The list holds only pages that exist: no reader tests `INVALID`, carries a sparse flag or masks a
  key. A page `forget` unmapped is not part of the context any more and is never read or attended;
  it is not a gap to route around (§7).
- **Ascending is a canonicalization, not semantics.** A page carries no position; its label is the
  logical page the stream's table maps it to, and a position is `label * KV_BLK + off`. The list is a
  set of pages, and any visit order would give the same attention up to fp32 summation order. It is
  ascending because (a) the prefill tile's identity list then starts at the same key as the
  contiguous range, which is what makes those two instantiations bit-identical on the same rows —
  the differential the tests pin, (b) the tile can binary-search the window start, and (c) the
  decode's owning split is the last split, so no other split reads the token's own row from the
  table before it is written. The decode's listed index space is page-granular, so an unaligned
  window start (`first_pos % KV_BLK != 0`) can order the split sums differently from the contiguous
  read: same keys, last-bit differences.
- The mask, the window and the relative bias come from the pair `(query position, key label)`; the
  kernel's list index is only an iteration index.
- `Engine::page_set(seq, kind, lo, hi, slot, force) -> Option<(sel_off, n_pages)>` is the one builder:
  the mapped pages of a logical range into the list at `slot`; `None` means read it contiguous.
  `sel_off` is a page offset into the one pool (`slot * list_stride`). `kind` = 0 sliding window,
  1 full attention. `force` also lists a fully mapped **full-attention** range (`INK_PF_LISTED`, a
  differential): that list only grows at the end, so forcing it is safe across in-flight chunks; the
  sliding-window tile's listed read is covered by the harness instead.
  A Quest selection is the other builder and composes cleanly with `forget`: the host supplies dense
  mapped candidate keys and an ascending mapped-page list (`[sinks | cands | recent]`), so the Quest
  scorer and selector never index an unmapped page and carry no hole checks.
- Wired: the **prefill tile** (`k_attn_b_tile_t<QT, TH, RS, LISTED>`; `RS` = dense rings / fp16-KV8
  pool / WHT-KV4 pool, the same arithmetic, bit-identical on the same rows), the **single decode**
  (`k_attn_paged[_kv4]_d` contiguous, `..._sparse_d` listed), the **batched decode**
  (`k_attn_paged[_kv4]_b` contiguous, `..._listed_b` listed, plus `k_attn_paged[_kv4]_shared_b` +
  `k_attn_shared_combine_b` for full-attention shared-PID multi-query reads — SWA stays private local
  working memory and is never scraped for sharing), and **verify** (`k_attn_verify[_kv4]_gqa_multi`
  takes a set per span, or the batch kernel when it is the decode-identical geometry). The `--loop-cd`
  contrast runs the single decode inside the prefill's command buffer, so prefill and decode lists use
  different slots.
- Slots: prefill `2 * seq + kind`, decode `2 * streams + 2 * seq + kind`, then one per verify span
  (the real and the dual-tail early rows are separate host writes, so separate regions).

## 5. Accounting

```
demand.full = full-attention pages of the written runs
demand.swa  = max(prefill window peak, final SWA footprint − seam pages inside it)
```

A request is charged for the pages it writes, never for its length: `prompt.len()` is not a demand, a
mapped page costs a refcount and a table write, a page not in the set costs nothing. A seam supplies
its window pages; the rest of the final footprint is reserved even when the plan writes none. Metrics
describe what the request did — `prefilled_tokens`, `mounted_pages`, `padded_tokens`; "cached" is at
most a display derivation. A range short of the tail supplies no window, so the final footprint is
charged whole; the pages its replay writes are inside it, or inside the first written chunk's window
after the mount, which the prefill peak already counts. `mount_replayed_tokens` is what the replay
re-ran: neither prompt nor cached.

## 6. Identity, and the control lane

Real content is identified by its token span. A control span carries a token vector for layout and
accounting; its rows are synthetic:

- `Zero`: the span's own zero-filled pages, never another span's rows (not even through the window),
  or it measures content it claims to exclude.
- `Header`: the first full page real, the rest zero.

A content index must not return a control span for a real-token lookup. Writing a control span is
refused; mapping one is always fine.

## 7. Forget: a page-table edit

`forget(stream, at, remove)` unmaps the logical pages the range covers **entirely**, releases their
pids and writes `INVALID` to both device parities. The frontier does not move; every other page keeps
its position and rows: no padding, no re-addressing.

Those tokens are no longer attended, while everything computed after them keeps their influence — rows
are not rewritten. Pruning, not time travel. A table cannot address half a page, so forget is
page-granular. The next reader is handed the mapped pages (§4.1) and needs nothing else.

The same reader rule covers any other range the table does not map; today the only other source is
SCR's un-replayed window (below the frontier, SWA rows deliberately not rebuilt, `swa_min_kpos`).

## 8. Lifetime: one count

No owner, no permission check, one reference count: `refcount` = the publisher's lease (1 until
released) + every live mount. `release` drops the lease, `detach` drops a mount, whoever reaches zero
frees the pages. A context released while mounted stays usable and mountable until its last mount
ends. `attach` fails only for an unknown id. `expire` retires a lease past its deadline only while no
mount holds it: a ttl retires an abandoned context, it never cuts a reader off.

Implemented in `src/serve/cache.rs`; `tests/shared_kv.rs` covers lease-with-live-mount, double
release, the last detach freeing.

## 9. Attention visibility

With `--sparse-topk K` the full-attention read is a selected list: candidates
`[sink_pages, total_pages - recent_pages)`, the first `sink_pages` and last `recent_pages` kept
unscored, each candidate ranked by the exact Quest bound `Σ_d max(q_d·kmin_d, q_d·kmax_d)` from its
per-group key bounds (`PageQuestSum`, 264 B). Top-K ∪ sinks ∪ recent is `sel`.

A summary depends only on a page's stored keys, so it is a property of the **page**, not of the stream
that wrote it. The table is keyed by the page's stable identity: **pid** while pool-resident,
**logical page** in the single-stream disk tier (a spill releases pids).

- resident size `pool_pages x n_full_slots x NKV x 264 B`, independent of `max_ctx` and of the number
  of streams; the disk tier sizes it by one context. A `(stream, logical page)` key would size it by
  `streams x max_ctx/32 x ...` for a few hundred real pages.
- written when a page's rows are written: producing the page, not a per-reader index. `summarized_to`
  is only a sweep high-water.
- a mounted page arrives with its summary; no needle, no forced inclusion in `sel`.
- a COW copy, relocation, promotion or `.ikv` load produces rows and the summary with them; a share
  leaves it untouched.

Every page a reader's set names exists in the stream's context: `page_set` lists the pages the
context holds, and Quest scoring/selection runs over the dense mapped candidate list (so `forget` and
`--sparse-topk` compose cleanly without `INVALID` hole checks inside the GPU kernels). The dense
(`top_k == 0`) read and the sliding window are contiguous; `--sparse-topk` is listed. Visibility is
observed, not forced: the harness checks that a query matching a mounted page selects it; stats report
`sel_pages` / `total_pages`, `mounted_pages`, `prefilled_tokens`, `padded_tokens`.

### 9.1 Routed reads

Attention over the shared pool is MoE over memory:

| part | in this engine |
|---|---|
| expert | immutable K/V page in the pool |
| router | per-page Quest key bounds |
| gate | top-K ∪ sinks ∪ recent |
| dispatch | the listed page set built by `Engine::page_set` |
| combine | attention over the selected K/V |
| batching | streams grouped by the pages they dispatch to |

Top-K is read dispatch, not a quality approximation added to attention. A selected page supplies a
large block of rows; enough selected pages saturate the K/V read path. Dense attention reads pages
that contribute almost nothing; underselection leaves the read pipeline idle. The gate keeps the
read stream full with the highest-value pages. Shared pids make the same page an expert for many
streams at once; grouping streams by overlapping selections makes those reads coalesce.

Mapped, resident and selected are three separate states. Top-K selects reads; it grants no lifetime.
An unselected page can stay mapped, demote or be reclaimed. A resident page is still unread until a
stream maps it and top-K selects it. A mapped but unselected page is a candidate, not a cost paid
this step. In-flight reads pin what they read; everything else follows residency policy. Selection
controls fetch order and read pressure, not existence. Cold pages on disk are the spill case. Sink,
recent, trailing SWA and the conv seam are mandatory state, not droppable experts.

Dual top-K follows from the split. `--sparse-topk K` dispatches the narrow set to attention;
`--sparse-prefetch-k W` ranks the same candidates once and uses `K..W` as read-ahead hints. The hints
only warm the host file cache under `--kv-disk`; they never enter `sel` or change logits. Neither set
grants a lifetime. SpeCache
(<https://arxiv.org/abs/2503.16163>) is the closest prior work: speculative next-token top-K prefetch
from a low-bit GPU cache to full K/V on the host. Quest supplies the page scorer. The page-keyed,
two-width, tiered form is this design's contribution; speculative KV prefetch itself is not.

## 10. Residency and persistence

**Residency — VRAM ↔ Host ↔ Disk implemented.** Pages demote under pressure or explicit request; the
span id, lease, and indexes do not change.

| pressure | pages | next mount pays |
|---|---|---|
| none | VRAM (`CacheTier::Gpu`) | nothing |
| VRAM tight | host RAM (`CacheTier::Host`) | a promotion |
| host tight / cold | `.ikv` v2 spill file on disk (`CacheTier::Disk`) | a disk read + promotion |

Pressure costs latency, never a silent recompute. `GET /kv/{id}` and `GET /context` report residency
(`tier`, `bytes`, `has_seam`, `has_first_logits`), leases, and mounts; `GET /stats` reports host and
disk tier entry/byte counts. `POST /context/demote` accepts `"tier": "host"` (default) or `"disk"`
and moves an unmounted span under the same id; mounting promotes it in place back to VRAM (unlinking
the spill file on disk promotion). Spill files live under `INK_KV_SPILL_DIR` (or a per-process temp
directory) and are unlinked on release, eviction, and `ChunkCache` drop. Host entries evict by LRU
only while they hold no lease. A mounted span keeps its VRAM pages until the last mount detaches,
because its reader already maps those pids. Promotion recomputes Quest summaries via per-pid
generation tracking (`PageFreelist::gen`), so a tier change is invisible to selection.

**Persistence: identity, never residency.** Per snapshot:

```
{id, parent, tokens,                       # tokens, never text (tokenizer drift)
 fingerprint: weights + quantisation + qualia + rope + EXT,
 start: {bos_sink, pos0_valid},             # a sink changes the rows at position 0
 embd: [{pos, vectors}] | {pos, image_ref, encoder_fp},   # not derivable from tokens
 policy: {sampler, rng_state, thinking_budget, effort},   # a resumed mid-thinking turn
 ttl, lease, pages_hash}
```

Never persist page tables, pool geometry or kernel flags: derived and version-fragile (why `.ikv`
fingerprints its header). Restore is verify-or-refuse: re-derive from tokens, compare the page set
against `pages_hash`, mark the snapshot `rebuilt` or refuse.

## 11. What stays specific

- The text/chat (OpenAI) surface is an adapter that renders a prompt and builds a prefix plan, not a
  second shape in the engine. `POST /v1/kv/serve` is the same plan without the adapter; stops and
  sampling stay on the text adapter until they are named as policy in the plan itself.
- `POST /v1/kv/publish` is token-first: `tokens` are required, `embd` carries explicit per-position
  vectors (or `image_ref` resolved by the adapter), and `fingerprint.encoder` binds the producer.
  `CacheEntry.keys` is the content identity; a vision override changes keys, never the reader's
  logical token ids. `/context/publish` and chat/image input are adapters into it.
- `.ikv`'s position-0 convention (`bos_stripped`, `pos0_valid`, the sink page): position 0 genuinely
  changes the rows.
- The conv seam and the bounded replay are content-local (§4).
- Quantised row layouts (`--kv4`, `--kv8`, WHT summaries) are data layout, not a stream assumption.
- A published span is mapped; `n_sel ≤ 4096` is a selector limit, enforced where it bites.
- loop-cd and spec-decode are orthogonal; their state stays out of the plan arithmetic.

## 12. Not generalized yet

1. `swa_min_kpos` is a per-stream scalar for SCR's bounded replay, not a row of the page table; the
   prefill allocator still needs it.
2. The seam is captured per span, not per frontier policy (§4).
3. `forget` is an engine/scheduler operation (`Engine::forget`, `PagedBatchEngine::forget`) with no
   HTTP endpoint yet.
4. Persisted snapshot restore with `pages_hash` verify-or-refuse (§10) is specified, not implemented.

## 13. Validation

| suite | what it pins |
|---|---|
| `kv_native_stress` (CPU) | plan tiling; `demand` against an independent page-table replay across chunk sizes (the final-footprint transient, a seam-less mount and random page ranges of a span included); a mid-range mount is charged for the window it replays; unaligned mount refusal; control spans map without a token vector |
| `serve/http` (CPU) | a plan's `write`/`map` steps parse without text; non-numeric, out-of-range and ambiguous steps are refused |
| `shared_kv` | a mount maps the publisher's pages and allocates none; near maps the window, far does not; TTL frees only unattached; the lease survives a live mount; an edit's recomputed rows equal a from-scratch prefill; a mid-range mount replays its window (bit-exact against a from-scratch prefill under the same prefix, bounded with its floor raised past a window, `Far` replays nothing, a control is refused) |
| `shared_kv` (`demote_to_host_and_promote_on_mount`, `demote_to_disk_and_promote_on_mount`) | a private copy demotes VRAM→Host→Disk (`.ikv` v2) and VRAM→Disk, releasing VRAM/Host bytes while keeping its id, lease, and continuation; remount promotes in place with bit-identical logits, cleans up spill files, leaks zero pages, and populates real `KvStats` |
| `shared_kv_serve`, `swarm_core`, `kv_native` (GPU) | share ≡ copy byte-identical; translation invariance at `p0 = 64`; a 36-page near span maps 32 window pages; demand charges a mounted context's gap, not the prompt; a context mounts at a page-aligned offset and only the prompt's gaps are prefilled; a plan that ends on a mount samples its publisher's logits, and one ending on a range short of the tail is refused; a written page range between two shares; a plan serves a mid-range mount, after a written run too; `Step::Pad` (`pad_to_page`), `stop_tokens` / `finish_reason`, `publish_output` returning a mountable `span_id`, action metrics (`mounted_pages`, `prefilled_tokens`, `padded_tokens`), and `PagedBatchEngine::forget` on an active stream |
| `paged_core` | `prefill_page_set`: the identity list is bit-identical to the contiguous range (single and packed, fp16 and kv4), and after `forget` the pages stay unmapped, the continuation allocates only what it writes, every launch reads the set — with `--loop-cd` at its default. `prefill_bitexact`: dense ≡ paged logits *and* every cached row, chunked, contrast on both sides. `batch_page_set`: a batched step equals the single decode after `forget` (one stream listed, one contiguous), with `forget` + `--sparse-topk` composed bit-exactly, and with full-attention shared-PID batched decode (`k_attn_paged[_kv4]_shared_b` + `k_attn_shared_combine_b`) |
| `serve_e2e` | `production_stack`: `--sparse-topk` end to end, pid-keyed summaries and mapped-page geometry. `cpu_offload_promote`: a context-mounted stream demotes, keeps decoding on the CPU copy, detaches its mount, and promotes back without leaks |
| `harness paged` | the decode kernels' contiguous and listed instantiations vs their references (fp16/kv8, kv4, multi-span verify, the listed batch over two list offsets in fp16/KV8 and WHT-KV4); the prefill tile's entry points and row sources over the same rows, and a listed read of a partial page set vs a double-precision reference |

Not covered: the seam path only through `swarm_core`'s translation-invariance gate; cross-request
concurrency of `SharedKv`; any restore path; a mount served from a host/disk tier (demand counted,
promotion only through the `.ikv` suites).

`tools/kv_native_http_smoke.sh` (GPU): publish a span from token IDs, serve a
`write page → map page → write token` plan over HTTP, check the charged cached pages, and refuse an
unaligned map with a 400.
