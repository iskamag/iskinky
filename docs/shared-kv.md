# Shared K/V: one protocol

Status: `src/serve/cache.rs` (`ChunkCache`) is the one store: cache entries and published spans share
one entry map, one page key and one span index; `src/shared_kv.rs` is its mount/lease API (`SharedKv`
is an alias). Serving, `.ikv` and the swarm use it. The request plan is `src/kv_native.rs`. Each
section marks what is implemented and what is specified.

## 1. Law

A stream is a range of **positions** `[0, n_pos)` and a **page table** `logical page → pid`. In the
engine that is `PagedKv.seqs[seq]` and its frontier `n_pos`. The positions are the truth; the token
buffer holds the values at written positions, a map holds its span's, and an unmapped position holds
nothing and is never read. There is no second page map: a request plan says how a stream is produced,
and then it is consumed.

A page carries no position: the reader derives `d = pos - p` from the logical page, so mapping a
span anywhere is a table write — never a recompute and never a relocation, beyond the sub-page
suffix of a boundary page that a page table cannot address (§4).

A page's rows were produced by its own causal input. Sharing is an *approximation the protocol makes
deliberately*: a reader mounting another producer's span reads exact K/V for those tokens, computed
under a different prefix. The engine does not verify causality and must not forbid it (NoPE makes a
row relocatable, not history-independent). What the engine owes the reader is that the page is
**attended to** — see §9.

The model is NoPE but not position-blind: the 3-tap conv and the learned relative bias
`relb[|qpos - kpos|]` depend on distance. Positions are therefore semantic, which is why an edit
re-addresses pages and never renumbers them, and why a forgotten range leaves a gap in the page
table instead of closing up.

## 2. Objects

**The store is a content-addressed map.** Key: the pages of a page-aligned K/V range. Value: those
pages, plus an optional seam. Nothing about position is stored in an entry. Implemented as
`SharedKv::by_pages`: publishing the same live pages twice returns the same entry and adds no pages,
so identity is content and the id is a handle.

- The key is the full-attention pid list and the lane. A page with `refs > 1` is never written in
  place (a write copies on write), so while it is shared its bytes are immutable and its pid *is* its
  content name. Two streams that computed the same tokens into different pages are different entries —
  a false negative for dedup, never aliasing. The token vector is an index (prefix/span lookup), not
  identity, and there is no publication-chain id.
- The value is `{tokens, pages, seam}`: a span is published for a page-aligned, contiguous range
  whose pages are all mapped. A span is content; it has no unmapped pages.
- The seam is the sliding-window tail (at most `EXT` = 1024 tokens) and the 3-tap conv state after
  the last token. It is what makes continuing after a mount cheap; a span without one is continued
  with a bounded replay (§4).
- Storage (VRAM, host RAM, disk) is a **tier of the value**, not a kind of entry (§10). Several
  streams can map the same pages; the page allocator counts references.

`.ikv` is the mature form of this value and the lesson for every mount: a cartridge is
`{tokens, pages, seam}` with a fingerprint header, it mounts with zero VRAM until a hit, its
page-aligned slices snap inward and keep the seam only for the slice that reaches the tail, and it
bounds the replay with `nope_replay_start`. The in-memory span is the same value on another tier, and
a mount consumes it the same way whatever put it there.

**The request plan** is a flat sequence of three steps:

```
plan = [ Write(tokens) | Map { span, from_page, pages } ]
```

`Write` is computed by this request; `Map` is a refcount plus a table write. The plan is dense: its
steps tile `[0, len)`. A request starts a stream; it does not edit one. A live stream may have
unmapped pages (after `forget`); that is a property of its page table, not of a plan, and the reader
is given the set of mapped pages (§4.1).

**Padding.** A mount starts on a page boundary because the page table addresses pages, not tokens. A
stream position that is not a page boundary is normalised with the model's own pad token
(`tokenizer.ggml.padding_token_id`; the same token `swarm::aligned` already uses), at most
`KV_BLK - 1` of them per edit. A pad is a `Write`: real tokens in the stream, attended like any
other, reported separately as `padded_tokens`. The token id is part of the model contract and is
checked once at load — the engine has no padding fallback.

## 3. Operations

```
Placement::append(tokens)                  -> plan'                                [implemented]
Placement::map(span, from_page, pages, n)  -> plan' (page-aligned end)               [implemented]
resolve(plan)                              -> mounts, written runs                  [implemented]
publish(producer, range)                   -> span {tokens, pages, seam}            [implemented]
map(stream, span, at)                      -> table write + refcount, no alloc      [implemented]
serve(plan, max_new)                       -> mount + fill gaps + decode            [implemented]
forget(stream, at, remove)                 -> unmap whole pages, length unchanged   [implemented]
```

`forget` is not a plan step and not a second state: a live stream forgets by
`unset(page) + release(pid)` and a device `INVALID`, and the frontier does not move. The next reader
is handed the set of mapped pages (§4.1), so the unmapped range is simply absent. Mounts end with
`detach`, unused entries with `release`.

| mechanism | its plan |
|---|---|
| prefix cache hit | a mapped run at the stream's start |
| chunk stitching | a mapped run at an arbitrary offset |
| `.ikv` cartridge | the same run, tier = disk |
| peer context, swarm bus | produced by another stream's token range |
| next turn of a conversation | produced by this stream one turn ago |
| inserted span | a mapped run between two written runs, tail re-addressed |
| `Zero` / `Header` control | a span whose rows are synthetic (§6) |
| forgotten range of a live stream | absent from the reader's page set |

## 4. Mounts, alignment, and what a row is

A mount is page-aligned because the page table is page-granular; padding (§2) removes that constraint
from the caller's point of view, so an insertion point is never a hard boundary. It costs at most
`KV_BLK - 1` neutral tokens and no recompute.

A mount is never refused for its provenance, and nothing downstream of a mount is recomputed. The
boundary that *is* real is local to the span: the 3-tap conv depends on the two tokens before a row,
so continuing after a mount needs the span's seam or a bounded replay (`warm0 = cur - 3`). Both are
content-local, not stream-order assumptions. A mount that does not reach the span's tail has no seam
and must be continued with the replay.

`.ikv` v2 is the proof: it stores window pages with their logical pages, pastes them at a rebased
offset, carries the seam, and bounds the replay with `nope_replay_start` — pages more than `EXT`
behind the frontier are never read again.

### 4.1 Readers: a read is over a page set

Every paged attention reader — the prefill tile, the single-token decode, the batched decode and
verify — reads a **page set**, not a position range:

```
PageSet = Contiguous { first_page, pages }   // every page mapped, in order
        | Listed { pages: &[u32] }           // an arbitrary ascending set of mapped pages
```

`Contiguous` is the identity list. It exists as a compile-time instantiation of the same reader, not
as a second implementation: it is the normal case (a fully mapped range, any prefill without a
forget, the sliding window). `Listed` is the general form. **The list contains only mapped pages**,
so no reader ever sees an `INVALID` entry, and no reader has an `is_sparse` flag or a per-key mask.

The key's *position* is still `page * KV_BLK + off`: the causal mask and the relative bias are
computed from positions, so a listed read preserves them. Only the iteration order changes (list
index instead of position).

The two callers of `Listed` are the same thing:

- `--sparse-topk` builds it from Quest scores (`sinks ∪ top-K ∪ recent`);
- a stream with unmapped pages builds it from the mapped pages of the range.

When the list would be every page in order, the reader is `Contiguous`; that is the only
specialisation, and it is chosen on the host from the page table, never inside a kernel.

## 5. Accounting

A request is charged for the pages it writes, never for its length:

```
demand = Σ written pages (gap runs + padding)     + the transient prefill peak
```

`prompt.len()` is not a demand. A mapped page costs a refcount and a table write; a page absent from
the set costs nothing. Metrics describe what the request did, not how much of its prompt was "cached":
`prefilled_tokens`, `mounted_pages`, `padded_tokens`; "cached" is at most a derivation for display.

## 6. Identity, and the control lane

Real content is identified by its token span. A control span carries a token vector for layout and
accounting, and its rows are synthetic:

- `Zero`: the span's own zero-filled pages. It must not map another span's rows, including through
  the window, or the control measures content it claims to exclude.
- `Header`: the first full page real, the rest zero.

A content index must not return a control span for a real-token lookup. A control span has no tokens
to write, so a plan step that would have to *write* one is refused; mapping it is always fine.

## 7. Forget: a page-table edit

`forget(stream, at, remove)` unmaps the logical pages the range covers **entirely**, releases their
pids, and writes `INVALID` to both device parities. The frontier `n_pos` does not move, and every
other page keeps its position and its rows. There is no padding and no re-addressing.

An unmapped page is the residual of an edit under a fixed frontier, not a state that anyone models.
Its honest meaning: those tokens are no longer attended, while everything computed after them keeps
their influence — rows are not rewritten. That is pruning, not time travel. A page table cannot
address half a page, so forget is page-granular.

The same reader rule covers any other range the table does not map; today the only other source is
SCR's un-replayed window, which is a range below the frontier whose SWA rows were deliberately not
rebuilt (`swa_min_kpos`, §12).

## 8. Lifetime: one count

There is no owner and no permission check; there is a reference count.

`refcount` = the publisher's lease (1 until released) + every live mount. `release` drops the lease,
`detach` drops a mount, and whoever reaches zero frees the pages. A context released while mounted
stays usable and mountable until its last mount ends. `attach` fails only for an unknown id, so there
is no close/release race to handle. `expire` retires a lease past its deadline only while no mount
holds it: a ttl retires an abandoned context, it never cuts a reader off.

Implemented in `src/serve/cache.rs`; `tests/shared_kv.rs` covers lease-with-live-mount, double
release, and the last detach freeing.

## 9. Attention visibility

With `--sparse-topk K` the full-attention read is not `[0, pos]`; it is a selected page list. Candidate
pages are `[sink_pages, total_pages - recent_pages)`, the first `sink_pages` and the last `recent_pages`
are kept unscored, and each candidate is ranked by the exact Quest bound
`Σ_d max(q_d·kmin_d, q_d·kmax_d)` built from that page's per-group key bounds (`PageQuestSum`, 264 B).
Top-K ∪ sinks ∪ recent is `sel`; attention reads exactly those pages.

Because the model is NoPE, a Quest summary depends only on the page's stored keys. It is therefore a
property of the **page**, not of the stream that wrote it. The table is keyed by the page's stable
identity: **pid** while the page is pool-resident, **logical page** in the single-stream disk tier,
where a spill releases pids.

- resident size is `pool_pages x n_full_slots x NKV x 264 B`, independent of `max_ctx` and of the
  number of streams; the disk tier sizes it by one context (`max_ctx/32`). Keying it by
  `(stream, logical page)` costs `streams x max_ctx/32 x n_full_slots x NKV x 264 B` for a table
  that describes a few hundred real pages;
- it is written when a **page**'s rows are written, so it is part of producing the page rather than a
  per-reader derived index. A stream's `summarized_to` is only a high-water mark for a sweep, not the
  table's identity;
- a mounted page needs nothing — it arrives with its summary. There is no needle and no forced
  inclusion in `sel`;
- a COW copy, a relocation, a promotion from host/disk or a `.ikv` load produces rows, and the
  summary is produced with them; a share leaves it untouched.

Every page in a reader's set is mapped (§4.1), so the scorer never indexes an absent page and the
selector never emits one. The dense (`top_k == 0`) read, the sliding-window read, the batched read
and verify are the contiguous instantiation; `--sparse-topk` and any non-contiguous set are the
listed instantiation. No reader tests an entry for `INVALID`.

Visibility is observed, not forced: the harness checks that a query matching a mounted page selects
it, and the stats report `sel_pages` / `total_pages`, `mounted_pages`, `prefilled_tokens`,
`padded_tokens`, and the cold-tier counters that already exist.

## 10. Residency and persistence

**Residency (tier) — specified, not implemented.** Under pool pressure the pages demote and the lease
does not change:

| pressure | pages | next mount pays |
|---|---|---|
| none | VRAM | 0 |
| VRAM tight | host RAM (`CacheTier::Host`) | ~1-2 ms promotion |
| host tight | `.ikv` chunk on disk | disk read |

The failure mode of pressure is latency, never silent recompute. `GET /kv/{id}` reports residency,
leases and mounts, so a harness sees pressure without inferring it from latency. Today `SharedKv`
pins; the `ChunkCache` already holds host/disk tiers. Promotion recomputes the Quest summaries with
the rows, so a tier change is invisible to selection.

**Persistence: identity, never residency.** Persist, per snapshot:

```
{id, parent, tokens,                       # tokens, never text (tokenizer drift)
 fingerprint: weights + quantisation + qualia + rope + EXT,
 start: {bos_sink, pos0_valid},             # a sink changes the rows at position 0
 embd: [{pos, vectors}] | {pos, image_ref, encoder_fp},   # not derivable from tokens
 policy: {sampler, rng_state, thinking_budget, effort},   # a resumed mid-thinking turn
 ttl, lease, pages_hash}
```

Never persist page tables, pool geometry or kernel flags: they are derived and version-fragile. That
is why `.ikv` fingerprints its header. Restoration is verify-or-refuse, never best effort: re-derive
from tokens, compare the derived page set against `pages_hash`, and mark the snapshot `rebuilt` or
refuse if they differ.

## 11. What stays specific

- **The text/chat (OpenAI) surface is a special case of the contract**, not a second shape in the
  engine: an adapter that renders a prompt and builds a prefix plan. The engine keeps no
  prefix-shaped branch for it.
- **`.ikv`'s position-0 convention** (`bos_stripped`, `pos0_valid`, the sink page): position 0
  genuinely changes the rows. Not an assumption to erase.
- **The conv seam and the 4-token replay** are content-local mechanisms (§4).
- **Quantised row layouts** (`--kv4`, `--kv8`, WHT-rotated summaries) are data layout, not a stream
  assumption.
- **A published span is mapped**: a range with an unmapped page is not content.
- **`n_sel ≤ 4096`** in the selector kernel is an implementation limit, enforced where it bites.
- **loop-cd and spec-decode** are orthogonal features; their state stays out of the plan arithmetic.

## 12. What is not generalized yet

1. The request surface still renders prompts and builds prefix plans; a placement-shaped request
   (a mounted context at an offset) is in-process only.
2. `swa_min_kpos` is still a per-stream scalar for SCR's bounded replay (a build-window floor with an
   allocation rule), not a row of the page table; the prefill allocator still needs it.
3. The seam is captured per span, not per frontier policy (§4).
4. `forget` is an engine operation with no endpoint.
5. The *batched* decode and verify do not take their stream's mapped set yet (they gate on `any_sparse`
   and build a set from Quest scores); the single decode and `--loop-cd`'s contrast do (§4.1).
6. Residency demotion (§10) is specified, not implemented.

## 13. Validation

`tests/kv_native_stress.rs` (CPU, no GPU): a random plan of writes and mounts tiles `[0, len)`
exactly; `demand` equals an independent page-table replay across chunk sizes; an unaligned mount is
refused; a control span maps but has no token vector; large counts do not overflow; a mount
supplies exactly the `EXT`-token window.

`tests/shared_kv.rs`: a mount maps the publisher's pages and allocates none; the mapped page id
equals the publisher's; near maps the window, far does not; a `Zero` span owns no real row; TTL frees
only unattached spans. `mount_and_lifecycle` covers the lease. `edit_a_context_and_keep_the_survivors`
edits a 1408-token context and compares every recomputed row against a from-scratch prefill, then
checks the pool returns to baseline. `mid_prompt_mount_is_an_injection_not_a_recompute` prints how far
a mid-prompt span moves the distribution — the approximation of §1, measured.

`tests/shared_kv_serve.rs` (GPU): a context mounted and a prompt prefilled; two contexts on one turn;
live full pages unchanged. Second turn of a session: the whole context and transcript are mounted and
only the new question is computed.

`tests/swarm_core.rs` (GPU): `share ≡ copy` byte-identical over 200058 logits; translation invariance
at `p0 = 64` without a manual conv-state restore; a 36-page near span maps 32 window pages.

`tests/kv_native.rs` (GPU, paged): demand charges a mounted context's gap, not the prompt; a published
span is found by its own token prefix in the same store; serving a mounted context plus a written
prompt; a written page range between two shares served from the page table.

`tests/serve_e2e/production_stack.rs` runs `--sparse-topk`, which is the end-to-end check that the
pid-keyed summaries and the mapped-page geometry are what serving uses.

`tests/paged_core/prefill_page_set.rs` (GPU, paged): the prefill reads the identity page list through
the listed instantiation, single-stream and packed, and it is bit-identical to the contiguous range
(fp16 and kv4 rows); after `forget` the two forgotten pages stay unmapped in both kinds, the
continuation allocates only the pages it writes, and every attention launch of the chunk reads the
stream's page set. It runs with `--loop-cd` at its default, so the contrast that finishes each chunk
through the decode reader reads a page set too.

`tools/inkdev.sh harness paged` compares the contiguous and listed instantiations of the decode
kernels against their references (fp16/kv8, kv4, multi-span verify), and the prefill tile's entry
points and row sources over the same rows (QT8/QT16, packed/single, dense/paged, kv4) plus a listed
read of a partial page set against a double-precision reference.

Not covered: the seam path is only exercised through the swarm's translation-invariance gate;
cross-request concurrency of `SharedKv`; any restore path; and a placement whose mount is served from
a Host/disk tier (the demand is counted, the promotion path is exercised only by the `.ikv` serving
suites).
