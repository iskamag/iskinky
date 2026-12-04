# Shared K/V: one protocol

Status: `src/serve/cache.rs` (`ChunkCache`) is the one store: cache entries and published spans share
one entry map, one page key and one span index; `src/shared_kv.rs` is its mount/lease API (`SharedKv`
is an alias). Serving, `.ikv` and the swarm use it. Demotion of a *leased* span and persistence are
specified here, not implemented — §3 marks each operation, §10 lists the rest.

## 1. Law

A stream computes exactly the range of its token sequence that nothing can supply. Everything else
is mapped.

Prefix reuse, chunk stitching, `.ikv` cartridges, peer contexts, swarms and "continue where I left
off" are instances of this law. They differ in who can supply a range and where the pages were
produced. They do not differ in how a stream consumes them.

## 2. Objects

**The store is a content-addressed map.** Key: the pages of a page-aligned K/V range. Value: those
pages, plus an optional seam. Nothing about position is stored in an entry. Implemented as
`SharedKv::by_pages`: publishing the same live pages twice returns the same entry and adds no pages,
so identity is content and the id is a handle.

- The key is the full-attention pid list. A page with `refs > 1` is never written in place (a write
  copies on write), so while it is shared its bytes are immutable and its pid *is* its content name.
  Two streams that computed the same tokens into different pages are different entries — a false
  negative for dedup, never aliasing. The token vector is an index (prefix/span lookup), not identity,
  and there is no publication-chain id: a "lineage" would name how an entry was produced, not what it
  contains.
- A reader can also carry the **context digest** (the causal input that produced the pages) as a
  lookup hint: equal to its own prefix means it would have computed exactly these pages. A different
  context mounting the same pages is not an approximation — it reads exact K/V from another producer,
  which is what the swarm does.
- The value is pages plus, optionally, a **seam**: the sliding-window tail (at most `EXT` = 1024
  tokens) and the 3-tap conv state after the last token. Storage (VRAM, host RAM, disk) is a tier of
  the value, not a kind of entry. Several streams can map the same pages; the page allocator counts
  references.

**Mount.** An edge `(key, at, gain)` held by whoever assembles a stream: at is a page-aligned position
in that stream. A mount is a reference count, not a stored property of the entry.

A stream is therefore a list of mounts followed by its own tokens, not necessarily contiguous.

## 3. Operations

```
resolve(stream_tokens)      -> spans it can map, and the gaps it must compute
mount(stream, span, at)     -> page-table write + refcount; zero pages allocated   [implemented]
publish(stream, range)      -> a span; pages pinned or copied, outlive the stream   [implemented]
edit(ctx, at, remove, insert) -> a new span; survivors reused, the rest recomputed  [implemented]
splice(ctx, at, parts)      -> the general form of `edit` (inline tokens or spans)  [spec]
```

Forgetting is not an operation on the map: a mount ends with `detach`, an unused entry with
`release`, and a range is forgotten by not mounting it. Nothing shifts, because positions are not
stored.

`resolve` has one answer per existing mechanism:

| mechanism | its span |
|---|---|
| prefix cache hit | starts at 0, reaches an entry's end, carries a seam |
| chunk stitching | several spans at arbitrary offsets; a span whose prefix differs from the prompt's is an *injection* and is refused unless `INK_SPAN_INJECT` is set |
| `.ikv` cartridge | tier is disk |
| peer context, swarm bus | produced by a different stream's token range |
| next turn of a conversation | produced by this stream one turn ago |
| `Zero` / `Header` control | rows are synthetic (see §6) |

## 4. The attach rule

A span contains no position, so a mount can go anywhere page-aligned:

| part | why it is position-free | cost of a mount |
|---|---|---|
| full pages | NoPE: the reader derives `d = pos - p` from the logical page | refcount + table write |
| window tail | the rows are position-free; only the table mapping is rebased (`dst_p0 + k`) | ≤ `SWA_PAGES-1` entries |
| conv seam | a 2-token dependency, so it can be replayed instead of carried (`warm0 = cur-3`) | 4-token replay, or one `CS_SEQ * 4` write |

`.ikv` v2 is the proof for the first two: it stores window pages with their logical pages, pastes them
at a rebased offset, and bounds the replay with `nope_replay_start` — pages more than `EXT` behind the
frontier are never read again. The same file is the proof for the third: it either carries the seam or
replays the warm-up.

Therefore a span is **fully visible at any page-aligned offset**, and the 3.66 MiB seam snapshot is a
policy choice, not a requirement. It pays off only when the same span is mounted at a frontier
repeatedly; otherwise a 4-token replay is cheaper.

The reader must not write inside a mounted range. Mounts are page-aligned and below the reader's own
tokens, so write-on-copy (`k_page_copy` on a shared tail page) can only touch the reader's own page.

## 5. Accounting law

A request is charged for its gaps, not for its length:

```
demand = Σ gap_pages           (sliding-window and full-attention counted separately)
```

`prompt.len()` is not a demand. Any admission path that uses it charges the request for pages it will
map. Such a path will either reject requests that fit, or evict cache entries to make room for pages
that are never allocated.

## 6. Identity, and the control lane

Real content is identified by its token span. A control span carries a token vector for layout and
accounting, and its rows are synthetic:

- `Zero`: the span's own zero-filled pages. It must not map another span's rows, including through
  the window, or the control measures content it claims to exclude.
- `Header`: the first full page real, the rest zero.

A content index must therefore not return a control span for a token lookup: keep it out of the
index, or key it `(tokens, lane)` with `lane ∈ {real, zero, header}`.

## 7. Splice: the one primitive

```
splice(base, at, parts) -> snapshot'        part = Inline{tokens} | Span{id, gain}
```

`Inline` is computed, `Span` is mapped. Everything else is sugar:

```
append(s, toks)          = splice(s, len(s), [Inline toks])
insert span b into a @p  = splice(a, p, [Span b])
"edit token p"           = splice(s, p, [Inline new])
```

`delete` does not exist as an operation: an edit truncates at `at`, because the rows after it were
computed from the token that changed. Keeping a suffix across an edit is an O(tail) operation and the
API must not pretend otherwise.

An edit is page-granular: the page containing `at` is copied on write and the new parts are computed.
Content addressing makes a converging edit free.

`splice` is page-addressed, so it refuses an edit the page table cannot express, atomically (the
placement is unchanged): a mount may not be cut or landed off a page boundary, and a mount after the
edit is only re-addressed when the net length change is a whole number of pages. A refusal is not a
statement that the edit is impossible — it is the point where the engine stops describing the result
as a page table and does SCR (a materialized repair) instead. Whether a *shifted* mount's rows are
exact depends on its causal prefix, which is the store's injection check, not `splice`'s.

## 8. Lifetime: one count

There is no owner and no permission check; there is a reference count.

`refcount` = the publisher's lease (1 until released) + every live mount. `release` drops the lease,
`detach` drops a mount, and whoever reaches zero frees the pages. A context released while mounted
stays usable and mountable until its last mount ends. `attach` fails only for an unknown id, so there
is no close/release race to handle. `expire` retires a lease past its deadline only while no mount
holds it: a ttl retires an abandoned context, it never cuts a reader off.

Implemented in `src/shared_kv.rs`; `tests/shared_kv.rs` covers lease-with-live-mount, double release,
and the last detach freeing.

**Residency (tier) — specified, not implemented.** Under pool pressure the pages should demote and
the lease stay unchanged:

| pressure | pages | next mount pays |
|---|---|---|
| none | VRAM | 0 |
| VRAM tight | host RAM (`CacheTier::Host`) | ~1-2 ms promotion |
| host tight | `.ikv` chunk on disk | disk read |

The failure mode of pressure must be latency, never silent recompute, and `GET /kv/{id}` must report
residency, leases and mounts so a harness can see pressure without inferring it from latency. Today
`SharedKv` pins; there is no demotion path for a context, only the `ChunkCache` holds host/disk tiers.

Implicit pins alone are not enough: the base prompt would compete with every other tenant for VRAM and
"a turn costs only the delta" would become load-dependent. Fully pinned leases are not enough either:
one client starves the pool. Demote first, refuse only when host and disk are exhausted.

## 9. Persistence: identity, never residency

Persist, per snapshot:

```
{id, parent, tokens,                       # tokens, never text (tokenizer drift)
 fingerprint: weights + quantisation + qualia + rope + EXT,
 start: {bos_sink, pos0_valid},             # a sink changes the rows at position 0
 embd: [{pos, vectors}] | {pos, image_ref, encoder_fp},   # not derivable from tokens
 policy: {sampler, rng_state, thinking_budget, effort},   # a resumed mid-thinking turn
 ttl, lease, pages_hash}
```

Never persist page tables, pool geometry or kernel flags: they are derived and version-fragile. That
is why `.ikv` fingerprints its header.

Restoration is **verify or refuse**, never best effort:

1. re-derive from tokens,
2. compare the derived page set against `pages_hash`,
3. equal -> exact; different -> mark the snapshot `rebuilt`, or refuse.

A restore costs one prefill of the whole sequence, because full-attention rows depend on the whole
prefix. That is the price of not persisting pages; bit-exact resume is a level you buy by persisting
them (`.ikv` per snapshot, or a resident lease).

Restore can fail. It must not fail silently: changed fingerprint (weights, quantisation, qualia), a
different start-of-stream convention, a non-token input (vision), a sequence longer than the new
`max_ctx` (refuse, never truncate), or a torn log record.

## 10. What is not generalized yet

1. Placements reach the serving path (`KvNative::kv_serve` walks the page table, mounting spans and
   writing gaps at arbitrary offsets), but the HTTP/OpenAI surface still takes a prompt; the
   KV-native request shape is in-process only.
2. One store: `ChunkCache` keys by pages (`by_pages` over the full-attention pid list + lane) and
   indexes by tokens (`head`/`anchor`/`exact`), so the same map answers both "is this the same
   content" and "which span is a prefix of this prompt". `SharedKv` is an alias with the mount/lease
   API.
3. The seam is captured per span, not per frontier policy (see §4).
4. `splice`/`unplace` do not exist as endpoints. Context edits exist at two levels: `SharedKv::edit`
   produces a new context from an edited one (measured: 1280/1408 tokens reused, recomputed rows
   equal to a from-scratch prefill), and serving serves an edit inside one request via SCR
   (`INK_SCR=1`). Neither keeps a placement list, so a context cannot hold *holes*; and there is no
   HTTP surface for either yet.

## 11. Validation

What the GPU suites actually exercise. Anything not listed here is unverified.

`tests/shared_kv.rs`: a mount maps the publisher's pages and allocates none; the mapped page id
equals the publisher's; near maps the window, far does not; a `Zero` span owns no real row; TTL frees
only unattached spans. `mount_and_lifecycle` covers the lease: release with a live mount succeeds,
the mount still attaches, and the last detach frees. `edit_a_context_and_keep_the_survivors` edits a
1408-token context and compares every recomputed row against a from-scratch prefill, then checks the
pool returns to baseline. `mid_prompt_mount_is_an_injection_not_a_recompute` prints how far a
mid-prompt span moves the distribution from the same tokens computed in place.

`tests/shared_kv_serve.rs` (GPU): 32 tokens mounted + 29 prefilled = 61 prompt tokens, 32 cached; two
contexts on one turn; live full pages unchanged. Second turn of a session: 111 prompt tokens, 99
cached, 12 prefilled — the whole 64-token context and the whole transcript are reused, and only the
new question (plus the last sampled token, which was never an input) is computed.

`tests/swarm_core.rs` (GPU, unchanged from the pre-`SharedKv` gates): `share ≡ copy` byte-identical
over 200058 logits; translation invariance at `p0 = 64` without a manual conv-state restore; a 36-page
near span maps 32 window pages.

`tests/scr_serve.rs`: a prompt that diverges inside a cached ancestor reuses its surviving suffix
(`INK_SCR=1`); `mid_context_recompute_matches_a_full_prefill` is the gate that a recomputed
mid-context span must match a full prefill row for row (it caught the 3-token warm-up, see the
`fix(scr)` commit); a sweep of edit size against `repair_w` prints reuse, replay and agreement. A
mid-context recompute replays the prefix it needs, bounded by `ScrConfig::swa_replay` (`EXT` by
default, exact when set to `usize::MAX`, which serving does).

`tests/kv_native.rs` (GPU, paged): `kv_demand` charges a mounted context's 32-token gap, not the
prompt; a published span is found by its own token prefix in the same store; `kv_serve` runs a
mounted context plus a written prompt; and a written page range *between* two shares is served from
the page table (both shares credited as cached).

`tests/kv_native_stress.rs` (CPU, no GPU: a `HashMap` span store and a page-table simulator):
`resolve` partitions the stream into ordered mounts and gaps whose content is the placement's own
token vector; `Resolved::demand` equals the simulator's page trace for 1600 random placements across
four chunk sizes, and a `Zero`/`Header` mount still supplies its pages; a mount off a page boundary
is refused; a splice preserves content, leaves an inexpressible edit refused and unchanged, splits a
mounted span (repeated copies included) only on a page boundary, and never turns an inserted span
into a no-op; `context_digest_at` boundaries.

`tools/shared_kv_http_smoke.sh`: publish, list, mount on a chat turn, `gain = 2`, release, stats, and a
clean 400 for an unknown span.

Not covered: the seam path is only exercised through the swarm's translation-invariance gate;
cross-request concurrency of `SharedKv`; any restore path; and a placement whose mount is served from
a Host/disk tier (the demand is counted, the promotion path is exercised only by the `.ikv` serving
suites).
