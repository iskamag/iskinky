//! The KV-native API: a stream is a **placement** of spans and inline ranges, and the engine
//! computes exactly its gaps. This module is the vocabulary of `docs/shared-kv.md`; the engine
//! (serving, the swarm, `.ikv`, SCR) is expected to speak it, not to pass prompt lengths around.
//!
//! Objects (§2):
//! - a **span** is a page-aligned K/V range identified by its content, with an optional repair
//!   seam (sliding-window tail + 3-tap conv state);
//! - a **placement** is an ordered list of page sources: `Written` pages this stream produces, or
//!   `Span` pages mapped from the store. A stream is a page table; the two differ in provenance, not
//!   in storage.
//! - a **gap** is a run of written pages; the accounting law (§5) is `demand = Σ gap_pages`, never a
//!   prompt length.
//!
//! The one primitive is `splice` (§7): `append`, `insert span`, `edit` and `truncate` are sugar.
//! A gap between two mounted spans is not a special case: it is a run of written pages in one
//! contiguous page table.
//! A placement can hold holes: nothing about a mount stores a position.
//!
//! Identity is the **pages**, not a hash and not provenance. A shared page is immutable (a write to
//! a page with `refs > 1` copies on write), so its pid *is* its content name: a span is a stable
//! handle plus its current pid list, and interning compares pid lists while resident. A handle
//! outlives its pids (demotion/promotion changes storage, not identity). There is no byte hashing on
//! the hot path and no publication-chain id ("lineage"); the token vector is an index for lookup.
//!
//! [`context_digest`] is *not* identity. It is the causal input that produced a span's pages, kept
//! so a reader can ask "would my own prefix have computed exactly these pages?" (a prefix-hit fast
//! path). A different context mounting the same pages is still reading exact K/V — it is composing
//! another producer's cache, which is exactly what the swarm does.

use std::collections::HashSet;

use crate::paged::{prefill_range_from, seq_page_demand, KV_BLK, SWA_PAGES};

/// Opaque, content-addressed handle to a span.
pub type SpanId = u64;

/// Control lanes (§6). A token lookup must never return a control span as real content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    Real,
    Zero,
    Header,
}

impl Lane {
    pub fn label(self) -> &'static str {
        match self {
            Lane::Real => "real",
            Lane::Zero => "zero",
            Lane::Header => "header",
        }
    }
}

/// Where a span's pages live (§8). Storage is a tier of the value, not a kind of entry: demotion
/// changes latency, never correctness and never the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Vram,
    Host,
    Disk,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApiError {
    UnknownSpan(SpanId),
    EmptyPart,
    OutOfRange { what: &'static str, value: usize, max: usize },
    /// The protocol defines the operation; the engine has not been brought up to it yet.
    /// The conformance tests fail with this message, which is the work order.
    Unsupported(&'static str),
    /// A lower-layer rejection, carried verbatim (publish/mount validation).
    Message(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::UnknownSpan(id) => write!(f, "unknown span {id}"),
            ApiError::EmptyPart => write!(f, "empty part"),
            ApiError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            ApiError::Unsupported(what) => write!(f, "not implemented by the engine: {what}"),
            ApiError::Message(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ApiError {}

/// The causal-input digest of a token sequence: FNV-1a over the tokens with the length mixed in.
///
/// This is a **lookup hint**, not a span id. It says which context produced some pages; whether the
/// pages are the same is decided by their pids (they are shared, or they are not). It is
/// deliberately not a publication-chain id.
pub fn context_digest(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (tokens.len() as u64);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The causal-input digest of a span that starts at `start` of a stream whose tokens are `causal`.
/// For `start == 0` this is [`context_digest`] of the span's own tokens. A lookup hint, not an id.
pub fn context_digest_at(causal: &[u32], start: usize, len: usize) -> u64 {
    assert!(start + len <= causal.len(), "span {start}+{len} beyond {} causal tokens", causal.len());
    // A row is a function of the causal tokens *through* it, so the hint for a span is the digest of
    // the whole prefix up to the span's end. `start == 0` falls out (the span's own tokens).
    context_digest(&causal[..start + len])
}

/// One part of a placement (§7 `splice` part).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// A run of pages this stream writes (prefill or COW); the tokens are the page contents.
    Written(Vec<u32>),
    /// A published span mapped here, `gain` consecutive copies of the same pages.
    Span { id: SpanId, gain: usize },
    /// A page range of a published span (`pages == 0` = through its end), `gain` copies. This is
    /// what a page-aligned `splice` produces when it splits a mount.
    SpanRange { id: SpanId, from_page: usize, pages: usize, gain: usize },
}

/// A stream's logical content as an ordered list of parts. The sum of part lengths is the stream
/// length; a mount carries no position, so the same placement describes any physical arrangement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub parts: Vec<Part>,
}

impl Placement {
    pub fn new() -> Placement {
        Placement { parts: Vec::new() }
    }

    /// `append(s, toks) = splice(s, len(s), [Written toks])` (§7), coalescing with a trailing run
    /// so a placement is canonical: one written run, not one per append.
    pub fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() { return; }
        match self.parts.last_mut() {
            Some(Part::Written(prev)) => prev.extend_from_slice(tokens),
            _ => self.parts.push(Part::Written(tokens.to_vec())),
        }
    }

    /// The general form of `edit` (§7): replace `remove` tokens at `at` with `parts`, **keep the
    /// tail**. A mounted part before `at` or after the edited range stays mounted; the boundary is
    /// repaired at materialization (window replay + conv seam), so an edit never throws away pages
    /// that are already exact.
    ///
    /// Parts are split at `at`/`at + remove`: an `Inline` splits freely, a span on a page boundary
    /// (a sub-page slice needs the store to intern a span). A mount is page-addressed, so a tail
    /// mount survives only when the edit moves it by whole pages: it may not land a mount off a page
    /// boundary, and its net length change must be a whole number of pages when a mount follows.
    /// Otherwise the edit is refused and the placement is unchanged — that result is a materialized
    /// repair (SCR), not a page table.
    pub fn splice(&mut self, spans: &dyn SpanLookup, at: usize, remove: usize, parts: Vec<Part>) -> Result<(), ApiError> {
        let len = self.len(spans);
        if at > len || at + remove > len {
            return Err(ApiError::OutOfRange { what: "splice range", value: at + remove, max: len });
        }
        // Nothing below mutates `self`, so every refusal leaves the placement intact.
        self.check_shift(spans, at, remove, &parts)?;
        let tail_start = at + remove;
        let mut out: Vec<Part> = Vec::new();
        let mut pos = 0usize;
        let mut inserted = false;
        for p in &self.parts {
            let plen = Self::part_len(p, spans);
            let (ps, pe) = (pos, pos + plen);
            if ps < at {
                Self::push_slice(&mut out, p, spans, 0, at.min(pe) - ps)?;
            }
            if !inserted && at >= ps && at <= pe {
                out.extend(parts.iter().cloned());
                inserted = true;
            }
            if pe > tail_start {
                let skip = tail_start.max(ps) - ps;
                Self::push_slice(&mut out, p, spans, skip, plen)?;
            }
            pos = pe;
        }
        if !inserted { out.extend(parts); }
        // canonical: no empty parts, adjacent inline runs merged (so "a gap" is well-defined)
        let mut canon: Vec<Part> = Vec::with_capacity(out.len());
        for p in out {
            match (canon.last_mut(), p) {
                (Some(Part::Written(prev)), Part::Written(next)) => prev.extend(next),
                (Some(Part::Span { id: a, gain: ga }), Part::Span { id: b, gain: gb }) if *a == b => *ga += gb,
                (Some(Part::SpanRange { id: a, from_page: fa, pages: pa, gain: ga }),
                 Part::SpanRange { id: b, from_page: fb, pages: pb, gain: gb })
                    if *a == b && *fa == fb && *pa == pb => *ga += gb,
                (_, Part::Written(t)) if t.is_empty() => {}
                (_, p) => canon.push(p),
            }
        }
        self.parts = canon;
        Ok(())
    }

    /// Refuse an edit the page table cannot express: a mount must start on a page boundary, and a
    /// mount after the edit is only re-addressed by whole pages.
    fn check_shift(&self, spans: &dyn SpanLookup, at: usize, remove: usize, parts: &[Part]) -> Result<(), ApiError> {
        let mut ins = 0usize;
        let mut pos = at;
        for p in parts {
            if !matches!(p, Part::Written(_)) && pos % KV_BLK != 0 {
                return Err(ApiError::Message(format!(
                    "a mount at {pos} is not page aligned: a splice may not land one off a page boundary")));
            }
            let n = Self::part_len(p, spans);
            ins += n;
            pos += n;
        }
        let delta = ins as isize - remove as isize;
        if delta % KV_BLK as isize == 0 { return Ok(()); }
        let mut pos = 0usize;
        for p in &self.parts {
            let n = Self::part_len(p, spans);
            let pe = pos + n;
            pos = pe;
            // the tail starts at `at + remove`; a part reaching past it is shifted by `delta`
            if pe > at + remove && !matches!(p, Part::Written(_)) {
                return Err(ApiError::Message(format!(
                    "a splice of {delta:+} tokens would move a mount off a page boundary; the shifted rows must be recomputed")));
            }
        }
        Ok(())
    }

    fn part_len(p: &Part, spans: &dyn SpanLookup) -> usize {
        match p {
            Part::Written(t) => t.len(),
            Part::Span { id, gain } => spans.span_len(*id).map_or(0, |n| n * *gain),
            Part::SpanRange { id, from_page, pages, gain } => {
                let np = spans.span_pages(*id).unwrap_or(0);
                let n = if *pages == 0 { np.saturating_sub(*from_page) } else { *pages };
                n * KV_BLK * *gain
            }
        }
    }

    /// Keep `[from, to)` of a part. A whole part is pushed as-is; a partial `Inline` is sliced; a
    /// partial span keeps every whole page and becomes one `SpanRange` per repeated copy (a sub-page
    /// slice would need the store to intern a span, so it is refused).
    fn push_slice(out: &mut Vec<Part>, p: &Part, spans: &dyn SpanLookup, from: usize, to: usize) -> Result<(), ApiError> {
        let n = Self::part_len(p, spans);
        if from == 0 && to == n { out.push(p.clone()); return Ok(()); }
        if let Part::Written(t) = p { out.push(Part::Written(t[from..to].to_vec())); return Ok(()); }
        if from % KV_BLK != 0 || to % KV_BLK != 0 {
            return Err(ApiError::Message(
                "splice is page-granular: a mid-page edit is a materialized repair (SCR)".into()));
        }
        let (id, from_page, np, gain) = match p {
            Part::Written(_) => unreachable!(),
            Part::Span { id, gain } => (*id, 0, spans.span_pages(*id).unwrap_or(0), *gain),
            Part::SpanRange { id, from_page, pages, gain } => {
                let np = spans.span_pages(*id).unwrap_or(0);
                (*id, *from_page, if *pages == 0 { np.saturating_sub(*from_page) } else { *pages }, *gain)
            }
        };
        let per_copy = np * KV_BLK;
        if per_copy == 0 || from >= per_copy * gain || to > per_copy * gain {
            return Err(ApiError::Message("splice range is outside the mounted span".into()));
        }
        let mut pos = from;
        while pos < to {
            let end = ((pos / per_copy + 1) * per_copy).min(to);
            out.push(Part::SpanRange {
                id,
                from_page: from_page + (pos % per_copy) / KV_BLK,
                pages: (end - pos) / KV_BLK,
                gain: 1,
            });
            pos = end;
        }
        Ok(())
    }

    /// The truncated (`delete`) form of `splice`: everything at and after `at` is discarded.
    pub fn truncate(&mut self, spans: &dyn SpanLookup, at: usize) -> Result<(), ApiError> {
        let len = self.len(spans);
        self.splice(spans, at, len.saturating_sub(at), Vec::new())
    }

    pub fn len(&self, spans: &dyn SpanLookup) -> usize {
        self.parts.iter().map(|p| Self::part_len(p, spans)).sum()
    }

    /// Compact `kind:length` rendering for diagnostics; the token vectors are not printable.
    pub fn shape(&self, spans: &dyn SpanLookup) -> String {
        self.parts.iter().map(|p| {
            let len = Self::part_len(p, spans);
            match p {
                Part::Written(_) => format!("written:{len}"),
                Part::Span { id, gain } => format!("span:{id}x{gain}+{len}"),
                Part::SpanRange { id, from_page, pages, gain } =>
                    format!("range:{id}@{from_page}+{pages}x{gain}+{len}"),
            }
        }).collect::<Vec<_>>().join(" ")
    }

    pub fn is_empty(&self) -> bool { self.parts.is_empty() }

    pub fn tokens(&self, spans: &dyn SpanLookup) -> Vec<u32> {
        let mut out = Vec::new();
        for p in &self.parts {
            match p {
                Part::Written(t) => out.extend_from_slice(t),
                Part::Span { id, gain } => {
                    if let Some(toks) = spans.span_tokens(*id) {
                        for _ in 0..*gain { out.extend_from_slice(toks); }
                    }
                }
                Part::SpanRange { id, from_page, pages, gain } => {
                    if let Some(toks) = spans.span_tokens(*id) {
                        let lo = (*from_page * KV_BLK).min(toks.len());
                        let hi = if *pages == 0 { toks.len() } else { ((*from_page + *pages) * KV_BLK).min(toks.len()) };
                        for _ in 0..*gain { out.extend_from_slice(&toks[lo..hi]); }
                    }
                }
            }
        }
        out
    }

    /// Resolve against a span store: the mounts to write and the gaps to compute (§3 `resolve`).
    /// A control lane is allowed (its rows are synthetic, §6); the store's lookup keeps it out of
    /// real-token searches.
    pub fn resolve(&self, spans: &dyn SpanLookup) -> Result<Resolved, ApiError> {
        let mut mounts = Vec::new();
        let mut gaps = Vec::new();
        let mut at = 0usize;
        for part in &self.parts {
            match part {
                Part::Written(tokens) => {
                    if tokens.is_empty() { return Err(ApiError::EmptyPart); }
                    gaps.push(Gap { at, tokens: tokens.clone() });
                    at += tokens.len();
                }
                Part::Span { id, gain } => {
                    let np = spans.span_pages(*id).ok_or(ApiError::UnknownSpan(*id))?;
                    if np == 0 || *gain == 0 { return Err(ApiError::EmptyPart); }
                    if at % KV_BLK != 0 {
                        return Err(ApiError::Message("a mount must start on a page boundary".into()));
                    }
                    mounts.push(MountPlan { id: *id, from_page: 0, pages: np, at, gain: *gain });
                    at += np * KV_BLK * gain;
                }
                Part::SpanRange { id, from_page, pages, gain } => {
                    let np = spans.span_pages(*id).ok_or(ApiError::UnknownSpan(*id))?;
                    let n = if *pages == 0 { np.saturating_sub(*from_page) } else { *pages };
                    if *gain == 0 || n == 0 || *from_page + n > np { return Err(ApiError::EmptyPart); }
                    if at % KV_BLK != 0 {
                        return Err(ApiError::Message("a mount must start on a page boundary".into()));
                    }
                    mounts.push(MountPlan { id: *id, from_page: *from_page, pages: n, at, gain: *gain });
                    at += n * KV_BLK * gain;
                }
            }
        }
        Ok(Resolved { mounts, gaps, len: at })
    }
}

/// What a placement needs from the span store.
pub trait SpanLookup {
    fn span_len(&self, id: SpanId) -> Option<usize>;
    fn span_tokens(&self, id: SpanId) -> Option<&[u32]>;
    fn span_lane(&self, id: SpanId) -> Option<Lane>;
    /// Full-attention pages the span pins (`tokens.len() / KV_BLK`).
    fn span_pages(&self, id: SpanId) -> Option<usize>;
}

/// One page-table write: mount `id` at logical token `at`, `gain` copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MountPlan {
    pub id: SpanId,
    /// page offset inside the span (`0` for a whole span)
    pub from_page: usize,
    /// pages to map (`0` for "the whole span")
    pub pages: usize,
    pub at: usize,
    pub gain: usize,
}

impl MountPlan {
    /// Effective pages of the range once the store has resolved `pages == 0`.
    fn np(&self) -> usize { self.pages }
}

/// One inline run the stream must compute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub at: usize,
    pub tokens: Vec<u32>,
}

/// The resolution of a placement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub mounts: Vec<MountPlan>,
    pub gaps: Vec<Gap>,
    pub len: usize,
}

/// Pages a placement must allocate. The accounting law (§5): charged for its gaps.
///
/// `full`/`swa` are *new* pages the stream allocates for its gaps (a mount is a refcount and a
/// page-table write, never an allocation). `swa` includes the transient prefill peak above the
/// final decode window, so it is what admission must reserve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    pub full: usize,
    pub swa: usize,
}

impl Resolved {
    /// Charge the placement for its gaps. `chunk` is the prefill chunk size the engine will use.
    ///
    /// Mirrors `PagedKv::prepare_prefill`/`prepare`: a page already mapped by a mount is not
    /// allocated; a gap's prefill maps every page of its read range; the final window keeps
    /// `seq_page_demand(len)`. The conformance tests compare this to the engine's counters.
    pub fn demand(&self, spans: &dyn SpanLookup, chunk: usize) -> Demand {
        let chunk = chunk.max(1);
        // Pages supplied by mounts, per kind.
        let mut supplied_full: HashSet<usize> = HashSet::new();
        let mut supplied_swa: HashSet<usize> = HashSet::new();
        // Pages allocated by this stream's gaps.
        let mut owned_full: HashSet<usize> = HashSet::new();
        let mut owned_swa: HashSet<usize> = HashSet::new();
        // Max new SWA pages live at once (the chunk read range, not the accumulated union).
        let mut peak_swa_new = 0usize;

        let mut events: Vec<(usize, bool, usize)> = Vec::new(); // (at, is_mount, index)
        for (i, m) in self.mounts.iter().enumerate() { events.push((m.at, true, i)); }
        for (i, g) in self.gaps.iter().enumerate() { events.push((g.at, false, i)); }
        // Deterministic order; parts do not overlap, so `at` is unique per part.
        events.sort_by_key(|e| e.0);

        for (at, is_mount, idx) in events {
            if is_mount {
                let m = self.mounts[idx];
                let whole = spans.span_pages(m.id).unwrap_or(0);
                let np = m.np();
                let pages = np * m.gain;
                let base = at / KV_BLK;
                for p in base..base + pages { supplied_full.insert(p); }
                // A near aperture exists only when the range reaches the span's own tail: the window
                // rows are the span's last pages, not a phantom tail of a repeated or partial mount.
                if m.from_page + np == whole && whole > 0 {
                    let end = base + pages;
                    let w = (SWA_PAGES - 1).min(pages);
                    for p in end - w..end { supplied_swa.insert(p); }
                }
                continue;
            }
            let g = &self.gaps[idx];
            let end = at + g.tokens.len();
            // Full-attention pages this gap writes.
            for p in at / KV_BLK..=(end - 1) / KV_BLK {
                if !supplied_full.contains(&p) { owned_full.insert(p); }
            }
            // Sliding-window pages each prefill chunk maps.
            let mut p0 = at;
            while p0 < end {
                let t = (end - p0).min(chunk);
                let (lo, hi) = prefill_range_from(0, p0, t, 0);
                let mut new_in_range = 0usize;
                for p in lo..=hi {
                    if supplied_swa.contains(&p) { continue; }
                    new_in_range += 1;
                    owned_swa.insert(p);
                }
                peak_swa_new = peak_swa_new.max(new_in_range);
                p0 += t;
            }
        }

        // The final decode window, minus the pages mounts already supply.
        let (final_swa, _) = seq_page_demand(self.len);
        let end_page = self.len.div_ceil(KV_BLK);
        let supplied_final = (end_page.saturating_sub(final_swa)..end_page)
            .filter(|p| supplied_swa.contains(p))
            .count();
        let final_need = final_swa.saturating_sub(supplied_final);
        // The transient peak is what must fit, not the final footprint.
        let swa = final_need.max(peak_swa_new);
        Demand { full: owned_full.len(), swa }
    }
}

/// The engine surface the KV-native API requires. Implemented by `serve::PagedBatchEngine`.
pub trait KvNative {
    /// Publish the stream's range `[0, tokens.len())` as a content-addressed span.
    fn kv_publish(&mut self, stream: usize, tokens: &[u32], lane: Lane, seam: bool) -> Result<SpanId, ApiError>;
    /// Longest prefix of `tokens` this store can supply, `(id, matched tokens)`. Real lanes only.
    fn kv_lookup_prefix(&self, tokens: &[u32]) -> Option<(SpanId, usize)>;
    /// Resolve a placement into mounts and gaps.
    fn kv_resolve(&self, placement: &Placement) -> Result<Resolved, ApiError>;
    /// Serve a placement: mount its spans, compute its gaps, decode `max_new`. Returns a request id.
    fn kv_serve(&mut self, placement: &Placement, max_new: usize, seed: u64) -> Result<u64, ApiError>;
    /// The pages this placement must allocate before it runs.
    fn kv_demand(&self, placement: &Placement) -> Result<Demand, ApiError>;
    fn kv_tier(&self, id: SpanId) -> Option<Tier>;
    /// Demote a span's pages under pressure. Identity and mounts are unchanged.
    fn kv_demote(&mut self, id: SpanId) -> Result<(), ApiError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Store(Vec<(SpanId, Vec<u32>, Lane)>);

    impl SpanLookup for Store {
        fn span_len(&self, id: SpanId) -> Option<usize> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.1.len())
        }
        fn span_tokens(&self, id: SpanId) -> Option<&[u32]> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.1.as_slice())
        }
        fn span_lane(&self, id: SpanId) -> Option<Lane> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.2)
        }
        fn span_pages(&self, id: SpanId) -> Option<usize> {
            self.span_len(id).map(|n| n / KV_BLK)
        }
    }

    fn toks(n: usize) -> Vec<u32> { (0..n as u32).collect() }

    /// xorshift64*: deterministic, no dependency, same layouts on every run.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng { Rng(seed ^ 0x9e37_79b9_7f4a_7c15) }
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    }

    #[test]
    fn context_digest_is_the_causal_input_not_an_identity() {
        let a = toks(64);
        assert_eq!(context_digest(&a), context_digest(&a));
        // The same span tokens under a different causal prefix are different content.
        let mut shifted = vec![7];
        shifted.extend_from_slice(&a);
        assert_ne!(context_digest_at(&a, 0, 32), context_digest_at(&shifted, 1, 32));
        // The same causal content is the same id however it was reached.
        assert_eq!(context_digest_at(&a, 0, 64), context_digest_at(&a[..], 0, 64));
        // A root span is just its tokens.
        assert_eq!(context_digest_at(&a, 0, 64), context_digest(&a));
    }

    #[test]
    fn resolve_splits_a_placement_into_mounts_and_gaps() {
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.parts.push(Part::Span { id: 1, gain: 1 });
        p.append(&toks(32));
        p.parts.push(Part::Span { id: 2, gain: 1 });
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.len, 4096 + 32 + 256);
        assert_eq!(r.mounts, vec![
            MountPlan { id: 1, from_page: 0, pages: 128, at: 0, gain: 1 },
            MountPlan { id: 2, from_page: 0, pages: 8, at: 4128, gain: 1 },
        ]);
        assert_eq!(r.gaps.len(), 1);
        assert_eq!((r.gaps[0].at, r.gaps[0].tokens.len()), (4096, 32));
    }

    #[test]
    fn a_hole_is_charged_for_its_gap_only() {
        // 4096 tokens mounted, 32 computed, 256 mounted: the gap is one full page, not 129.
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.parts.push(Part::Span { id: 1, gain: 1 });
        p.append(&toks(32));
        p.parts.push(Part::Span { id: 2, gain: 1 });
        let r = p.resolve(&spans).unwrap();
        let d = r.demand(&spans, 512);
        assert_eq!(d.full, 1, "one 32-token gap allocates exactly one full-attention page");
        // The gap writes one page. The final 34-page window is already supplied by mount 1's
        // window (pages 103..127) and mount 2's own 8 pages (129..136); page 128 is the gap's.
        assert_eq!(d.swa, 1, "only the gap's own page is allocated");
    }

    #[test]
    fn adjacent_gaps_share_their_boundary_page() {
        let spans = Store(vec![]);
        let mut p = Placement::new();
        p.append(&toks(20));
        p.append(&toks(20));
        let r = p.resolve(&spans).unwrap();
        let d = r.demand(&spans, 512);
        // 40 tokens over pages 0..1 -> two pages total, not two gaps' worth.
        assert_eq!(d.full, 2);
    }

    #[test]
    fn a_fresh_prompt_allocates_its_whole_footprint_and_the_prefill_peak() {
        // No mounts: the gap is the prompt. 1280 tokens, chunk 512 -> the last chunk maps 40 SWA
        // pages (32-page window + its own 8) while the final window is 34.
        let spans = Store(vec![]);
        let mut p = Placement::new();
        p.append(&toks(1280));
        let r = p.resolve(&spans).unwrap();
        let d = r.demand(&spans, 512);
        assert_eq!(d.full, 40);
        assert_eq!(d.swa, 40);
        // For contrast, the decode footprint alone is 34.
        assert_eq!(seq_page_demand(1280).0, 34);
    }

    #[test]
    fn splice_preserves_mounted_parts_before_and_after_at() {
        let spans = Store(vec![(1, toks(32), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(64));
        p.splice(&spans, 32, 0, vec![Part::Span { id: 1, gain: 1 }]).unwrap();
        assert_eq!(p.len(&spans), 96);
        assert_eq!(p.resolve(&spans).unwrap().len, 96);
        // A splice at 32 must keep the mounted span that already sits at 32.
        assert!(p.parts.iter().any(|x| matches!(x, Part::Span { id: 1, .. })));
    }

    #[test]
    fn a_mount_off_a_page_boundary_is_refused() {
        // §4: a mount is a page-table write at a page boundary. An inline run before it that ends
        // mid-page cannot be followed by a mount; the engine has to write those rows instead.
        let spans = Store(vec![(1, toks(64), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(33));
        p.parts.push(Part::Span { id: 1, gain: 1 });
        assert!(matches!(p.resolve(&spans), Err(ApiError::Message(_))));
        p.parts[0] = Part::Written(toks(32));
        assert_eq!(p.resolve(&spans).unwrap().mounts[0].at, 32);
    }

    /// Deterministic placements over page-aligned spans: `resolve` partitions the stream, and the
    /// charge is exactly the pages no mount supplies (counting a page once, however many gaps share
    /// a boundary with it).
    #[test]
    fn random_placements_charge_exactly_their_unmounted_pages() {
        let mut rng = Rng::new(0x5eed);
        let mut spans = Store(Vec::new());
        for id in 1..=8u64 {
            let pages = 1 + rng.below(8);
            spans.0.push((id, toks(pages * KV_BLK), Lane::Real));
        }
        for _ in 0..200 {
            let mut p = Placement::new();
            p.append(&toks(rng.below(3) * KV_BLK)); // 0 is dropped: no empty part
            for _ in 0..rng.below(5) {
                let id = 1 + rng.below(8) as u64;
                p.parts.push(Part::Span { id, gain: 1 + rng.below(3) });
                p.append(&toks((1 + rng.below(3)) * KV_BLK));
            }
            let r = p.resolve(&spans).unwrap();
            assert_eq!(r.len, p.len(&spans));

            // brute force: pages a gap writes, minus pages some mount already maps
            let mut mounted = HashSet::new();
            for m in &r.mounts {
                let base = m.at / KV_BLK;
                for x in base..base + m.pages * m.gain { mounted.insert(x); }
            }
            let mut written = HashSet::new();
            for g in &r.gaps {
                assert!(!g.tokens.is_empty());
                for x in g.at / KV_BLK..=(g.at + g.tokens.len() - 1) / KV_BLK { written.insert(x); }
            }
            let d = r.demand(&spans, 512);
            assert_eq!(d.full, written.difference(&mounted).count(), "charge is the gaps' own pages");
            // the final window's unsupplied pages must be allocated (no mount maps them, and none
            // supplies a window page for them)
            let (final_swa, _) = seq_page_demand(r.len);
            let end_page = r.len.div_ceil(KV_BLK);
            let tail: Vec<usize> = (end_page.saturating_sub(final_swa)..end_page).collect();
            let supplied_tail = tail.iter().filter(|p| mounted.contains(p)).count();
            assert!(d.swa >= final_swa - supplied_tail, "final window undercharged");
        }
    }

    /// A page-aligned splice is content-preserving, and a refused one leaves the placement intact.
    #[test]
    fn splice_is_content_preserving_or_atomic() {
        let mut rng = Rng::new(0xfeed);
        let mut spans = Store(Vec::new());
        for id in 1..=4u64 { spans.0.push((id, (0..id * KV_BLK as u64).map(|x| x as u32 + 1000).collect(), Lane::Real)); }
        for _ in 0..200 {
            let mut p = Placement::new();
            p.parts.push(Part::Span { id: 1, gain: 1 });
            p.append(&toks(2 * KV_BLK));
            p.parts.push(Part::Span { id: 2, gain: 1 });
            p.append(&toks(KV_BLK));
            let at = rng.below(p.len(&spans) / KV_BLK + 1) * KV_BLK;
            let insert = if rng.below(2) == 0 {
                vec![Part::Written(toks(KV_BLK))]
            } else {
                vec![Part::Span { id: 3, gain: 1 }]
            };
            let before = p.clone();
            let want = p.tokens(&spans);
            match p.splice(&spans, at, 0, insert.clone()) {
                Ok(()) => {
                    let ins = match &insert[0] {
                        Part::Written(t) => t.len(),
                        Part::Span { id, gain } => spans.span_len(*id).unwrap() * gain,
                        Part::SpanRange { .. } => unreachable!(),
                    };
                    let now = p.tokens(&spans);
                    assert_eq!(now.len(), want.len() + ins);
                    assert_eq!(&now[..at], &want[..at], "splice changed the prefix");
                    assert_eq!(&now[at + ins..], &want[at..], "splice changed the tail");
                    // the result is still a placement the engine can mount
                    assert_eq!(p.resolve(&spans).unwrap().len, p.len(&spans));
                }
                Err(ApiError::Message(_)) => assert_eq!(p, before, "a refused splice must not mutate"),
                Err(e) => panic!("{e:?}"),
            }
        }
    }

    #[test]
    fn a_control_lane_carries_tokens_but_is_not_real() {
        let spans = Store(vec![(1, toks(32), Lane::Zero), (2, toks(32), Lane::Real)]);
        assert_eq!(spans.span_lane(1), Some(Lane::Zero));
        assert_eq!(spans.span_lane(2), Some(Lane::Real));
        let mut p = Placement::new();
        p.parts.push(Part::Span { id: 1, gain: 1 });
        assert_eq!(p.resolve(&spans).unwrap().mounts[0].id, 1);
        // A real-token lookup is the store's job; the API exposes the lane so it can exclude it.
    }
}
