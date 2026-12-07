//! The KV-native request plan: a request is a range of positions `[0, len)` plus a source for the
//! pages that cover them — **mapped** from a published span, **written** by the engine, or
//! written by the engine. This module is the vocabulary of `docs/shared-kv.md`.
//!
//! There is no second page table here. The engine's page table plus its frontier `n_pos` is the
//! stream's state; a plan says what the engine should do to produce one:
//!
//! ```text
//! plan = [ Write(tokens) | Map { span, from_page, pages } ]
//! ```
//!
//! A `Map` is a refcount and a table write. A request only ever *starts* a stream; an edit of a live
//! stream (for example unmapping a range) is an engine operation on its page table, not a plan.
//!
//! A page carries no position (the reader derives `d = pos - p`), so mapping it anywhere is a table
//! write — never a recompute. It does not carry its history either: a mounted page's rows were
//! produced by its own causal input, which is the approximation the protocol makes on purpose (§1).
//! The engine's obligation is that a mapped page is attended (§9), not that it was made here.

use std::collections::HashSet;

use crate::engine::BatchSample;
use crate::paged::KV_BLK;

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

/// Where a span's pages live (§10). Storage is a tier of the value, not a kind of entry: demotion
/// changes latency, never correctness and never the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Vram,
    Host,
    Disk,
}

impl Tier {
    pub fn label(self) -> &'static str {
        match self { Tier::Vram => "vram", Tier::Host => "host", Tier::Disk => "disk" }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApiError {
    UnknownSpan(SpanId),
    OutOfRange { what: &'static str, value: usize, max: usize },
    /// The protocol defines the operation; the engine has not been brought up to it yet.
    Unsupported(&'static str),
    /// A page table cannot express this: a mount that does not start on a page boundary.
    Message(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::UnknownSpan(id) => write!(f, "unknown span {id}"),
            ApiError::OutOfRange { what, value, max } => write!(f, "{what} {value} exceeds {max}"),
            ApiError::Unsupported(what) => write!(f, "not implemented by the engine: {what}"),
            ApiError::Message(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ApiError {}

/// The causal-input digest of a token sequence: FNV-1a over the tokens with the length mixed in.
///
/// This is a **lookup hint**, not a span id: it says which context produced some pages (so a
/// same-path candidate can be preferred). Whether the pages are the same is decided by their pids.
pub fn context_digest(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (tokens.len() as u64);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The causal-input digest of a span that ends at `start + len` of a stream whose tokens are `causal`.
/// For `start == 0` this is [`context_digest`] of the span's own tokens. A lookup hint, not an id.
pub fn context_digest_at(causal: &[u32], start: usize, len: usize) -> u64 {
    assert!(start + len <= causal.len(), "span {start}+{len} beyond {} causal tokens", causal.len());
    context_digest(&causal[..start + len])
}

/// One step of a request plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Tokens this request writes. Only the stream's last page may hold fewer than [`KV_BLK`].
    Write(Vec<u32>),
    /// `n` model padding tokens (`tokenizer.ggml.padding_token_id`) written for alignment or framing.
    /// Attended like any written token and reported separately as `padded_tokens` (§3).
    Pad(usize),
    /// `pages` whole pages of a published span, mapped at the current end. `pages == 0` maps
    /// through the span's end.
    Map { id: SpanId, from_page: u32, pages: u32 },
}

/// A request: a range of positions and the sources for its pages, built by appending written runs,
/// mounts and written runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    steps: Vec<Step>,
    len: usize,
}

impl Placement {
    pub fn new() -> Placement {
        Placement { steps: Vec::new(), len: 0 }
    }

    /// The plan's token length (the request's frontier). Not engine state: this is the input.
    pub fn len(&self) -> usize { self.len }

    pub fn is_empty(&self) -> bool { self.len == 0 }

    pub fn steps(&self) -> &[Step] { &self.steps }

    /// True if the plan ends with a written or padded token, i.e. the request can sample its frontier token.
    pub fn ends_with_write(&self) -> bool {
        matches!(self.steps.last(), Some(Step::Write(t)) if !t.is_empty())
            || matches!(self.steps.last(), Some(Step::Pad(n)) if *n > 0)
    }

    /// Append tokens this request writes at the end of the plan.
    pub fn append(&mut self, tokens: &[u32]) -> Result<(), ApiError> {
        if tokens.is_empty() { return Ok(()); }
        match self.steps.last_mut() {
            Some(Step::Write(t)) => t.extend_from_slice(tokens),
            _ => self.steps.push(Step::Write(tokens.to_vec())),
        }
        self.len += tokens.len();
        Ok(())
    }

    /// Append `n` neutral padding tokens (`Step::Pad(n)`). Materialized with the engine's
    /// `pad_token()` at resolve/execution time and reported separately as `padded_tokens`.
    pub fn pad(&mut self, n: usize) -> Result<(), ApiError> {
        if n == 0 { return Ok(()); }
        match self.steps.last_mut() {
            Some(Step::Pad(prev)) => *prev += n,
            _ => self.steps.push(Step::Pad(n)),
        }
        self.len += n;
        Ok(())
    }

    /// Pad up to the next [`KV_BLK`] page boundary (`0..KV_BLK` tokens) so a subsequent [`Self::map`]
    /// is page-aligned. Returns the number of padding tokens added.
    pub fn pad_to_page(&mut self) -> usize {
        let rem = (KV_BLK - (self.len % KV_BLK)) % KV_BLK;
        if rem > 0 {
            let _ = self.pad(rem);
        }
        rem
    }

    /// Map `pages` pages of a span (through its end when `pages == 0`), `copies` times, at the end of
    /// the plan. The plan must end on a page boundary: padding or a written boundary page is the
    /// caller's business (§2).
    pub fn map(&mut self, spans: &dyn SpanLookup, id: SpanId, from_page: u32, pages: u32, copies: u32) -> Result<(), ApiError> {
        if self.len % KV_BLK != 0 {
            return Err(ApiError::Message(format!(
                "a mount at {} is not page aligned: write the boundary page first", self.len)));
        }
        let np = Self::span_np(spans, id)?;
        let from = from_page as usize;
        let n = if pages == 0 { np.saturating_sub(from) } else { pages as usize };
        if n == 0 || from + n > np {
            return Err(ApiError::OutOfRange { what: "mount pages", value: from + n, max: np });
        }
        if copies == 0 { return Err(ApiError::Message("a mount needs at least one copy".into())); }
        for _ in 0..copies {
            self.steps.push(Step::Map { id, from_page: from as u32, pages: n as u32 });
        }
        self.len += n * copies as usize * KV_BLK;
        Ok(())
    }

    /// The plan's tokens with `Step::Pad(n)` filled using `pad_tok`; `None` if a span has no token
    /// vector (a control lane's rows are synthetic).
    pub fn tokens_with_pad(&self, spans: &dyn SpanLookup, pad_tok: u32) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(self.len);
        for step in &self.steps {
            match step {
                Step::Write(t) => out.extend_from_slice(t),
                Step::Pad(n) => out.extend(std::iter::repeat_n(pad_tok, *n)),
                Step::Map { id, from_page, pages } => {
                    let t = spans.span_tokens(*id)?;
                    let lo = *from_page as usize * KV_BLK;
                    let hi = (lo + *pages as usize * KV_BLK).min(t.len());
                    out.extend_from_slice(&t[lo.min(hi)..hi]);
                }
            }
        }
        Some(out)
    }

    /// The plan's tokens (using `0` for `Step::Pad` when no model pad token is supplied);
    /// `None` if a span has no token vector (a control lane's rows are synthetic).
    pub fn tokens_opt(&self, spans: &dyn SpanLookup) -> Option<Vec<u32>> {
        self.tokens_with_pad(spans, 0)
    }

    pub fn tokens(&self, spans: &dyn SpanLookup) -> Vec<u32> {
        self.tokens_opt(spans).unwrap_or_default()
    }

    /// Compact `step` rendering for diagnostics; token vectors are not printable.
    pub fn shape(&self, _spans: &dyn SpanLookup) -> String {
        self.steps.iter().map(|s| match s {
            Step::Write(t) => format!("write({})", t.len()),
            Step::Pad(n) => format!("pad({n})"),
            Step::Map { id, from_page, pages } => format!("map({id}@{from_page},{pages})"),
        }).collect::<Vec<_>>().join(" ")
    }

    /// Resolve the plan into page-table writes and written runs (§3), materializing `Step::Pad(n)`
    /// with `pad_tok` and recording `padded_tokens` separately.
    pub fn resolve_with_pad(&self, _spans: &dyn SpanLookup, pad_tok: u32) -> Result<Resolved, ApiError> {
        let mut mounts: Vec<MountPlan> = Vec::new();
        let mut gaps: Vec<Gap> = Vec::new();
        let mut padded_tokens = 0usize;
        let mut at = 0usize;
        let mut i = 0usize;
        while i < self.steps.len() {
            match &self.steps[i] {
                Step::Write(_) | Step::Pad(_) => {
                    let mut toks = Vec::new();
                    while let Some(st) = self.steps.get(i) {
                        match st {
                            Step::Write(t) => { toks.extend_from_slice(t); i += 1; }
                            Step::Pad(n) => {
                                toks.extend(std::iter::repeat_n(pad_tok, *n));
                                padded_tokens += *n;
                                i += 1;
                            }
                            Step::Map { .. } => break,
                        }
                    }
                    let n = toks.len();
                    if n > 0 {
                        gaps.push(Gap { at, tokens: toks });
                        at += n;
                    }
                }
                Step::Map { id, from_page, pages } => {
                    let (id, from, mut pages) = (*id, *from_page, *pages);
                    i += 1;
                    while let Some(Step::Map { id: id2, from_page: f2, pages: p2 }) = self.steps.get(i) {
                        if *id2 == id && *f2 == from + pages {
                            pages += *p2;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    mounts.push(MountPlan { id, from_page: from as usize, pages: pages as usize, at });
                    at += pages as usize * KV_BLK;
                }
            }
        }
        Ok(Resolved { mounts, gaps, len: at, padded_tokens })
    }

    /// Resolve the plan into page-table writes and written runs (§3), using `0` for `Step::Pad`
    /// (call `resolve_with_pad` with `eng.pad_token()` when executing on a model).
    pub fn resolve(&self, spans: &dyn SpanLookup) -> Result<Resolved, ApiError> {
        self.resolve_with_pad(spans, 0)
    }

    fn span_np(spans: &dyn SpanLookup, id: SpanId) -> Result<usize, ApiError> {
        let np = spans.span_pages(id).ok_or(ApiError::UnknownSpan(id))?;
        if np == 0 { return Err(ApiError::Message(format!("span {id} has no full-attention pages"))); }
        Ok(np)
    }
}

/// What a plan needs from the span store.
pub trait SpanLookup {
    fn span_len(&self, id: SpanId) -> Option<usize>;
    fn span_tokens(&self, id: SpanId) -> Option<&[u32]>;
    fn span_lane(&self, id: SpanId) -> Option<Lane>;
    /// Full-attention pages the span pins (`tokens.len() / KV_BLK`).
    fn span_pages(&self, id: SpanId) -> Option<usize>;
    /// Trailing SWA pages the span carries as a near window (its seam), 0 if it has none.
    fn span_near(&self, id: SpanId) -> Option<usize>;
}

/// One page-table write: map `pages` pages of `id` from `from_page`, at logical token `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MountPlan {
    pub id: SpanId,
    pub from_page: usize,
    pub pages: usize,
    pub at: usize,
}

/// One run of pages this request writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gap {
    pub at: usize,
    pub tokens: Vec<u32>,
}

/// The resolution of a plan: mounts and written runs tiling `[0, len)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resolved {
    pub mounts: Vec<MountPlan>,
    pub gaps: Vec<Gap>,
    pub len: usize,
    /// Padding tokens contributed by `Step::Pad` (included in `gaps` and `len`, reported separately).
    pub padded_tokens: usize,
}

impl Resolved {
    /// Total pages supplied by zero-copy span mounts.
    pub fn mounted_pages(&self) -> usize {
        self.mounts.iter().map(|m| m.pages).sum()
    }

    /// Non-padding tokens written by prefill.
    pub fn prefilled_tokens(&self) -> usize {
        self.gaps.iter().map(|g| g.tokens.len()).sum::<usize>().saturating_sub(self.padded_tokens)
    }
}

/// Pages a plan must allocate (§5): the pages it writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    pub full: usize,
    pub swa: usize,
}

impl Resolved {
    /// Charge the plan for the pages it writes. `chunk` is the prefill chunk size the engine will
    /// use. A mounted page is a refcount and a table write.
    pub fn demand(&self, spans: &dyn SpanLookup, chunk: usize) -> Demand {
        self.demand_for(spans, chunk, crate::engine::EXT)
    }

    /// Like [`Self::demand`], respecting an active `--swa-window` (`swa_win <= EXT`).
    pub fn demand_for(&self, spans: &dyn SpanLookup, chunk: usize, swa_win: usize) -> Demand {
        let chunk = chunk.max(1);
        let swa_keep = crate::paged::swa_keep_pages(swa_win);
        let mut supplied_full: HashSet<usize> = HashSet::new();
        let mut supplied_swa: HashSet<usize> = HashSet::new();
        for m in &self.mounts {
            let whole = spans.span_pages(m.id).unwrap_or(0);
            let base = m.at / KV_BLK;
            for p in base..base + m.pages { supplied_full.insert(p); }
            // a near aperture exists only where the mount reaches the span's own tail
            if m.from_page + m.pages == whole && whole > 0 {
                let near = spans.span_near(m.id).unwrap_or(0);
                let w = (swa_keep - 1).min(m.pages).min(near);
                for p in base + m.pages - w..base + m.pages { supplied_swa.insert(p); }
            }
        }
        let mut written: HashSet<usize> = HashSet::new();
        let mut peak_swa_new = 0usize;
        for g in &self.gaps {
            if g.tokens.is_empty() { continue; }
            for p in g.at / KV_BLK..=(g.at + g.tokens.len() - 1) / KV_BLK {
                if !supplied_full.contains(&p) { written.insert(p); }
            }
            let end = g.at + g.tokens.len();
            let mut p0 = g.at;
            while p0 < end {
                let t = (end - p0).min(chunk);
                let (lo, hi) = crate::paged::prefill_range_win(0, p0, t, 0, swa_win);
                let mut new_pages = 0usize;
                for p in lo..=hi {
                    if supplied_swa.contains(&p) { continue; }
                    new_pages += 1;
                }
                peak_swa_new = peak_swa_new.max(new_pages);
                p0 += t;
            }
        }
        let (final_swa, _) = crate::paged::seq_page_demand_for(self.len, swa_keep);
        let end_page = self.len.div_ceil(KV_BLK);
        let final_lo = end_page.saturating_sub(final_swa);
        let supplied_final = (final_lo..end_page).filter(|p| supplied_swa.contains(p)).count();
        let final_need = final_swa.saturating_sub(supplied_final);
        Demand { full: written.len(), swa: final_need.max(peak_swa_new) }
    }
}

/// The engine surface the KV-native API requires. Implemented by `serve::PagedBatchEngine`.
pub trait KvNative {
    /// Publish the stream's range `[start, start + tokens.len())` as a content-addressed span.
    /// `first_logits` is the next-token logits after the range when it ends at the stream frontier.
    fn kv_publish(&mut self, stream: usize, start: usize, tokens: &[u32], lane: Lane, seam: bool,
                  first_logits: Option<(Vec<f32>, u32, usize)>) -> Result<SpanId, ApiError>;
    /// Longest prefix of `tokens` this store can supply, `(id, matched tokens)`. Real lanes only.
    fn kv_lookup_prefix(&self, tokens: &[u32]) -> Option<(SpanId, usize)>;
    /// Resolve a plan into mounts and written runs.
    fn kv_resolve(&self, placement: &Placement) -> Result<Resolved, ApiError>;
    /// Serve a plan: mount its spans, compute its written pages, decode `max_new`.
    fn kv_serve(&mut self, placement: &Placement, max_new: usize, seed: u64, sample: BatchSample)
        -> Result<u64, ApiError>;
    /// The pages this plan must allocate before it runs.
    fn kv_demand(&self, placement: &Placement) -> Result<Demand, ApiError>;
    fn kv_tier(&self, id: SpanId) -> Option<Tier>;
    /// Demote a span's pages under pressure. Identity and mounts are unchanged.
    fn kv_demote(&mut self, id: SpanId) -> Result<(), ApiError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged::{seq_page_demand, SWA_PAGES};

    struct Store(Vec<(SpanId, Vec<u32>, Lane)>);

    impl SpanLookup for Store {
        fn span_len(&self, id: SpanId) -> Option<usize> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.1.len())
        }
        fn span_tokens(&self, id: SpanId) -> Option<&[u32]> {
            // a control lane has rows but no token vector (§6)
            self.0.iter().find(|s| s.0 == id).filter(|s| s.2 == Lane::Real).map(|s| s.1.as_slice())
        }
        fn span_lane(&self, id: SpanId) -> Option<Lane> {
            self.0.iter().find(|s| s.0 == id).map(|s| s.2)
        }
        fn span_pages(&self, id: SpanId) -> Option<usize> {
            self.span_len(id).map(|n| n / KV_BLK)
        }
        fn span_near(&self, _id: SpanId) -> Option<usize> { Some(SWA_PAGES - 1) }
    }

    fn toks(n: usize) -> Vec<u32> { (0..n as u32).collect() }

    #[test]
    fn context_digest_is_the_causal_input_not_an_identity() {
        let a = toks(64);
        assert_eq!(context_digest(&a), context_digest(&a));
        let mut shifted = vec![7];
        shifted.extend_from_slice(&a);
        assert_ne!(context_digest_at(&a, 0, 32), context_digest_at(&shifted, 1, 32));
        assert_eq!(context_digest_at(&a, 0, 64), context_digest(&a));
    }

    #[test]
    fn resolve_tiles_the_plan_into_mounts_and_writes() {
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(64)).unwrap();
        p.map(&spans, 2, 0, 0, 1).unwrap();
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.len, 4096 + 64 + 256);
        assert_eq!(r.mounts, vec![
            MountPlan { id: 1, from_page: 0, pages: 128, at: 0 },
            MountPlan { id: 2, from_page: 0, pages: 8, at: 4160 },
        ]);
        assert_eq!(r.gaps, vec![Gap { at: 4096, tokens: toks(64) }]);
        assert_eq!(r.demand(&spans, 512).full, 2, "the written run's two pages");
    }

    #[test]
    fn a_mount_lowers_the_charge() {
        let spans = Store(vec![(1, toks(4096), Lane::Real), (2, toks(256), Lane::Real)]);
        let mut p = Placement::new();
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(32)).unwrap();
        p.map(&spans, 2, 0, 0, 1).unwrap();
        let r = p.resolve(&spans).unwrap();
        assert_eq!(r.demand(&spans, 512).full, 1, "one 32-token gap is one page");
    }

    #[test]
    fn an_unaligned_mount_is_refused() {
        let spans = Store(vec![(1, toks(64), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(33)).unwrap();
        assert!(matches!(p.map(&spans, 1, 0, 0, 1), Err(ApiError::Message(_))));
        assert_eq!(p.len(), 33, "a refused step does not mutate");
    }

    #[test]
    fn a_fresh_prompt_allocates_its_whole_footprint_and_the_prefill_peak() {
        let spans = Store(vec![]);
        let mut p = Placement::new();
        p.append(&toks(1280)).unwrap();
        let r = p.resolve(&spans).unwrap();
        let d = r.demand(&spans, 512);
        assert_eq!(d.full, 40);
        assert_eq!(d.swa, 40, "the last chunk reads 32 window + 8 own pages");
        assert_eq!(seq_page_demand(1280).0, 34, "the decode footprint is smaller");
    }

    #[test]
    fn pad_steps_align_mounts_and_report_action_metrics() {
        let spans = Store(vec![(1, toks(64), Lane::Real)]);
        let mut p = Placement::new();
        p.append(&toks(19)).unwrap();
        assert_eq!(p.pad_to_page(), 13);
        p.map(&spans, 1, 0, 0, 1).unwrap();
        p.append(&toks(5)).unwrap();
        let r = p.resolve_with_pad(&spans, 199_999).unwrap();
        assert_eq!(r.len, 32 + 64 + 5);
        assert_eq!(r.padded_tokens, 13);
        assert_eq!(r.mounted_pages(), 2);
        assert_eq!(r.prefilled_tokens(), 19 + 5);
        assert_eq!(r.gaps.len(), 2);
        assert_eq!(r.gaps[0].tokens.len(), 32);
        assert!(r.gaps[0].tokens[19..].iter().all(|&t| t == 199_999));
        let full = p.tokens_with_pad(&spans, 199_999).unwrap();
        assert_eq!(full.len(), r.len);
        assert!(full[19..32].iter().all(|&t| t == 199_999));
    }
}
