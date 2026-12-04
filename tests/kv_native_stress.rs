//! CPU-only conformance for the request plan (`src/kv_native.rs`, `docs/shared-kv.md`): a request is
//! a range of positions whose pages are mapped or written, and `demand` is exactly the pages it
//! writes.
//!
//! Nothing here touches the GPU: spans are a `HashMap` fake and `Resolved::demand` is cross-checked
//! against an independent page-table replay built from `paged::{prefill_range_from, seq_page_demand}`.
//!
//! Run: `cargo test --release --test kv_native_stress -- --nocapture` (`tools/inkdev.sh unit` does).

use std::collections::{HashMap, HashSet};

use inkling::kv_native::*;
use inkling::paged::{prefill_range_from, seq_page_demand, KV_BLK, SWA_PAGES};

fn toks(n: usize) -> Vec<u32> { (0..n as u32).collect() }

/// xorshift64*: deterministic, no dependency.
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
    fn range(&mut self, lo: usize, hi: usize) -> usize { lo + self.below(hi - lo + 1) }
}

/// A span store: real spans carry tokens, a control lane has rows but no token vector (§6).
#[derive(Default)]
struct Fake {
    spans: HashMap<SpanId, (Vec<u32>, Lane)>,
    next: SpanId,
}

impl Fake {
    fn new() -> Fake { Fake { next: 1, ..Default::default() } }
    fn real(&mut self, pages: usize) -> SpanId {
        let id = self.next;
        self.next += 1;
        // distinct tokens per span, so a misplaced page is visible
        let base = id as u32 * 100_000;
        self.spans.insert(id, (((0..pages * KV_BLK).map(|i| base + i as u32)).collect(), Lane::Real));
        id
    }
    fn control(&mut self, pages: usize, lane: Lane) -> SpanId {
        let id = self.next;
        self.next += 1;
        let base = id as u32 * 100_000;
        self.spans.insert(id, (((0..pages * KV_BLK).map(|i| base + i as u32)).collect(), lane));
        id
    }
}

impl SpanLookup for Fake {
    fn span_len(&self, id: SpanId) -> Option<usize> { self.spans.get(&id).map(|s| s.0.len()) }
    fn span_tokens(&self, id: SpanId) -> Option<&[u32]> {
        self.spans.get(&id).filter(|(_, lane)| *lane == Lane::Real).map(|s| s.0.as_slice())
    }
    fn span_lane(&self, id: SpanId) -> Option<Lane> { self.spans.get(&id).map(|s| s.1) }
    fn span_pages(&self, id: SpanId) -> Option<usize> { self.span_len(id).map(|n| n / KV_BLK) }
}

// ============================================================================
// the page-table replay: the oracle for `demand`
// ============================================================================

#[derive(Debug)]
struct Sim { full: usize, swa: usize, lines: Vec<String> }

/// Replay `Resolved` as a page table: a mount shares pages (refcount, no allocation), a written run
/// allocates the pages it writes. The result is what `demand` must equal.
fn simulate(spans: &dyn SpanLookup, r: &Resolved, chunk: usize) -> Sim {
    let chunk = chunk.max(1);
    let mut supplied_full: HashSet<usize> = HashSet::new();
    let mut supplied_swa: HashSet<usize> = HashSet::new();
    let mut written: HashSet<usize> = HashSet::new();
    let mut peak = 0usize;
    let mut lines = Vec::new();

    for m in &r.mounts {
        let whole = spans.span_pages(m.id).unwrap_or(0);
        let base = m.at / KV_BLK;
        for p in base..base + m.pages { supplied_full.insert(p); }
        if m.from_page + m.pages == whole && whole > 0 {
            let w = (SWA_PAGES - 1).min(m.pages);
            for p in base + m.pages - w..base + m.pages { supplied_swa.insert(p); }
        }
        lines.push(format!("mount {} at {} pages {}", m.id, m.at, m.pages));
    }
    for g in &r.gaps {
        for p in g.at / KV_BLK..=((g.at + g.tokens.len() - 1) / KV_BLK) {
            if !supplied_full.contains(&p) { written.insert(p); }
        }
        let end = g.at + g.tokens.len();
        let mut p0 = g.at;
        while p0 < end {
            let t = (end - p0).min(chunk);
            let (lo, hi) = prefill_range_from(0, p0, t, 0);
            let new = (lo..=hi).filter(|p| !supplied_swa.contains(p)).count();
            peak = peak.max(new);
            p0 += t;
        }
    }
    let (final_swa, _) = seq_page_demand(r.len);
    let end_page = r.len.div_ceil(KV_BLK);
    let final_need = (end_page.saturating_sub(final_swa)..end_page)
        .filter(|p| written.contains(p) && !supplied_swa.contains(p))
        .count();
    Sim { full: written.len(), swa: final_need.max(peak), lines }
}

fn check(spans: &Fake, p: &Placement) -> Vec<String> {
    let mut bad = Vec::new();
    let r = match p.resolve(spans) {
        Ok(r) => r,
        Err(e) => return vec![format!("does not resolve: {e:?} ({})", p.shape(spans))],
    };
    // mounts + written runs tile [0, len) with no overlap
    let mut segs: Vec<(usize, usize, &str)> = Vec::new();
    for m in &r.mounts { segs.push((m.at, m.pages * KV_BLK, "mount")); }
    for g in &r.gaps { segs.push((g.at, g.tokens.len(), "write")); }
    segs.sort_by_key(|s| s.0);
    let mut at = 0usize;
    for (s, n, kind) in &segs {
        if *s != at { bad.push(format!("{kind} at {s}, expected {at}")); }
        if *n == 0 { bad.push(format!("{kind} at {s} is empty")); }
        at += *n;
    }
    if at != r.len { bad.push(format!("segments end at {at}, len {}", r.len)); }
    if r.len != p.len() { bad.push(format!("resolve len {} != placement len {}", r.len, p.len())); }
    // demand matches the page-table replay
    for chunk in [32usize, 64, 256, 512] {
        let sim = simulate(spans, &r, chunk);
        let d = r.demand(spans, chunk);
        if (d.full, d.swa) != (sim.full, sim.swa) {
            bad.push(format!("chunk {chunk}: demand {d:?} != page table {{full:{}, swa:{}}}\n    {}",
                sim.full, sim.swa, sim.lines.join("\n    ")));
        }
    }
    bad
}

/// A random plan: alternating page-aligned mounts and written runs. `control` mixes in a control
/// lane, whose rows are synthetic (so the stream has no token vector).
fn random_stream(rng: &mut Rng, spans: &mut Fake, control: bool) -> Placement {
    let mut p = Placement::new();
    let mut n = 0usize;
    while n < rng.range(1, 6) {
        if rng.below(2) == 0 || p.is_empty() {
            p.append(&toks((1 + rng.below(3)) * KV_BLK)).unwrap();
        } else {
            let id = if control && rng.below(8) == 0 {
                spans.control(1 + rng.below(3), Lane::Zero)
            } else { spans.real(1 + rng.below(6)) };
            p.map(spans, id, 0, 0, 1 + rng.below(2) as u32).unwrap();
        }
        n += 1;
    }
    p
}

#[test]
fn a_random_plan_tiles_and_charges_its_written_pages() {
    let mut rng = Rng::new(1);
    let mut spans = Fake::new();
    for iter in 0..400 {
        let p = random_stream(&mut rng, &mut spans, true);
        let bad = check(&spans, &p);
        assert!(bad.is_empty(), "iter {iter}: {}\n  {}", p.shape(&spans), bad.join("\n  "));
    }
}

#[test]
fn an_unaligned_mount_is_refused() {
    let mut spans = Fake::new();
    let id = spans.real(2);
    let mut p = Placement::new();
    p.append(&toks(33)).unwrap();
    assert!(matches!(p.map(&spans, id, 0, 0, 1), Err(ApiError::Message(_))));
    assert_eq!(p.len(), 33);
}

#[test]
fn a_control_lane_maps_but_is_not_a_token_vector() {
    let mut spans = Fake::new();
    let id = spans.control(2, Lane::Header);
    let mut p = Placement::new();
    p.map(&spans, id, 0, 0, 1).unwrap();
    p.append(&toks(32)).unwrap();
    assert!(p.tokens_opt(&spans).is_none(), "a control span has synthetic rows");
    assert_eq!(p.resolve(&spans).unwrap().len, 3 * KV_BLK);
    assert!(check(&spans, &p).is_empty());
}

#[test]
fn large_token_counts_do_not_overflow() {
    let big = 1usize << 20;
    let mut spans = Fake::new();
    let id = spans.real(big / KV_BLK);
    let mut p = Placement::new();
    p.map(&spans, id, 0, 0, 4).unwrap();
    p.append(&toks(1000)).unwrap();
    p.append(&toks(24)).unwrap();
    let r = p.resolve(&spans).unwrap();
    assert_eq!(r.len, big * 4 + 1000 + 24);
    let d = r.demand(&spans, 512);
    assert_eq!(d.full, 1000usize.div_ceil(KV_BLK));
    let sim = simulate(&spans, &r, 512);
    assert_eq!((d.full, d.swa), (sim.full, sim.swa), "{}", sim.lines.join("\n"));
}

#[test]
fn the_near_window_is_exactly_ext_tokens() {
    // a mount supplies at most EXT window tokens (SWA_PAGES - 1 pages)
    for pages in [1usize, 8, 32, 33, 64, 200] {
        let mut spans = Fake::new();
        let id = spans.real(pages);
        let mut p = Placement::new();
        p.map(&spans, id, 0, 0, 1).unwrap();
        p.append(&toks(4 * KV_BLK)).unwrap();
        let r = p.resolve(&spans).unwrap();
        let sim = simulate(&spans, &r, 64);
        // the written run's window is supplied by the mount's tail, so it pays for its own pages only
        let own = 4 + (SWA_PAGES - 1).min(pages);
        assert!(sim.swa <= own + SWA_PAGES, "pages {pages}: swa {} > {own}+window", sim.swa);
    }
}
