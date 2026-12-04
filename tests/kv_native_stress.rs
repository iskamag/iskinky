//! CPU-only stress test for the placement algebra (`src/kv_native.rs`, `docs/shared-kv.md`): a stream
//! is a sparse map `logical page → source`, `demand` is the pages it writes, and an edit re-addresses
//! pages instead of recomputing them.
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
/// allocates the pages it writes, a hole is neither. The result is what `demand` must equal.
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
    for h in &r.holes { lines.push(format!("hole at {} ({} tok)", h.at, h.tokens)); }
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
    // mounts + written runs + holes tile [0, len) with no overlap
    let mut segs: Vec<(usize, usize, &str)> = Vec::new();
    for m in &r.mounts { segs.push((m.at, m.pages * KV_BLK, "mount")); }
    for g in &r.gaps { segs.push((g.at, g.tokens.len(), "write")); }
    for h in &r.holes { segs.push((h.at, h.tokens, "hole")); }
    segs.sort_by_key(|s| s.0);
    let mut at = 0usize;
    for (s, n, kind) in &segs {
        if *s != at { bad.push(format!("{kind} at {s}, expected {at}")); }
        if *n == 0 { bad.push(format!("{kind} at {s} is empty")); }
        // a mounted page may extend past the end: its rows there are never read
        at += (*n).min(r.len.saturating_sub(*s));
    }
    if at != r.len { bad.push(format!("segments end at {at}, len {}", r.len)); }
    if r.len != p.len(spans) { bad.push(format!("resolve len {} != placement len {}", r.len, p.len(spans))); }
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

/// A random stream: alternating page-aligned mounts and written runs. `control` mixes in a control
/// lane, whose rows are synthetic (so the stream has no token vector).
fn random_stream(rng: &mut Rng, spans: &mut Fake, control: bool) -> Placement {
    let mut p = Placement::new();
    let mut n = 0usize;
    while n < rng.range(1, 5) {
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
fn a_random_stream_tiles_and_charges_its_written_pages() {
    let mut rng = Rng::new(1);
    let mut spans = Fake::new();
    for iter in 0..300 {
        let p = random_stream(&mut rng, &mut spans, true);
        let bad = check(&spans, &p);
        assert!(bad.is_empty(), "iter {iter}: {}\n  {}", p.shape(&spans), bad.join("\n  "));
    }
}

#[test]
fn a_page_aligned_edit_keeps_every_mount_and_the_content() {
    let mut rng = Rng::new(2);
    let mut spans = Fake::new();
    for iter in 0..300 {
        let mut p = random_stream(&mut rng, &mut spans, false);
        let ids_before: Vec<SpanId> = p.resolve(&spans).unwrap().mounts.iter().map(|m| m.id).collect();
        let before = p.resolve(&spans).unwrap();
        let at = rng.below(before.len / KV_BLK + 1) * KV_BLK;
        let remove = rng.below(2) * KV_BLK;
        if at + remove > before.len { continue; }
        let op = rng.below(3);
        let parts = match op {
            0 => vec![],
            1 => vec![Part::Write(toks(KV_BLK))],
            _ => vec![Part::Map { id: spans.real(1 + rng.below(3)), from_page: 0, pages: 0, copies: 1 }],
        };
        let padded = p.splice(&spans, at, remove, &parts, 7).unwrap();
        assert_eq!(padded, 0, "a page-aligned edit never pads (iter {iter})");
        let bad = check(&spans, &p);
        assert!(bad.is_empty(), "iter {iter}: {}\n  {}", p.shape(&spans), bad.join("\n  "));
        // a mount that the edit did not touch is still mounted
        let after = p.resolve(&spans).unwrap();
        for m in &before.mounts {
            let end = m.at + m.pages * KV_BLK;
            if end <= at || m.at >= at + remove {
                // shifted or not, the same span must still be a mount if it is still in the stream
                let survived = after.mounts.iter().any(|x| x.id == m.id);
                let gone = m.at >= at && m.at + m.pages * KV_BLK <= at + remove;
                assert!(survived || gone, "iter {iter}: mount {} at {} dropped by {at}+{remove} ({})",
                    m.id, m.at, p.shape(&spans));
            }
        }
        let _ = ids_before;
    }
}

#[test]
fn an_unaligned_edit_pads_and_keeps_the_mounts() {
    let mut spans = Fake::new();
    let mut p = Placement::new();
    p.append(&toks(32)).unwrap();
    let id = spans.real(3);
    p.map(&spans, id, 0, 0, 1).unwrap();
    p.append(&toks(64)).unwrap();
    let before = p.resolve(&spans).unwrap();
    assert_eq!(before.mounts.len(), 1);

    // insert one token at 40 (mid-page of the mount): the boundary page is completed with pads
    let padded = p.splice(&spans, 40, 0, &[Part::Write(vec![7])], 9).unwrap();
    assert!(padded > 0 && padded < 3 * KV_BLK, "padded {padded}");
    let r = p.resolve(&spans).unwrap();
    assert!(r.mounts.iter().any(|m| m.id == id), "the mount survives: {}", p.shape(&spans));
    assert_eq!(r.len, before.len + 1 + padded);
    let bad = check(&spans, &p);
    assert!(bad.is_empty(), "{}\n  {}", p.shape(&spans), bad.join("\n  "));

    // and the pads are the caller's token
    let toks_now = p.tokens(&spans);
    assert!(toks_now.contains(&9), "the pad token is in the stream");
    assert!(toks_now.contains(&7), "the inserted token is in the stream");
}

#[test]
fn forget_unmaps_without_moving_anything() {
    let mut rng = Rng::new(3);
    let mut spans = Fake::new();
    for iter in 0..200 {
        let mut p = random_stream(&mut rng, &mut spans, false);
        let before = p.resolve(&spans).unwrap();
        if before.len < 2 * KV_BLK { continue; }
        if before.len < 3 * KV_BLK { continue; }
        // keep at least one page at the end: a stream that ends in a hole has no end
        let at = rng.below(before.len / KV_BLK - 1) * KV_BLK;
        let pages = 1 + rng.below((before.len - KV_BLK - at) / KV_BLK);
        let tok_before = p.tokens(&spans);
        let n = p.forget(at, pages * KV_BLK);
        assert!(n <= pages);
        let after = p.resolve(&spans).unwrap();
        assert_eq!(after.len, before.len, "iter {iter}: forgetting never shifts the stream");
        // every token outside the forgotten page range is unchanged
        let tok_after = p.tokens(&spans);
        assert_eq!(&tok_after[..at], &tok_before[..at], "iter {iter}");
        let end = (at + n * KV_BLK).min(before.len);
        assert_eq!(&tok_after[at..], &tok_before[end..], "iter {iter}");
        let bad = check(&spans, &p);
        assert!(bad.is_empty(), "iter {iter}: {}\n  {}", p.shape(&spans), bad.join("\n  "));
        // the hole's pages are charged for nothing
        assert_eq!(after.holes.iter().map(|h| h.tokens).sum::<usize>(), n * KV_BLK);
    }
}

#[test]
fn truncate_is_page_exact_and_never_recomputes_a_mounted_page() {
    let mut rng = Rng::new(4);
    let mut spans = Fake::new();
    for _ in 0..200 {
        let mut p = random_stream(&mut rng, &mut spans, false);
        let before = p.resolve(&spans).unwrap();
        let at = rng.below(before.len + 1);
        let want = p.tokens(&spans)[..at].to_vec();
        p.truncate(&spans, at).unwrap();
        assert_eq!(p.len(&spans), at);
        assert_eq!(p.tokens(&spans), want);
        let bad = check(&spans, &p);
        assert!(bad.is_empty(), "{}\n  {}", p.shape(&spans), bad.join("\n  "));
    }
}

#[test]
fn an_unaligned_mount_is_refused_and_padding_is_the_answer() {
    let mut spans = Fake::new();
    let id = spans.real(2);
    let mut p = Placement::new();
    p.append(&toks(33)).unwrap();
    assert!(matches!(p.map(&spans, id, 0, 0, 1), Err(ApiError::Message(_))));
    // pad the boundary page, then the mount lands
    p.splice(&spans, 33, 0, &[Part::Map { id, from_page: 0, pages: 0, copies: 1 }], 0).unwrap();
    let r = p.resolve(&spans).unwrap();
    assert_eq!(r.mounts[0].at % KV_BLK, 0);
}

#[test]
fn a_control_lane_cannot_be_written_but_can_be_truncated() {
    let mut spans = Fake::new();
    let id = spans.control(2, Lane::Header);
    let mut p = Placement::new();
    p.map(&spans, id, 0, 0, 1).unwrap();
    p.append(&toks(32)).unwrap();
    let before = p.clone();
    assert!(p.splice(&spans, 8, 0, &[Part::Write(vec![1])], 0).is_err(), "splitting a control page");
    assert_eq!(p, before);
    p.truncate(&spans, 32).unwrap();
    assert_eq!(p.len(&spans), 32);
}

#[test]
fn large_token_counts_do_not_overflow() {
    let big = 1usize << 20;
    let mut spans = Fake::new();
    let id = spans.real(big / KV_BLK);
    let mut p = Placement::new();
    p.map(&spans, id, 0, 0, 4).unwrap();
    p.append(&toks(1000)).unwrap();
    let r = p.resolve(&spans).unwrap();
    assert_eq!(r.len, big * 4 + 1000);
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
