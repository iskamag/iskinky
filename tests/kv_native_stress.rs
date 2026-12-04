//! CPU-only stress test for the KV-native placement algebra (`src/kv_native.rs`, `docs/shared-kv.md`
//! §2-§7). Nothing here touches the GPU: spans are a `HashMap` fake and `Resolved::demand` is
//! cross-checked against an independent page-table simulator built from `paged::{PageFreelist,
//! prefill_range_from, seq_page_demand}`.
//!
//! Run: `cargo test --release --test kv_native_stress -- --nocapture`
//!
//! Every randomised failure is printed with the exact input (the spec, which is replayable), the
//! actual number and the simulator's page trace.
//!
//! What holds, and is pinned here:
//!
//! 1. `resolve` partitions the stream into ordered, non-overlapping mounts and gaps whose content is
//!    the placement's own token vector.
//! 2. `demand` is the pages a gap writes (each page counted once, however many gaps touch it), with
//!    the transient prefill peak as the SWA bound — reproduced exactly by the simulator.
//! 3. A mount is page-addressed: `resolve` refuses a mount off a page boundary, and `splice` refuses
//!    an edit the page table cannot express (a mid-page split of a mount, or a net shift off whole
//!    pages when a mount follows), leaving the placement intact. A splice that is accepted preserves
//!    content and keeps every mount before `at`.
//! 4. `splice` is an *insert*: an inserted span is a second mount (adjacent identical mounts merge
//!    into one `gain`), never a no-op.
//! 5. `context_digest_at` is the digest of the causal prefix through the span's end, so a zero-length
//!    span at `s` hashes `causal[..s]`.

use std::collections::{HashMap, HashSet};

use inkling::engine::EXT;
use inkling::kv_native::*;
use inkling::paged::{prefill_range_from, seq_page_demand, KV_BLK, SWA_PAGES};

// ============================================================================
// shared helpers
// ============================================================================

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
    fn chance(&mut self, pct: usize) -> bool { self.below(100) < pct }
    /// a page-aligned length
    fn pages(&mut self, lo: usize, hi: usize) -> usize { self.range(lo, hi) * KV_BLK }
}

// ============================================================================
// the fake span store
// ============================================================================

/// A fake span store: `HashMap` keyed by id. A control lane (Zero/Header) has a length and pages but
/// no token vector, which is the `SpanLookup` contract §6 relies on.
#[derive(Default)]
struct Fake {
    spans: HashMap<SpanId, Span>,
    next: SpanId,
}

struct Span { len: usize, lane: Lane, toks: Vec<u32> }

fn control_id(id: SpanId) -> SpanId { 1u64 << 40 | id }

impl Fake {
    fn new() -> Fake { Fake { next: 1, ..Default::default() } }
    fn real(&mut self, n: usize) -> SpanId {
        assert!(n % KV_BLK == 0 && n > 0, "a shared span is page aligned");
        let id = self.next;
        self.next += 1;
        self.spans.insert(id, Span { len: n, lane: Lane::Real, toks: toks(n) });
        id
    }
    fn control(&mut self, n: usize, lane: Lane) -> SpanId {
        assert!(lane != Lane::Real && n % KV_BLK == 0 && n > 0);
        let id = control_id(self.next);
        self.next += 1;
        self.spans.insert(id, Span { len: n, lane, toks: Vec::new() });
        id
    }
}

impl SpanLookup for Fake {
    fn span_len(&self, id: SpanId) -> Option<usize> { self.spans.get(&id).map(|s| s.len) }
    fn span_tokens(&self, id: SpanId) -> Option<&[u32]> {
        self.spans.get(&id).filter(|s| !s.toks.is_empty()).map(|s| s.toks.as_slice())
    }
    fn span_lane(&self, id: SpanId) -> Option<Lane> { self.spans.get(&id).map(|s| s.lane) }
    fn span_pages(&self, id: SpanId) -> Option<usize> { self.span_len(id).map(|n| n / KV_BLK) }
}

// ============================================================================
// generators (captured as `(seed, spec)` so any failure is replayable exactly)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Sp {
    Inline(usize),
    /// stub index into the store, gain
    Mount(usize, usize),
}

/// A placement spec: parts and the stub spans they mount (`stubs[i] = (token length, lane)`).
#[derive(Clone, Debug)]
struct Gen { parts: Vec<Sp>, stubs: Vec<(usize, Lane)> }

impl Gen {
    fn new() -> Gen { Gen { parts: Vec::new(), stubs: Vec::new() } }

    /// The placement of this spec, and the store its stub indices name.
    fn materialise(&self, store: &mut Fake) -> (Placement, Vec<SpanId>) {
        let ids: Vec<SpanId> = self.stubs.iter().map(|&(n, lane)| {
            if lane == Lane::Real { store.real(n) } else { store.control(n, lane) }
        }).collect();
        let mut p = Placement::new();
        for part in &self.parts {
            match *part {
                Sp::Inline(n) => p.append(&toks(n)),
                Sp::Mount(stub, gain) => p.parts.push(Part::Span { id: ids[stub], gain }),
            }
        }
        (p, ids)
    }

    fn len(&self) -> usize {
        self.parts.iter().map(|p| match *p {
            Sp::Inline(n) => n,
            Sp::Mount(stub, gain) => self.stubs[stub].0 * gain,
        }).sum()
    }

    /// Drop parts while `fails` still fails; also shrink inline runs. Returns the smallest spec.
    fn minimise(&self, mut fails: impl FnMut(&Gen) -> Option<String>) -> (Gen, String) {
        let mut best = self.clone();
        let mut msg = fails(&best).unwrap_or_default();
        loop {
            let mut improved = false;
            for i in 0..best.parts.len() {
                let mut cand = best.clone();
                cand.parts.remove(i);
                if cand.parts.is_empty() { continue; }
                if let Some(m) = fails(&cand) { best = cand; msg = m; improved = true; break; }
            }
            for i in 0..best.parts.len() {
                if let Sp::Inline(n) = best.parts[i] {
                    if n > KV_BLK {
                        best.parts[i] = Sp::Inline(KV_BLK);
                        improved = true;
                    }
                }
            }
            if !improved { break; }
        }
        (best, msg)
    }

    /// `Placement: Debug` has no stub names, so a failing placement prints as this spec.
    fn show(&self) -> String {
        let parts: Vec<String> = self.parts.iter().map(|p| match p {
            Sp::Inline(n) => format!("Inline({n})"),
            Sp::Mount(s, g) => {
                let (n, lane) = self.stubs[*s];
                format!("Span{{stub:{s} len:{n} {} gain:{g}}}", lane.label())
            }
        }).collect();
        format!("parts=[{}]", parts.join(", "))
    }
}

// ============================================================================
// brute-force demand simulator
// ============================================================================

#[derive(Debug)]
struct SimTrace { full: usize, swa: usize, lines: Vec<String> }

fn simulate(spans: &dyn SpanLookup, r: &Resolved, chunk: usize, grow: usize) -> SimTrace {
    simulate_policy(spans, r, chunk, grow)
}

/// A page-table replay of `Resolved` under the store's rule: a mount *shares* its pages (a refcount,
/// zero allocations); a gap *writes* its pages. The reported numbers are what `Resolved::demand`
/// must equal: the gap's full pages and `max(prefill peak, final-window need)` SWA pages. `grow`
/// records decode steps in the trace but is not part of the placement's demand.
fn simulate_policy(spans: &dyn SpanLookup, r: &Resolved, chunk: usize, grow: usize) -> SimTrace {
    let chunk = chunk.max(1);
    let mut supplied_full: HashSet<usize> = HashSet::new();
    let mut supplied_swa: HashSet<usize> = HashSet::new();
    let mut owned_full: HashSet<usize> = HashSet::new();
    let mut owned_swa: HashSet<usize> = HashSet::new();
    let mut peak_swa_new = 0usize;
    let mut lines = Vec::new();

    let mut events: Vec<(usize, bool, usize)> = Vec::new();
    for (i, m) in r.mounts.iter().enumerate() { events.push((m.at, true, i)); }
    for (i, g) in r.gaps.iter().enumerate() { events.push((g.at, false, i)); }
    events.sort_by_key(|e| e.0);

    for (at, is_mount, idx) in events {
        if is_mount {
            let m = r.mounts[idx];
            let whole = spans.span_pages(m.id).unwrap_or(0);
            let np = m.pages;
            let base = at / KV_BLK;
            let end = base + np * m.gain;
            for p in base..end { supplied_full.insert(p); }
            if m.from_page + np == whole && whole > 0 {
                let w = (SWA_PAGES - 1).min(np * m.gain);
                for p in end - w..end { supplied_swa.insert(p); }
            }
            let w = (SWA_PAGES - 1).min(np * m.gain);
            lines.push(format!("mount id={} at={at} pages {base}..{end} (shared, window {w} pages)", m.id));
            continue;
        }
        let g = &r.gaps[idx];
        let end = at + g.tokens.len();
        let mut fp = Vec::new();
        for p in at / KV_BLK..=(end - 1) / KV_BLK {
            if !supplied_full.contains(&p) && owned_full.insert(p) { fp.push(p); }
        }
        let mut p0 = at;
        let mut trace = String::new();
        while p0 < end {
            let t = (end - p0).min(chunk);
            let (lo, hi) = prefill_range_from(0, p0, t, 0);
            let mut new = 0usize;
            for p in lo..=hi {
                if supplied_swa.contains(&p) { continue; }
                new += 1;
                owned_swa.insert(p);
            }
            peak_swa_new = peak_swa_new.max(new);
            trace.push_str(&format!(" [{p0}+{t})->swa {lo}..={hi} new {new}"));
            p0 += t;
        }
        lines.push(format!("gap at={at} len={} full+{fp:?} |{trace}", g.tokens.len()));
    }
    let final_swa = seq_page_demand(r.len).0;
    let end_page = r.len.div_ceil(KV_BLK);
    let supplied_final = (end_page.saturating_sub(final_swa)..end_page).filter(|p| supplied_swa.contains(p)).count();
    let final_need = final_swa.saturating_sub(supplied_final);
    let swa = peak_swa_new.max(final_need);
    if grow > 0 { lines.push(format!("({grow} decode steps are not part of demand)")); }
    lines.push(format!("simulator: full {} swa {}", owned_full.len(), swa));
    SimTrace { full: owned_full.len(), swa, lines }
}

fn resolve_or_fail(spans: &dyn SpanLookup, p: &Placement) -> Resolved {
    p.resolve(spans).unwrap_or_else(|e| panic!("resolve rejected a well-formed placement ({e:?})"))
}

// ============================================================================
// 1. resolve: mounts + gaps partition [0, len)
// ============================================================================

/// Structural failures of one resolve. Split out so each test decides which classes fail it.
#[derive(Default)]
struct ResolveCheck {
    partition: Vec<String>,
    misaligned: Vec<String>,
}

fn check_resolve(spans: &Fake, p: &Placement) -> ResolveCheck {
    let mut out = ResolveCheck::default();
    let r = resolve_or_fail(spans, p);
    let mut segs: Vec<(usize, usize, &str, usize)> = Vec::new();
    for (i, m) in r.mounts.iter().enumerate() {
        segs.push((m.at, spans.span_len(m.id).expect("mount of an unknown span") * m.gain, "mount", i));
    }
    for (i, g) in r.gaps.iter().enumerate() { segs.push((g.at, g.tokens.len(), "gap", i)); }
    segs.sort_by_key(|s| s.0);
    let mut expect = 0usize;
    for &(at, n, kind, i) in &segs {
        if at != expect { out.partition.push(format!("{kind}[{i}] at {at}, expected {expect}")); }
        if n == 0 { out.partition.push(format!("{kind}[{i}] is empty")); }
        expect = at.saturating_add(n);
    }
    if expect != r.len { out.partition.push(format!("partition ends {expect}, len {}", r.len)); }
    if r.len != p.len(spans) { out.partition.push(format!("resolve len {} != placement len {}", r.len, p.len(spans))); }
    // the mount + gap content is exactly the placement's token vector (a control lane has no
    // tokens, so it is excluded on both sides)
    if r.mounts.iter().all(|m| spans.span_lane(m.id) == Some(Lane::Real)) {
    let mut flat = Vec::with_capacity(r.len);
    for &(_, _, kind, i) in &segs {
        match kind {
            "gap" => flat.extend_from_slice(&r.gaps[i].tokens),
            _ => {
                let m = r.mounts[i];
                let t = spans.span_tokens(m.id).unwrap();
                for _ in 0..m.gain { flat.extend_from_slice(t); }
            }
        }
    }
    if flat != p.tokens(spans) { out.partition.push("resolved content != placement tokens".into()); }
    }
    // a mount is page aligned and does not overlap the next one
    for (i, m) in r.mounts.iter().enumerate() {
        if m.at % KV_BLK != 0 { out.misaligned.push(format!("mount id={} at {} is not page aligned", m.id, m.at)); }
        if m.gain == 0 { out.partition.push(format!("mount {i} gain 0")); }
        let n = spans.span_len(m.id).unwrap() * m.gain;
        if let Some(next) = r.mounts.get(i + 1) { if m.at + n > next.at { out.partition.push(format!("mounts {i}/{} overlap", i + 1)); } }
    }
    out
}

/// Random specs for the partition test: inline runs and page-aligned real spans, and *sometimes* a
/// control lane (a control lane mount is legal, §6). Every inline run is whole pages, so every mount
/// lands on a page boundary.
fn aligned_spec(rng: &mut Rng, control: bool) -> Gen {
    let seed = rng.next();
    let mut g = Gen::new();
    let mut r = Rng::new(seed);
    let n = r.range(1, 7);
    let ctx = 64 * 1024;
    let mut total = 0;
    while g.parts.len() < n && total < ctx {
        if g.parts.is_empty() || r.chance(45) {
            let len = r.pages(1, 3);
            g.parts.push(Sp::Inline(len));
            total += len;
        } else {
            let pages = r.range(1, 200);
            let lane = if control && r.chance(15) {
                if r.chance(50) { Lane::Zero } else { Lane::Header }
            } else { Lane::Real };
            g.stubs.push((pages * KV_BLK, lane));
            let gain = r.range(1, 4);
            g.parts.push(Sp::Mount(g.stubs.len() - 1, gain));
            total += pages * KV_BLK * gain;
        }
    }
    g
}

#[test]
fn resolve_partitions_the_stream() {
    let mut rng = Rng::new(1);
    let mut bad = Vec::new();
    let mut control_mounts = 0usize;
    for iter in 0..500 {
        let g = aligned_spec(&mut rng, true);
        let mut store = Fake::new();
        let (p, _) = g.materialise(&mut store);
        let c = check_resolve(&store, &p);
        control_mounts += p.resolve(&store).unwrap().mounts.iter()
            .filter(|m| store.span_lane(m.id) != Some(Lane::Real)).count();
        bad.extend(c.partition.into_iter().map(|m| format!("iter {iter}: {m}\n  {}", g.show())));
        bad.extend(c.misaligned.into_iter().map(|m| format!("iter {iter}: {m}\n  {}", g.show())));
    }
    assert!(control_mounts > 0, "the generator produced no control-lane mount");
    assert!(bad.is_empty(), "{} failures, first:\n{}", bad.len(), bad[0]);
}

#[test]
fn resolve_rejects_malformed_placements() {
    let mut s = Fake::new();
    let id = s.real(64);
    let mut p = Placement::new();
    p.parts.push(Part::Written(vec![]));
    assert_eq!(p.resolve(&s).unwrap_err(), ApiError::EmptyPart, "an empty inline is not a gap");
    let mut p = Placement::new();
    p.parts.push(Part::Span { id, gain: 0 });
    assert_eq!(p.resolve(&s).unwrap_err(), ApiError::EmptyPart, "gain 0");
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: id + 99, gain: 1 });
    assert_eq!(p.resolve(&s).unwrap_err(), ApiError::UnknownSpan(id + 99));
    // control lanes mount with a length and no token vector
    let z = s.control(64, Lane::Zero);
    let h = s.control(128, Lane::Header);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: z, gain: 1 });
    p.parts.push(Part::Span { id: h, gain: 2 });
    let r = p.resolve(&s).unwrap();
    assert_eq!(r.len, 320);
    assert_eq!(r.tokens_flat(&s), None, "span_tokens yields no tokens for a control lane");
}

/// Helper trait so the control-lane assertion reads naturally.
trait FlatTokens { fn tokens_flat(&self, spans: &dyn SpanLookup) -> Option<Vec<u32>>; }

impl FlatTokens for Resolved {
    fn tokens_flat(&self, spans: &dyn SpanLookup) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        for &(at, _, kind, i) in &self.by_at(spans) {
            match kind {
                "gap" => out.extend_from_slice(&self.gaps[i].tokens),
                _ => {
                    let m = self.mounts[i];
                    let t = spans.span_tokens(m.id)?;
                    let _ = at;
                    for _ in 0..m.gain { out.extend_from_slice(t); }
                }
            }
        }
        Some(out)
    }
}

trait ByAt { fn by_at(&self, spans: &dyn SpanLookup) -> Vec<(usize, usize, &'static str, usize)>; }

impl ByAt for Resolved {
    fn by_at(&self, spans: &dyn SpanLookup) -> Vec<(usize, usize, &'static str, usize)> {
        let mut segs: Vec<(usize, usize, &'static str, usize)> = Vec::new();
        for (i, m) in self.mounts.iter().enumerate() {
            segs.push((m.at, spans.span_len(m.id).unwrap_or(0) * m.gain, "mount", i));
        }
        for (i, g) in self.gaps.iter().enumerate() { segs.push((g.at, g.tokens.len(), "gap", i)); }
        segs.sort_by_key(|s| s.0);
        segs
    }
}

#[test]
fn resolve_refuses_a_mount_off_a_page_boundary() {
    // §4: a mount is a page-table write, so it starts on a page boundary. A written run before it
    // that ends mid-page has no expressible mount; the caller must write those rows instead.
    let mut s = Fake::new();
    let id = s.real(64);
    let mut p = Placement::new();
    p.append(&toks(33));
    p.parts.push(Part::Span { id, gain: 1 });
    match p.resolve(&s) {
        Err(ApiError::Message(m)) => assert!(m.contains("page boundary"), "unexpected message: {m}"),
        other => panic!("a mount at 33 was not refused: {other:?}"),
    }
    // one token earlier the page table can express it: mount at 32, the run's own page is written
    p.parts[0] = Part::Written(toks(32));
    let r = p.resolve(&s).unwrap();
    assert_eq!(r.mounts[0].at, 32);
    assert_eq!(r.demand(&s, 512).full, 1, "only the gap's page is allocated");
}

// ============================================================================
// 2. demand against the brute-force simulator
// ============================================================================

fn demand_mismatch(spans: &Fake, r: &Resolved, chunk: usize, grow: usize) -> Option<(Demand, SimTrace)> {
    let d = r.demand(spans, chunk);
    let sim = simulate(spans, r, chunk, grow);
    (d.full != sim.full || d.swa != sim.swa).then_some((d, sim))
}

fn replay(g: &Gen, chunk: usize, grow: usize) -> Option<String> {
    let mut store = Fake::new();
    let (p, _) = g.materialise(&mut store);
    let r = p.resolve(&store).ok()?;
    demand_mismatch(&store, &r, chunk, grow).map(|(d, sim)| format!(
        "placement {} len={} chunk={chunk} grow={grow}\n  actual=demand()  {{full:{}, swa:{}}}\n  expected=simulator {{full:{}, swa:{}}}\n  page trace:\n    {}",
        g.show(), r.len, d.full, d.swa, sim.full, sim.swa, sim.lines.join("\n    ")))
}

/// Random specs whose every mount is page aligned (inline runs are whole pages) and real.
fn demand_spec(rng: &mut Rng, ctx: usize) -> Gen {
    let seed = rng.next();
    let mut g = Gen::new();
    let mut r = Rng::new(seed);
    let n = r.range(1, 6);
    let mut total = 0;
    while g.parts.len() < n && total < ctx {
        if g.parts.is_empty() || r.chance(50) {
            let len = r.pages(1, 3);
            g.parts.push(Sp::Inline(len));
            total += len;
        } else {
            // real spans only: a control lane's rows are synthetic, so it can supply its own
            // length but never another span's page (see `demand_spans_only_their_own_pages`)
            let pages = r.range(1, 160);
            g.stubs.push((pages * KV_BLK, Lane::Real));
            let gain = r.range(1, 4);
            g.parts.push(Sp::Mount(g.stubs.len() - 1, gain));
            total += pages * KV_BLK * gain;
        }
    }
    g
}

#[test]
fn demand_matches_the_prefill_simulation() {
    let mut rng = Rng::new(2);
    let mut bad = Vec::new();
    let mut compared = 0usize;
    let mut first: Option<(Gen, usize)> = None;
    for iter in 0..400 {
        let ctx = if iter % 4 == 0 { 8 * KV_BLK } else { 6000 };
        let g = demand_spec(&mut rng, ctx);
        for chunk in [32usize, 64, 256, 512] {
            compared += 1;
            if let Some(msg) = replay(&g, chunk, 0) {
                if first.is_none() { first = Some((g.clone(), chunk)); }
                bad.push(msg);
            }
        }
    }
    if let Some((g, chunk)) = first {
        let (_, msg) = g.minimise(|g| replay(g, chunk, 0));
        panic!("{} of {compared} demand comparisons disagree. Minimised repro ({}): {msg}",
            bad.len(), g.show());
    }
    assert!(compared > 1000, "only {compared} comparisons");
}

/// `demand.swa` is the transient peak of the prefill chunks, not the final decode window: a fresh
/// 1280-token prompt at chunk 512 maps 40 live SWA pages mid-prefill while its decode footprint is
/// 34 (`AdmissionTracker::prefill_swa_extra` adds exactly that gap).
#[test]
fn demand_is_the_transient_peak_not_the_final_window() {
    let mut rng = Rng::new(3);
    let mut bad = Vec::new();
    let mut first: Option<(Gen, usize)> = None;
    for iter in 0..300 {
        let ctx = if iter % 3 == 0 { 12 * KV_BLK } else { 3000 };
        let g = demand_spec(&mut rng, ctx);
        for chunk in [32usize, 64, 256, 512] {
            let grow = (SWA_PAGES + chunk.div_ceil(KV_BLK)) * KV_BLK + KV_BLK;
            if let Some(msg) = replay(&g, chunk, grow) {
                if first.is_none() { first = Some((g.clone(), chunk)); }
                bad.push(msg);
            }
        }
    }
    if let Some((g, chunk)) = first {
        let grow = (SWA_PAGES + chunk.div_ceil(KV_BLK)) * KV_BLK + KV_BLK;
        let (_, msg) = g.minimise(|g| replay(g, chunk, grow));
        panic!("{} comparisons disagree. Minimised repro: {msg}", bad.len());
    }
}

#[test]
fn the_simulator_is_sound() {
    // The simulator's own axes (it is the oracle for `demand`): a gap's full-attention pages are the
    // same for any prefill chunk, and a gap's SWA pages stay within EXT + its own chunk. Without these
    // a `full` disagreement between `demand` and the simulator could be blamed on the simulator.
    let mut rng = Rng::new(8);
    let mut seen = 0usize;
    for iter in 0..300 {
        let g = demand_spec(&mut rng, if iter % 3 == 0 { 8 * KV_BLK } else { 3000 });
        let mut store = Fake::new();
        let (p, _) = g.materialise(&mut store);
        let r = resolve_or_fail(&store, &p);
        let first = simulate(&store, &r, 32, 0);
        for chunk in [64usize, 128, 256] {
            let sim = simulate(&store, &r, chunk, 0);
            assert_eq!(first.full, sim.full, "full must not depend on chunk {chunk}: {}", g.show());
            // a gap's SWA pages stay within EXT + its own chunk (+1 slack table slot, +1 final-window
            // boundary page)
            assert!(sim.swa <= EXT.div_ceil(KV_BLK) + chunk.div_ceil(KV_BLK) + 2,
                "gap SWA over the window+chunk bound at chunk {chunk} ({}): {}", sim.swa, g.show());
        }
        seen += 1;
    }
    assert!(seen > 200, "only {seen} placements");
}

#[test]
fn demand_invariants() {
    // all mounts, no gaps: nothing to compute, nothing to allocate
    let mut s = Fake::new();
    let a = s.real(4096);
    let b = s.real(256);
    let z = s.control(512, Lane::Zero);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: a, gain: 1 });
    p.parts.push(Part::Span { id: z, gain: 2 });
    p.parts.push(Part::Span { id: b, gain: 1 });
    let r = p.resolve(&s).unwrap();
    for chunk in [32, 64, 512, 4096] {
        assert_eq!(r.demand(&s, chunk), Demand { full: 0, swa: 0 }, "all-mount placement @{chunk}");
    }
    assert_eq!(simulate(&s, &r, 512, 0).full, 0);

    // a placement that is one gap IS a fresh prompt; the closest engine analogue is
    // `AdmissionTracker::prefill_swa_extra`'s peak, `swa_pages(chunk)`, floored by nothing
    for &len in &[1usize, 31, 32, 33, 34, 1056, 1057, 1058, 1280, 4096] {
        for chunk in [32, 64, 256, 512, 4096] {
            let s = Fake::new();
            let mut p = Placement::new();
            p.append(&vec![1u32; len]);
            let r = p.resolve(&s).unwrap();
            let d = r.demand(&s, chunk);
            assert_eq!(d.full, len.div_ceil(KV_BLK), "full @len={len}");
            // largest page span a single chunk reads: the EXT window plus the chunk's own pages,
            // clipped to the prompt; floored at the final decode window
            let mut expect = seq_page_demand(len).0;
            let mut p0 = 0;
            while p0 < len {
                let t = (len - p0).min(chunk);
                let (lo, hi) = prefill_range_from(0, p0, t, 0);
                expect = expect.max(hi - lo + 1);
                p0 += t;
            }
            assert_eq!(d.swa, expect, "swa @len={len} chunk={chunk}");
        }
    }

    // gain repeats the same pages
    let mut s = Fake::new();
    let a = s.real(1024);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: a, gain: 2 });
    p.append(&vec![7u32; 32]);
    let r = p.resolve(&s).unwrap();
    assert_eq!(r.len, 2080);
    assert_eq!(r.mounts, vec![MountPlan { id: a, from_page: 0, pages: s.span_pages(a).unwrap(), at: 0, gain: 2 }]);
    assert_eq!(r.demand(&s, 512).full, 1, "only the gap's own page is new");
}

#[test]
fn a_mount_lowers_the_charge() {
    // Monotonicity: replacing a page-aligned gap with a Zero mount of the same length cannot raise
    // the allocation (the rows become synthetic, but the pages are still supplied).
    let mut rng = Rng::new(4);
    let mut checked = 0usize;
    let mut bad = Vec::new();
    for _ in 0..300 {
        let g = demand_spec(&mut rng, 1200);
        let mut store = Fake::new();
        let (p, _) = g.materialise(&mut store);
        let r = resolve_or_fail(&store, &p);
        let d0 = r.demand(&store, 256);
        let Some(gap) = r.gaps.first() else { continue };
        if gap.at % KV_BLK != 0 { continue; }
        let n = gap.tokens.len().div_ceil(KV_BLK) * KV_BLK;
        let z = store.control(n, Lane::Zero);
        // rebuild the placement with that gap replaced
        let mut q = Placement::new();
        let mut done = false;
        for part in &p.parts {
            match part {
                Part::Written(t) if !done && t == &gap.tokens => { q.parts.push(Part::Span { id: z, gain: 1 }); done = true; }
                other => q.parts.push(other.clone()),
            }
        }
        if !done { continue; }
        let rq = q.resolve(&store).unwrap();
        let d1 = rq.demand(&store, 256);
        if d1.full > d0.full { bad.push(format!("full rose {} -> {}: {}", d0.full, d1.full, g.show())); }
        checked += 1;
    }
    assert!(bad.is_empty(), "{} failures, first: {}", bad.len(), bad[0]);
    assert!(checked > 20, "only {checked} monotonicity cases");
}

// ============================================================================
// 3. splice
// ============================================================================

/// `old[..at] ++ flatten(parts) ++ old[at+remove..]`, with control lanes contributing no tokens.
fn expected_tokens_ordered(spans: &Fake, p: &Placement, at: usize, remove: usize, parts: &[Part]) -> Vec<u32> {
    let old = p.tokens(spans);
    let mut out = old[..at].to_vec();
    for part in parts {
        match part {
            Part::Written(t) => out.extend_from_slice(t),
            Part::Span { id, gain } => {
                if let Some(t) = spans.span_tokens(*id) { for _ in 0..*gain { out.extend_from_slice(t); } }
            }
            Part::SpanRange { id, from_page, pages, gain } => {
                if let Some(t) = spans.span_tokens(*id) {
                    let lo = (*from_page * KV_BLK).min(t.len());
                    let hi = if *pages == 0 { t.len() } else { ((*from_page + *pages) * KV_BLK).min(t.len()) };
                    for _ in 0..*gain { out.extend_from_slice(&t[lo..hi]); }
                }
            }
        }
    }
    out.extend_from_slice(&old[at + remove..]);
    out
}

fn canonical_issue(p: &Placement) -> Option<String> {
    for w in p.parts.windows(2) {
        if matches!((&w[0], &w[1]), (Part::Written(_), Part::Written(_))) { return Some("adjacent inline runs".into()); }
    }
    for part in &p.parts {
        match part {
            Part::Written(t) if t.is_empty() => return Some("empty inline".into()),
            Part::Span { gain: 0, .. } => return Some("gain 0".into()),
            _ => {}
        }
    }
    None
}

/// One edit: the point it lands on, what it removes, what it inserts (a written run of `write`
/// tokens and a fresh mount).
#[derive(Debug, Clone)]
struct Edit { at: usize, remove: usize, write: usize, mount: bool }

impl Edit {
    /// Tokens the inserted parts contribute.
    fn ins(&self, mount_len: usize) -> usize { self.write + if self.mount { mount_len } else { 0 } }
}

/// The stream the layout describes, by identity. Only edits at or after a visitor's end shift it, so
/// every visitor before the first such edit keeps its range.
#[derive(Clone, Debug)]
struct Layout {
    gen: Gen,
    visitors: Vec<(usize, usize, Option<usize>)>,
    /// candidates that are in the stream in this order, the latest last
    edits: Vec<Edit>,
}

/// `page_tail` makes the last part a whole page. Every inline run is whole pages, so every mount of
/// the layout starts on a page boundary.
fn random_layout(rng: &mut Rng, page_tail: bool) -> Layout {
    let seed = rng.next();
    let mut r = Rng::new(seed);
    let mut gen = Gen::new();
    let mut visitors = Vec::new();
    let mut at = 0;
    let n = r.range(2, 5);
    for i in 0..n {
        if i % 2 == 0 {
            let last = i + 1 == n;
            let len = if last && page_tail { KV_BLK } else { r.pages(1, 2) };
            gen.parts.push(Sp::Inline(len));
            visitors.push((at, len, None));
            at += len;
        } else {
            let stub = gen.stubs.len();
            gen.stubs.push((r.range(1, 6) * KV_BLK, Lane::Real));
            let gain = r.range(1, 3);
            gen.parts.push(Sp::Mount(stub, gain));
            visitors.push((at, gen.stubs[stub].0 * gain, Some(stub)));
            at += gen.stubs[stub].0 * gain;
        }
    }
    let len = gen.len();
    let mut edits = Vec::new();
    for _ in 0..3 {
        let (a, remove) = match r.below(5) {
            // the end: an append
            0 => (len, 0),
            // a visitor's start or end, or an arbitrary point inside one
            1 | 2 => {
                let (a, n, _) = visitors[r.below(visitors.len())];
                match r.below(3) {
                    0 => (a, 0),
                    1 => (a + n, 0),
                    _ => (a + r.range(1, n.max(2) - 1).min(n - 1), 0),
                }
            }
            3 => (r.range(0, len), 0),
            _ => { let a = r.range(0, len); (a, (len - a).min(r.range(1, 40))) }
        };
        let a = a.min(len);
        let remove = remove.min(len.saturating_sub(a));
        let write = [0usize, 1, 3, 40, KV_BLK].get(r.below(5)).copied().unwrap();
        let mount = r.chance(40);
        edits.push(Edit { at: a, remove, write, mount });
    }
    Layout { gen, visitors, edits }
}

/// Whether `splice(at, remove, parts)` must be refused because the page table cannot express it:
/// a mount is split or landed off a page boundary, or a mount that follows is shifted by less than a
/// whole page. Refusal is the algebra's only correct answer for these; anything else must succeed.
fn must_refuse(l: &Layout, at: usize, remove: usize, ins: usize, mount: bool) -> bool {
    // an inserted mount has to land on a page boundary
    if mount && (at + ins) % KV_BLK != 0 { return true; }
    let mount_after = |from: usize| l.visitors.iter().any(|&(a, n, s)| s.is_some() && a + n > from);
    let delta = ins as isize - remove as isize;
    if delta % KV_BLK as isize != 0 && mount_after(at + remove) { return true; }
    l.visitors.iter().any(|&(a, n, s)| s.is_some() && {
        let end = a + n;
        // splits the mount off a page boundary
        (at > a && at < end && at % KV_BLK != 0) || (at + remove > a && at + remove < end && (at + remove) % KV_BLK != 0)
    })
}

fn at_visitor_point(l: &Layout, i: usize) -> bool {
    let e = &l.edits[i];
    l.visitors.iter().any(|&(a, n, _)| (e.at == a || e.at == a + n) && e.remove == 0)
}

impl Layout {
    fn show(&self) -> String {
        let v: Vec<String> = self.visitors.iter().map(|&(a, n, s)| match s {
            Some(i) => format!("[{a},{}) mount stub {i}", a + n),
            None => format!("[{a},{}) written", a + n),
        }).collect();
        format!("{} visitors={} edits={:?}", self.gen.show(), v.join(" "), self.edits)
    }
}

/// A witness: the layout's stream in its own store.
struct Ctx { store: Fake, p: Placement, ids: Vec<SpanId>, fresh: SpanId }

impl Layout {
    /// The untouched layout as a placement: every check starts from here, so a check never sees
    /// another check's (or another edit's) result.
    fn ctx(&self) -> Ctx {
        let mut store = Fake::new();
        let ids: Vec<SpanId> = self.gen.stubs.iter().map(|&(n, lane)| match lane {
            Lane::Real => store.real(n),
            _ => store.control(n, lane),
        }).collect();
        let fresh = store.real(3 * KV_BLK);
        let mut p = Placement::new();
        for part in &self.gen.parts {
            match *part {
                Sp::Inline(n) => p.parts.push(Part::Written(toks(n))),
                Sp::Mount(stub, gain) => p.parts.push(Part::Span { id: ids[stub], gain }),
            }
        }
        Ctx { store, p, ids, fresh }
    }
}

/// The splice checks, each on a fresh witness (and all at the layout's own points, so no check sees
/// another's edits):
///
/// - **append** / **edit** / **insert**: written runs and fresh mounts at page boundaries and inside
///   written runs, with their exact content; a refusal is allowed only where the page table cannot
///   express the edit (`must_refuse`), and it must leave the placement untouched;
/// - **edge**: an edit that can reach a mount, for a crash check only;
/// - **unaligned**: an edit one token past a visitor's boundary, in a written run.
fn run_layout(l: &Layout) -> Vec<String> {
    let mut bad = Vec::new();
    for f in l.checks() { bad.extend(f(l)); }
    if !bad.is_empty() { bad.insert(0, l.show()); }
    bad
}

type Check = fn(&Layout) -> Vec<String>;

fn show_parts(parts: &[Part]) -> String {
    parts.iter().map(|x| match x {
        Part::Written(t) => format!("Written({})", t.len()),
        Part::Span { gain, .. } => format!("Span(gain {gain})"),
        Part::SpanRange { from_page, pages, gain, .. } => format!("SpanRange({from_page}+{pages} gain {gain})"),
    }).collect::<Vec<_>>().join(", ")
}

impl Layout {
    /// Independent checks: each builds its own witness from the untouched layout.
    fn checks(&self) -> Vec<Check> {
        vec![
            append_check,
            |l| l.run_edit(false),
            |l| l.run_edit(true),
            |l| l.edge_check(),
            |l| l.unaligned_check(),
        ]
    }

    /// Every edit, applied to one witness in the layout's own order, with the exact content after
    /// each. `keep` also checks that a mount wholly before `at` survives.
    fn run_edit(&self, keep: bool) -> Vec<String> {
        let mut bad = Vec::new();
        for (i, e) in self.edits.iter().enumerate() {
            if at_visitor_point(self, i) { continue; }
            let mut c = self.ctx();
            let len = c.p.len(&c.store);
            let at = e.at.min(len);
            let remove = e.remove.min(len - at);
            let mut parts = Vec::new();
            if e.write > 0 { parts.push(Part::Written(toks(e.write))); }
            if e.mount { parts.push(Part::Span { id: c.fresh, gain: 1 }); }
            let refuse = must_refuse(self, at, remove, e.ins(3 * KV_BLK), e.mount);
            let w = format!("edit {e:?} -> splice(at={at}, remove={remove}, parts=[{}]) layout visitors {:?}", show_parts(&parts), self.visitors);
            let want = expected_tokens_ordered(&c.store, &c.p, at, remove, &parts);
            let before = c.p.clone();
            match c.p.splice(&c.store, at, remove, parts) {
                Ok(()) => {
                    if refuse { bad.push(format!("accepted an edit the page table cannot express: {w}")); c.p = before; continue; }
                    if c.p.tokens(&c.store) != want { bad.push(format!("content wrong: {w}")); c.p = before; continue; }
                    if let Some(m) = canonical_issue(&c.p) { bad.push(format!("{m} after {w}")); }
                    let r = resolve_or_fail(&c.store, &c.p);
                    if r.len != c.p.len(&c.store) { bad.push(format!("resolved len drifts after {w}")); }
                    if keep {
                        for &(sat, slen, stub) in &self.visitors {
                            if let Some(stub) = stub {
                                if sat + slen <= at && !r.mounts.iter().any(|m| m.id == c.ids[stub]) {
                                    bad.push(format!("mount stub {stub} [{sat},{}) dropped by {w}", sat + slen));
                                }
                            }
                        }
                    }
                }
                Err(err) if refused(&err) => {
                    if c.p != before { bad.push(format!("a refused splice mutated the placement: {w}")); }
                    if !refuse { bad.push(format!("refused an expressible edit ({err:?}): {w}")); }
                }
                Err(err) => bad.push(format!("{err:?} for {w}")),
            }
        }
        bad
    }

    fn edge_check(&self) -> Vec<String> {
        let mut bad = Vec::new();
        for (i, e) in self.edits.iter().enumerate() {
            if !at_visitor_point(self, i) { continue; }
            let mut c = self.ctx();
            let len = c.p.len(&c.store);
            let at = e.at.min(len);
            let remove = e.remove.min(len - at);
            let mut parts = Vec::new();
            if e.write > 0 { parts.push(Part::Written(toks(e.write))); }
            if e.mount { parts.push(Part::Span { id: c.fresh, gain: 1 }); }
            let before = c.p.clone();
            let res = c.p.splice(&c.store, at, remove, parts);
            if let Err(err) = res {
                if !refused(&err) { bad.push(format!("edge edit {i}: unexpected {err:?}")); }
                if c.p != before { bad.push(format!("edge edit {i} mutated the placement on refusal")); }
                continue;
            }
            if let Some(m) = canonical_issue(&c.p) { bad.push(format!("edge edit {i} left {m}")); }
            if c.p.resolve(&c.store).is_err() { bad.push(format!("edge edit {i} left a placement that does not resolve")); }
        }
        bad
    }

    /// One token past a visitor's boundary: off page boundaries, in written runs.
    fn unaligned_check(&self) -> Vec<String> {
        let mut bad = Vec::new();
        for &(a, n, _) in &self.visitors {
            for start in [a + n + 1, a + 1] {
                if start >= self.gen.len() { continue; }
                let mut c = self.ctx();
                let w = format!("unaligned splice({start}, 0, [Written(1)])");
                let want = expected_tokens_ordered(&c.store, &c.p, start, 0, &[Part::Written(toks(1))]);
                let before = c.p.clone();
                match c.p.splice(&c.store, start, 0, vec![Part::Written(toks(1))]) {
                    Ok(()) => {
                        if must_refuse(self, start, 0, 1, false) { bad.push(format!("accepted an inexpressible edit: {w}")); c.p = before; continue; }
                        if c.p.tokens(&c.store) != want { bad.push(format!("content wrong: {w}")); c.p = before; continue; }
                        if let Some(m) = canonical_issue(&c.p) { bad.push(format!("{m} after {w}")); }
                        if c.p.resolve(&c.store).is_err() { bad.push(format!("the result does not resolve after {w}")); }
                    }
                    Err(err) if refused(&err) => {
                        if c.p != before { bad.push(format!("a refused splice mutated the placement: {w}")); }
                        if !must_refuse(self, start, 0, 1, false) { bad.push(format!("refused an expressible edit ({err:?}): {w}")); }
                    }
                    Err(err) => bad.push(format!("{err:?} for {w}")),
                }
            }
        }
        bad
    }
}

/// A refusal is the algebra saying the page table cannot express the edit; `Unsupported` would mean
/// the operation is missing from the module.
fn refused(e: &ApiError) -> bool { matches!(e, ApiError::Message(_) | ApiError::Unsupported(_)) }

fn append_check(l: &Layout) -> Vec<String> {
    let mut c = l.ctx();
    let at = c.p.len(&c.store);
    let w = format!("append splice({at}, 0, [Span fresh])");
    let want = expected_tokens_ordered(&c.store, &c.p, at, 0, &[Part::Span { id: c.fresh, gain: 1 }]);
    let mut bad = Vec::new();
    match c.p.splice(&c.store, at, 0, vec![Part::Span { id: c.fresh, gain: 1 }]) {
        Ok(()) => {
            if c.p.tokens(&c.store) != want { bad.push(format!("content wrong: {w}")); }
            else if let Some(m) = canonical_issue(&c.p) { bad.push(format!("{m} after {w}")); }
            else if !c.p.resolve(&c.store).is_ok_and(|r| r.mounts.iter().any(|m| m.id == c.fresh)) {
                bad.push(format!("the appended span is not mounted: {w}"));
            }
        }
        Err(e) => bad.push(format!("unexpected {e:?} for {w}")),
    }
    bad
}

#[test]
fn splice_edits_keep_the_content_and_the_mounts() {
    let mut rng = Rng::new(5);
    let mut bad = Vec::new();
    let n = 600;
    for iter in 0..n {
        let l = random_layout(&mut rng, iter % 2 == 0);
        bad.extend(run_layout(&l));
    }
    assert!(bad.is_empty(), "{} failures over {n} layouts. First:\n  {}", bad.len(),
        bad.iter().take(3).map(|s| s.as_str()).collect::<Vec<_>>().join("\n  "));
}

#[test]
fn a_splice_splits_a_mount_only_on_a_page_boundary() {
    let mut s = Fake::new();
    let id = s.real(128);
    let mut p = Placement::new();
    p.append(&toks(64));
    p.parts.push(Part::Span { id, gain: 1 });
    p.append(&toks(64));
    // inside the mount, one page in and one page out: the tail stays a mount of the same span
    let before = p.clone();
    p.splice(&s, 96, 0, vec![Part::Written(toks(KV_BLK))]).unwrap();
    let r = p.resolve(&s).unwrap();
    assert_eq!(r.mounts.len(), 2, "the mount is split, not re-inlined: {:?}", p.parts);
    assert!(r.mounts.iter().all(|m| m.id == id));
    assert_eq!(p.len(&s), before.len(&s) + KV_BLK);
    assert_eq!(&p.tokens(&s)[96..96 + KV_BLK], &toks(KV_BLK)[..]);
    // mid-page: refused, and nothing is mutated
    let mut p = before.clone();
    assert!(refused(&p.splice(&s, 97, 0, vec![Part::Written(toks(1))]).unwrap_err()), "a mid-page split");
    assert_eq!(p, before);
    assert!(refused(&p.splice(&s, 65, 1, vec![]).unwrap_err()), "removing one token of a mount");
    assert_eq!(p, before);
    // a net shift off whole pages would move the tail mount off a page boundary
    assert!(refused(&p.splice(&s, 64, 0, vec![Part::Written(toks(1))]).unwrap_err()), "a 1-token shift");
    assert_eq!(p, before);
    // a whole page inserted at the mount's start keeps the tail's page addressing
    p.splice(&s, 64, 0, vec![Part::Written(toks(KV_BLK))]).unwrap();
    assert_eq!(p.resolve(&s).unwrap().mounts[0].at, 96);
    // edits at a mount boundary are fine
    p.splice(&s, 64, 0, vec![Part::Written(toks(KV_BLK))]).unwrap();
    p.splice(&s, p.len(&s), 0, vec![Part::Written(toks(1))]).unwrap();
}

#[test]
fn a_splice_that_inserts_the_adjacent_span_appends_it() {
    // §7: `insert span b into a @p = splice(a, p, [Span b])`. Inserting a mount that already sits at
    // `at` is an insert, so the content doubles; adjacent identical mounts canonicalise into one
    // `gain`, never into a no-op.
    let mut s = Fake::new();
    let a = s.real(96);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: a, gain: 1 });
    p.append(&toks(32));
    p.splice(&s, 96, 0, vec![Part::Span { id: a, gain: 1 }]).unwrap();
    assert_eq!(p.parts, vec![Part::Span { id: a, gain: 2 }, Part::Written(toks(32))]);
    assert_eq!(p.len(&s), 96 * 2 + 32);
}

#[test]
fn a_zero_width_splice_is_a_no_op() {
    let mut s = Fake::new();
    let a = s.real(96);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: a, gain: 1 });
    p.append(&toks(32));
    let before = p.clone();
    p.splice(&s, 96, 0, vec![]).unwrap();
    assert_eq!(p, before);
    p.splice(&s, 0, 0, vec![]).unwrap();
    assert_eq!(p, before);
}

#[test]
fn append_truncate_and_empty_splice() {
    let mut rng = Rng::new(6);
    let mut bad_canon = Vec::new();
    let (mut truncated, mut refused_here) = (0usize, 0usize);
    for _ in 0..300 {
        let g = demand_spec(&mut rng, 2048);
        let mut store = Fake::new();
        let (mut p, _) = g.materialise(&mut store);
        let t = toks(rng.range(1, 40));
        let mut want = p.tokens(&store);
        p.append(&t);
        want.extend_from_slice(&t);
        assert_eq!(p.tokens(&store), want, "append: {}", g.show());
        // `append` coalesces with a trailing written run, so a placement stays canonical
        if let Some(m) = canonical_issue(&p) { bad_canon.push(format!("{m} after append: {}", g.show())); }

        let at = rng.range(0, p.len(&store));
        let mut q = p.clone();
        match q.truncate(&store, at) {
            Ok(()) => {
                truncated += 1;
                assert_eq!(q.len(&store), at, "truncate length: {}", g.show());
                assert_eq!(q.tokens(&store)[..], want[..at], "truncate keeps the prefix: {}", g.show());
                assert!(canonical_issue(&q).is_none(), "truncate left a non-canonical placement: {}", g.show());
                assert!(q.resolve(&store).is_ok(), "truncate left an unmountable placement: {}", g.show());
            }
            // a page-aligned mount cannot be cut mid-page; `truncate` is `splice(at, len-at, [])`
            Err(e) if refused(&e) => refused_here += 1,
            Err(e) => panic!("truncate: {e:?}"),
        }
        // a zero-width splice with no parts is a no-op on content
        let mut z = p.clone();
        match z.splice(&store, at, 0, vec![]) {
            Ok(()) => assert_eq!(z.tokens(&store)[..], p.tokens(&store)[..]),
            Err(e) if refused(&e) => {}
            Err(e) => panic!("empty splice: {e:?}"),
        }
    }
    assert!(bad_canon.is_empty(), "{} appends left a non-canonical placement, first: {}", bad_canon.len(), bad_canon[0]);
    assert!(truncated > 100 && refused_here > 0, "coverage: {truncated} truncations, {refused_here} refusals");
}

// ============================================================================
// 4. context_digest / context_digest_at
// ============================================================================

#[test]
fn context_digest_is_deterministic_and_prefix_sensitive() {
    let mut rng = Rng::new(7);
    for _ in 0..200 {
        let len = rng.range(0, 300);
        let t: Vec<u32> = (0..len).map(|_| rng.next() as u32).collect();
        assert_eq!(context_digest(&t), context_digest(&t));
        assert_eq!(context_digest_at(&t, 0, len), context_digest(&t), "start 0 is the root digest");
        if len >= 2 {
            let start = rng.range(1, len - 1);
            let mut other = t.clone();
            other[0] = other[0].wrapping_add(1);
            assert_ne!(context_digest_at(&t, start, len - start), context_digest_at(&other, start, len - start),
                "a different causal prefix is different content");
            assert_eq!(context_digest_at(&t, start, len - start), context_digest_at(&t.clone(), start, len - start),
                "the same causal input is the same digest");
        }
        // it is a hint, not an id: different spans under the same prefix may collide freely
        let _ = context_digest_at(&t, 0, len / 2);
    }
}

#[test]
fn context_digest_boundaries_do_not_panic() {
    let t = toks(64);
    assert_eq!(context_digest_at(&[], 0, 0), context_digest(&[]));
    assert_eq!(context_digest_at(&t, 64, 0), context_digest(&t), "start == len is the whole sequence");
    assert_eq!(context_digest_at(&t, 0, 64), context_digest(&t), "the whole sequence");
    // a zero-length span at `s` ends its causal prefix at `s`, so it hashes that prefix
    for start in [1usize, 32, 64] {
        assert_eq!(context_digest_at(&t, start, 0), context_digest(&t[..start]));
    }
    // it is not an identity, so only "no panic" and stability are required here
    let big = toks(100_000);
    assert_eq!(context_digest(&big), context_digest(&big));
    assert_eq!(context_digest_at(&big, 99_968, 32), context_digest_at(&big, 99_968, 32));
}

// ============================================================================
// 5. the edges
// ============================================================================

#[test]
fn demand_spans_only_their_own_pages() {
    // A `Header` span's body is zero-filled: it owns its page count but no K/V, so a gap after it
    // must still allocate its own page. `demand` counts a mount by the pages it maps, which is what
    // the store's `attach` lays down (zero-filled or not); this test pins that a control mount's
    // pages are still *supplied* to the pool, i.e. not charged twice.
    let mut s = Fake::new();
    let h = s.control(512, Lane::Header);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: h, gain: 1 });
    p.parts.push(Part::Span { id: s.real(512), gain: 1 });
    let r = p.resolve(&s).unwrap();
    let d = r.demand(&s, 512);
    let trace = simulate(&s, &r, 512, 0);
    let msg = format!("placement spans=[Header(512), Real(512)] len={} demand={:?} simulator={{full:{}, swa:{}}}\n  {}",
        r.len, d, trace.full, trace.swa, trace.lines.join("\n  "));
    assert_eq!(d.full, trace.full, "a control mount still supplies its pages\n{msg}");
    assert_eq!(d.full, 0, "nothing is written\n{msg}");
}

#[test]
fn large_token_counts_do_not_overflow() {
    let big = 1usize << 20;
    let mut s = Fake::new();
    let id = s.real(big);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id, gain: 4 });
    p.append(&toks(1000));
    let r = p.resolve(&s).unwrap();
    assert_eq!(r.len, big * 4 + 1000);
    let d = r.demand(&s, 512);
    assert_eq!(d.full, 1000usize.div_ceil(KV_BLK), "only the gap's pages");
    let sim = simulate(&s, &r, 512, 0);
    assert_eq!((d.full, d.swa), (sim.full, sim.swa), "trace:\n  {}", sim.lines.join("\n  "));

    let s = Fake::new();
    let mut p = Placement::new();
    p.append(&vec![1u32; big]);
    let r = p.resolve(&s).unwrap();
    let d = r.demand(&s, 512);
    assert_eq!(d.full, big / KV_BLK);
    let sim = simulate(&s, &r, 512, 0);
    assert_eq!((d.full, d.swa), (sim.full, sim.swa));
}

#[test]
fn the_near_window_is_exactly_ext_tokens() {
    assert_eq!(SWA_PAGES, EXT.div_ceil(KV_BLK) + 1);
    assert_eq!((SWA_PAGES - 1) * KV_BLK, EXT);
    // a mount shorter than a window supplies all of itself; a longer one supplies only EXT tokens.
    for np in [1usize, 8, 31, 32, 33, 64, 200] {
        let mut s = Fake::new();
        let id = s.real(np * KV_BLK);
        let mut p = Placement::new();
        p.parts.push(Part::Span { id, gain: 1 });
        p.append(&toks(KV_BLK));
        let r = p.resolve(&s).unwrap();
        let first = np.min(SWA_PAGES - 1);
        let trace = simulate(&s, &r, 64, 0);
        let line = &trace.lines[0];
        assert!(line.contains(&format!("window {first} pages")), "np={np}: near window is {first} pages\n  {line}");
    }
}
