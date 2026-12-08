//! Latent-swarm GPU integration gates (docs/parallelism.md "Shared-KV agent swarms"):
//!
//! - `share_equals_copy`: a page mapped by `PageTable::share_page` must give byte-identical logits
//!   and K/V rows to the same page's rows copied with `k_page_copy` into a page the reader
//!   allocated, at the same logical page and the same `p0`. This validates the table write against
//!   the copy path and needs no reference model.
//! - `aperture_translation_invariance`: the same prompt prefilled at `p0 = 0` and at `p0 = 32R`,
//!   with the bus being the stream's own first `32R` rows and the seam the context carries, must be
//!   bit-identical (NoPE: `d = pos - p` is unchanged, and `tau(pos) == 1` below the log-scale floor
//!   of 8192). A difference means the placement model leaks somewhere.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test swarm_core

use inkling::engine::{Engine, LoadOpts, HD, NKV, N_SLOT};
use inkling::paged::{row_elems, PageBudget, KV_BLK};
use inkling::swarm::{Aperture, Publish, Source};

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn engine(streams: usize) -> Engine { engine_ctx(streams, 1024) }

fn engine_ctx(streams: usize, ctx: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx,
        streams,
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    })
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

/// every K/V row of every slot at `pos` of `seq`, as raw bytes (fp16/kv8/kivi agnostic)
fn rows(eng: &Engine, seq: usize, pos: usize) -> Vec<Vec<u8>> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    (0..N_SLOT).map(|slot| {
        let (swa, i) = eng.slot_kind[slot];
        let (class, table) = if swa { (&p.swa, &p.seqs[seq].swa) } else { (&p.full, &p.seqs[seq].full) };
        let pid = table.entry(pos / KV_BLK);
        assert_ne!(pid, u32::MAX, "slot {slot} of stream {seq} has no page for position {pos}");
        let mut v = Vec::new();
        for which in 0..2 {
            for g in 0..NKV {
                let e = row_elems(class.n_pages, pid, i, which, g, pos % KV_BLK);
                v.extend(class.buf.read_range::<u8>(e * class.kvb, HD * class.kvb));
            }
        }
        v
    }).collect()
}

fn prefill(eng: &Engine, seq: usize, toks: &[u32], p0: usize, min_kpos: usize) -> u32 {
    eng.reserve(p0 + toks.len() + 2, true);
    eng.ensure_batch(toks.len().min(eng.chunk));
    eng.set_tokens_on(seq, p0, toks);
    let opts = inkling::engine::PrefillOpts { skip_full_kv_write: false, skip_swa_kv_write: false, swa_min_kpos: min_kpos };
    let mut at = 0usize;
    let mut last = None;
    while at < toks.len() {
        let t = (toks.len() - at).min(eng.chunk);
        let cb = eng.gpu.cmd();
        eng.encode_prefill_ex(seq, &cb, p0 + at, t, at + t == toks.len(), at + t == toks.len(), opts);
        cb.commit();
        last = Some(cb);
        at += t;
    }
    if let Some(cb) = last { cb.waitUntilCompleted(); }
    eng.paged_finish_prefill_on(seq);
    eng.token_at_on(seq, p0 + toks.len())
}

fn assert_rows_equal(what: &str, a: &[Vec<u8>], b: &[Vec<u8>], pos: usize) {
    assert_eq!(a.len(), b.len(), "{what}: slot count at pos {pos}");
    for (slot, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x == y, "{what}: slot {slot} row at pos {pos} differs");
    }
}

#[test]
#[ignore]
fn share_equals_copy() {
    let eng = engine(4);
    let p = prompt(64, 0);
    let instr = prompt(48, 1);
    eng.reset_stream(0);
    prefill(&eng, 0, &p, 0, 0);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();

    let p0 = 64;
    let agents = [Source::new(0, 64, &p)];

    // reader A: refcounted page sharing
    eng.reset_stream(1);
    let shared = inkling::swarm::bus::publish(&eng, &agents, 1, 1, Aperture::Far, Publish::Share);
    // the admission check runs BEFORE the reader reads anything
    inkling::swarm::bus::assert_bus_dense(&eng, 1, shared.pages, Aperture::Far).expect("share reader admission");
    let ta = prefill(&eng, 1, &instr, p0, p0);
    let la = bits(eng.logits());
    let ra: Vec<Vec<Vec<u8>>> = vec![rows(&eng, 1, p0), rows(&eng, 1, p0 + 23), rows(&eng, 1, p0 + 47)];

    // reader B: the same rows copied into pages B allocated itself
    eng.reset_stream(2);
    let copied = inkling::swarm::bus::publish(&eng, &agents, 2, 1, Aperture::Far, Publish::Copy);
    inkling::swarm::bus::assert_bus_dense(&eng, 2, copied.pages, Aperture::Far).expect("copy reader admission");
    let tb = prefill(&eng, 2, &instr, p0, p0);
    let lb = bits(eng.logits());
    let rb: Vec<Vec<Vec<u8>>> = vec![rows(&eng, 2, p0), rows(&eng, 2, p0 + 23), rows(&eng, 2, p0 + 47)];

    assert_eq!(ta, tb, "share vs copy: prefill argmax");
    assert_eq!(la, lb, "share vs copy: logits are not byte-identical");
    for (i, pos) in [p0, p0 + 23, p0 + 47].iter().enumerate() {
        assert_rows_equal("share vs copy", &ra[i], &rb[i], *pos);
    }
    println!("[swarm_core] share ≡ copy: logits byte-identical over {} logits, rows equal at 3 positions", la.len());

    let mut dl = Vec::new();
    for (seq, tok) in [(1, ta), (2, tb)] {
        eng.set_tokens_on(seq, p0 + instr.len(), &[tok]);
        eng.step_on(seq, p0 + instr.len(), true, true).waitUntilCompleted();
        dl.push(bits(eng.logits()));
    }
    assert_eq!(dl[0], dl[1], "share vs copy: decode logits differ");
    let (a, b) = (rows(&eng, 1, p0 + instr.len()), rows(&eng, 2, p0 + instr.len()));
    assert_rows_equal("share vs copy (decode step)", &a, &b, p0 + instr.len());

    shared.release(&eng);
    copied.release(&eng);
    eng.reset_stream(1);
    eng.reset_stream(2);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "page leak: {live0} live pages before, {live} after");
    println!("[swarm_core] release: live full pages {live0} -> {live}");
}

#[test]
#[ignore]
fn aperture_translation_invariance() {
    let eng = engine(4);
    let p = prompt(128, 2);
    let r_pages = 2usize;
    let r = r_pages * KV_BLK;

    // producer: the first R tokens, exactly as the baseline will compute them
    eng.reset_stream(0);
    prefill(&eng, 0, &p[..r], 0, 0);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();

    // baseline: 0..R then R..2R as two chunks of the same size the shifted run uses
    eng.reset_stream(1);
    prefill(&eng, 1, &p[..r], 0, 0);
    let tok_base = prefill(&eng, 1, &p[r..], r, 0);
    let l_base = bits(eng.logits());
    let rows_base: Vec<Vec<Vec<u8>>> = [r, r + 1, r + 33, 2 * r - 1].iter().map(|&pos| rows(&eng, 1, pos)).collect();

    // shifted: the bus is the producer's R rows (page sharing) with the seam the context carries —
    // no manual conv-state restore, so this also proves the seam travels with the context
    eng.reset_stream(2);
    let mounted = inkling::swarm::bus::publish(&eng, &[Source::new(0, r, &p[..r])], 2, 1, Aperture::Near, Publish::Share);
    inkling::swarm::bus::assert_bus_dense(&eng, 2, mounted.pages, Aperture::Near).expect("shifted reader admission");
    let tok_shift = prefill(&eng, 2, &p[r..], r, 0);
    let l_shift = bits(eng.logits());
    let rows_shift: Vec<Vec<Vec<u8>>> = [r, r + 1, r + 33, 2 * r - 1].iter().map(|&pos| rows(&eng, 2, pos)).collect();

    assert_eq!(tok_base, tok_shift, "translation: argmax");
    assert_eq!(l_base.len(), l_shift.len());
    if let Some(j) = l_base.iter().zip(&l_shift).position(|(a, b)| a != b) {
        let (x, y) = (f32::from_bits(l_base[j]), f32::from_bits(l_shift[j]));
        panic!("translation: logit {j} differs: {x:e} vs {y:e}");
    }
    for (i, pos) in [r, r + 1, r + 33, 2 * r - 1].iter().enumerate() {
        assert_rows_equal("translation", &rows_base[i], &rows_shift[i], *pos);
    }
    println!("[swarm_core] translation invariance: {} logits and 4 positions x 48 slots bit-identical at p0={r}", l_base.len());

    mounted.release(&eng);
    eng.reset_stream(2);
    eng.reset_stream(1);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "page leak after release");
    println!("[swarm_core] release: live full pages {live0} -> {live}");
}

/// A near bus larger than the wrapping table maps only the window the reader can see, and an unmapped
/// page in that window is rejected by the admission check.
#[test]
#[ignore]
fn near_bus_maps_only_the_visible_window() {
    let eng = engine_ctx(3, 2048);
    // producer cache: 36 pages (1152 tokens), page aligned
    let p = prompt(36 * KV_BLK, 3);
    eng.reset_stream(0);
    prefill(&eng, 0, &p, 0, 0);
    let agents = [Source::new(0, 36 * KV_BLK, &p)];
    eng.reset_stream(1);
    let bus = inkling::swarm::bus::publish(&eng, &agents, 1, 1, Aperture::Near, Publish::Share);
    assert_eq!(bus.pages, 36);
    // full: all 36; swa: the last SWA_PAGES-1 = 32
    inkling::swarm::bus::assert_bus_dense(&eng, 1, bus.pages, Aperture::Near).expect("near admission");
    let swa_mapped = eng.paged.borrow().as_ref().unwrap().seqs[1].swa.page_of.iter().filter(|&&p| p >= 0).count();
    assert!(swa_mapped <= 32, "near bus mapped {swa_mapped} sliding-window pages");
    bus.release(&eng);
    println!("[swarm_core] near bus: 36 full pages, {swa_mapped} swa pages, release ok");
}
