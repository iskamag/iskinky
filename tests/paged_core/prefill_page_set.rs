//! The prefill's page-set reader (docs/shared-kv.md §4.1), end to end through the engine: the identity
//! page list is the contiguous range, bit for bit, single-stream and packed (fp16 and `--kv4` rows);
//! `forget` leaves pages unmapped and the next prefill neither allocates nor attends them, reading the
//! stream's mapped page set instead. Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test paged_core --paged -- prefill_page_set

use inkling::engine::{BatchSample, Engine, LoadOpts, PackedSeg};
use inkling::paged::{PageBudget, KV_BLK};

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

fn engine(kv4: bool) -> Engine {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048, streams: 2, kv4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    // the --loop-cd contrast finishes a chunk through the *decode* reader, which builds its key range
    // from positions and does not take a page set yet (docs/shared-kv.md §12); the prefill tile is
    // what this test is about, so run it without the contrast
    eng.loop_cd.set(0.0);
    eng
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(n, 0, "{what}: {n} of {} logits differ", a.len());
}

/// one chunk of stream `seq` with logits for its last position
fn prefill_chunk(eng: &Engine, seq: usize, p0: usize, toks: &[u32]) -> Vec<f32> {
    let cb = eng.gpu.cmd();
    eng.encode_prefill_on(seq, &cb, p0, toks.len(), true, false);
    cb.commit();
    cb.waitUntilCompleted();
    eng.logits().to_vec()
}

/// a 300-token prompt in two chunks on stream 0; the logits of both chunk ends
fn run_single(eng: &Engine, toks: &[u32]) -> Vec<Vec<f32>> {
    eng.reset_stream(0);
    eng.set_tokens_on(0, 0, toks);
    eng.reserve(toks.len() + 1, true);
    eng.ensure_batch(256);
    let mut logits = Vec::new();
    for (p0, t) in [(0usize, 256usize), (256, toks.len() - 256)] {
        logits.push(prefill_chunk(eng, 0, p0, &toks[p0..p0 + t]));
    }
    eng.paged_finish_prefill_on(0);
    logits
}

/// two packed segments, 96 and 160 tokens on the two streams, both wanting logits
fn run_packed(eng: &Engine, toks: &[u32]) -> Vec<Option<Vec<f32>>> {
    eng.reset_stream(0);
    eng.reset_stream(1);
    eng.set_tokens_on(0, 0, &toks[..96]);
    eng.set_tokens_on(1, 0, &toks[..160]);
    eng.reserve(256, true);
    eng.ensure_batch(256);
    let segs = [
        PackedSeg { seq: 0, p0: 0, len: 96, want_logits: true, sample: BatchSample::greedy(), swa_min_kpos: 0 },
        PackedSeg { seq: 1, p0: 0, len: 160, want_logits: true, sample: BatchSample::greedy(), swa_min_kpos: 0 },
    ];
    eng.prefill_packed_with_logits(&segs)
}

#[test]
#[ignore]
fn identity_page_set_is_the_contiguous_range() {
    for kv4 in [false, true] {
        let eng = engine(kv4);
        let toks = prompt(300);
        let tag = if kv4 { "kv4" } else { "fp16" };

        let base = run_single(&eng, &toks);
        eng.listed_prefills.set(0);
        eng.set_prefill_listed(true);
        let listed = run_single(&eng, &toks);
        let launches = eng.listed_prefills.get();
        assert!(launches >= 8, "{tag}: the full-attention layers must read the identity list through the listed tile");
        for (i, (a, b)) in base.iter().zip(&listed).enumerate() {
            bits_eq(a, b, &format!("{tag}: single-stream chunk {i} logits, identity list vs contiguous range"));
        }

        eng.set_prefill_listed(false);
        let pbase = run_packed(&eng, &toks);
        eng.listed_prefills.set(0);
        eng.set_prefill_listed(true);
        let plisted = run_packed(&eng, &toks);
        assert!(eng.listed_prefills.get() >= 8, "{tag}: the packed prefill must read the identity list");
        for (si, (a, b)) in pbase.iter().zip(&plisted).enumerate() {
            match (a, b) {
                (Some(a), Some(b)) => bits_eq(a, b, &format!("{tag}: packed segment {si} logits, identity list vs contiguous range")),
                (None, None) => {}
                _ => panic!("{tag}: packed segment {si}: logits presence differs"),
            }
        }
        eng.set_prefill_listed(false);
        println!("[prefill_page_set] {tag}: identity list bit-identical to the contiguous range, single-stream and packed ({launches} listed launches)");
    }
}

#[test]
#[ignore]
fn forget_leaves_pages_unmapped_and_the_next_prefill_reads_the_set() {
    let eng = engine(false);
    let toks = prompt(320);
    // a 256-token context, then a 64-token continuation; `forget` drops tokens 64..128 (pages 2 and 3)
    // from both kinds between the two, or nothing (the reference run)
    let run = |forget: bool| -> (Vec<f32>, usize, usize, usize) {
        eng.reset();
        eng.set_tokens(0, &toks);
        eng.reserve(toks.len() + 1, true);
        eng.ensure_batch(256);
        let _ = prefill_chunk(&eng, 0, 0, &toks[..256]);
        let free_before = eng.paged.borrow().as_ref().unwrap().free_pages(1);
        let unmapped = if forget { eng.paged.borrow_mut().as_mut().unwrap().forget(0, 2 * KV_BLK, 2 * KV_BLK) } else { 0 };
        eng.sync_stream_tables(0);
        eng.listed_prefills.set(0);
        let logits = prefill_chunk(&eng, 0, 256, &toks[256..320]);
        (logits, unmapped, free_before, eng.listed_prefills.get())
    };
    let (plain, unmapped0, _, listed0) = run(false);
    assert_eq!(unmapped0, 0);
    assert_eq!(listed0, 0, "a fully mapped range reads the contiguous instantiation");

    let (forgotten, unmapped, free_before, listed) = run(true);
    assert_eq!(unmapped, 4, "two pages in each kind");
    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    for kind in 0..2 {
        let tab = if kind == 0 { &p.seqs[0].swa } else { &p.seqs[0].full };
        for page in [2usize, 3] {
            assert!(tab.page_of[tab.index_of(page)] != page as i64, "kind {kind} page {page} was mapped again by the prefill");
        }
    }
    // forget returned one full-attention page per kind; the 64-token continuation allocated its own
    // two and nothing for the forgotten range
    assert_eq!(free_before + 2 - p.free_pages(1), 2, "the 64-token continuation allocates exactly its two pages");
    for page in [8usize, 9] {
        let tab = &p.seqs[0].full;
        assert!(tab.page_of[tab.index_of(page)] == page as i64, "the continuation's page {page} is not mapped");
    }
    drop(pg);
    assert_eq!(listed, 48, "every attention launch of the chunk reads the page set (8 full-attention + 40 sliding-window)");
    assert!(forgotten.iter().all(|x| x.is_finite()), "finite logits");
    let changed = plain.iter().zip(&forgotten).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(changed > 0, "the forgotten tokens influenced the continuation in the reference run");
    let (again, _, _, _) = run(true);
    bits_eq(&forgotten, &again, "deterministic across runs");
    println!("[prefill_page_set] forget: 4 pages stay unmapped, {listed} listed launches, {}/{} logits moved", changed, plain.len());
}
