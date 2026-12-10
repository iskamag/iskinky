//! The prefill's page-set reader (docs/shared-kv.md §4.1), end to end through the engine: the identity
//! page list is the contiguous range, bit for bit, single-stream and packed (fp16 and `--kivi72` rows).
//! The forced identity list is full attention only (a sliding-window list moves at the front, so forcing
//! it would race the chunk pipeline; the harness covers the SWA tile's listed read). `forget` removes
//! pages from the context and the next prefill neither allocates nor attends them, reading the pages
//! that exist instead. Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test paged_core --paged -- prefill_page_set

use inkling::engine::{BatchSample, Engine, LoadOpts, PackedSeg};
use inkling::paged::{PageBudget, KV_BLK};

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

fn engine(kivi72: bool) -> Engine {
    let fmt = kivi72.then_some(inkling::kivi::KvFmt::Kivi72);
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048, streams: 2, full_fmt: fmt, swa_fmt: fmt, page_budget: Some(PageBudget::from_env()), ..Default::default()
    })
}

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
    for kivi72 in [false, true] {
        let eng = engine(kivi72);
        let toks = prompt(300);
        let tag = if kivi72 { "kivi72" } else { "fp16" };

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
        assert!(eng.listed_prefills.get() >= 8, "{tag}: the packed prefill's full-attention layers must read the identity list");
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
        let unmapped = if forget { eng.forget(0, 2 * KV_BLK, 2 * KV_BLK) } else { 0 };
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

#[test]
#[ignore]
fn sparse_prefill_and_packed_replay_parity() {
    use inkling::serve::{CtxAttach, PagedBatchEngine, ServeReq};
    use inkling::shared_kv::{Aperture, Publish};
    use inkling::sparse::SparseCfg;

    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048,
        streams: 4,
        sparse: SparseCfg { top_k: 4, prefetch_k: 8, sink_pages: 2, recent_pages: 2 },
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    });
    let toks = prompt(640); // 512 prior (16 pages -> c0=2, c1=14, 12 cands > top_k=4) + 128 continuation

    // 1. Single-stream sparse Quest prefill (clean + with `forget` holes, deterministic & hole-free)
    let run_single_sp = |do_forget: bool| -> (Vec<f32>, usize) {
        eng.reset_stream(0);
        eng.set_tokens_on(0, 0, &toks);
        eng.reserve(toks.len() + 1, true);
        eng.ensure_batch(512);
        let _ = prefill_chunk(&eng, 0, 0, &toks[..512]);
        if do_forget {
            let unm = eng.forget(0, 4 * KV_BLK, 2 * KV_BLK);
            assert_eq!(unm, 4, "forget must drop 2 pages in each kind");
        }
        eng.listed_prefills.set(0);
        let lg = prefill_chunk(&eng, 0, 512, &toks[512..640]);
        let lp = eng.listed_prefills.get();
        eng.reset_stream(0);
        (lg, lp)
    };
    let (sp_single_a, lp_single) = run_single_sp(false);
    let (sp_single_b, _) = run_single_sp(false);
    assert!(lp_single >= 8, "single-stream sparse prefill must run listed Quest attention across all 8 full layers, got {lp_single}");
    assert!(sp_single_a.iter().all(|x| x.is_finite()), "single-stream sparse logits must be finite");
    bits_eq(&sp_single_a, &sp_single_b, "single-stream sparse prefill determinism");

    let (sp_forget_a, lp_forget) = run_single_sp(true);
    let (sp_forget_b, _) = run_single_sp(true);
    assert!(lp_forget >= 8, "sparse prefill with forget holes must run listed Quest attention, got {lp_forget}");
    assert!(sp_forget_a.iter().all(|x| x.is_finite()), "sparse prefill with forget holes must be finite");
    bits_eq(&sp_forget_a, &sp_forget_b, "sparse prefill with forget holes determinism");

    // The shipped per-row fold is live (not silently inert): the A/B knob must move the logits.
    std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0");
    let (sp_nofold, _) = run_single_sp(false);
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    let moved = sp_single_a.iter().zip(&sp_nofold).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(moved > 0, "the sparse prefill's ProtoMem fold must move the logits ({moved}/{} differ)", sp_single_a.len());

    // 2. Packed sparse Quest prefill (`prefill_packed`, 2 streams with 128-tok continuations -> 2 sub-blocks each)
    let run_packed_sp = || -> (Vec<f32>, Vec<f32>, usize) {
        eng.reset_stream(0);
        eng.reset_stream(1);
        eng.set_tokens_on(0, 0, &toks);
        eng.set_tokens_on(1, 0, &toks);
        eng.ensure_batch(512);
        let _ = eng.prefill_packed(&[
            PackedSeg { seq: 0, p0: 0, len: 512, want_logits: false, sample: BatchSample::greedy(), swa_min_kpos: 0 },
        ]).waitUntilCompleted();
        let _ = eng.prefill_packed(&[
            PackedSeg { seq: 1, p0: 0, len: 512, want_logits: false, sample: BatchSample::greedy(), swa_min_kpos: 0 },
        ]).waitUntilCompleted();
        eng.listed_prefills.set(0);
        let lgs = eng.prefill_packed_with_logits(&[
            PackedSeg { seq: 0, p0: 512, len: 128, want_logits: true, sample: BatchSample::greedy(), swa_min_kpos: 0 },
            PackedSeg { seq: 1, p0: 512, len: 128, want_logits: true, sample: BatchSample::greedy(), swa_min_kpos: 0 },
        ]);
        let lp = eng.listed_prefills.get();
        eng.reset_stream(0);
        eng.reset_stream(1);
        (lgs[0].clone().unwrap(), lgs[1].clone().unwrap(), lp)
    };
    let (pk0, pk1, lp_packed) = run_packed_sp();
    assert!(lp_packed >= 16, "packed sparse prefill (2 streams x 8 full layers) must run Quest listed attention, got {lp_packed}");
    assert!(pk0.iter().all(|x| x.is_finite()) && pk1.iter().all(|x| x.is_finite()));
    bits_eq(&pk0, &pk1, "packed sparse prefill parity across identical streams");

    // The fused per-row fold is live in the packed path and moves logits vs fold-off.
    std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0");
    let (pk_off, _, _) = run_packed_sp();
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    let moved_off = pk0.iter().zip(&pk_off).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(moved_off > 0, "the packed sparse prefill's ProtoMem fold must move the logits ({moved_off}/{} differ)", pk0.len());
    assert!(pk_off.iter().all(|x| x.is_finite()), "fold-off must stay finite");

    // 3. Packed Sarathi SWA Replay vs Synchronous `attach_range` (`replay_window`) parity!
    // Use real tokenized prose so greedy tokens have genuine semantic margins (not random-token ties).
    let tk = inkling::tokenizer::Tokenizer::load(&eng.g);
    let mut prose = String::new();
    for i in 0..40 {
        prose.push_str(&format!(
            "Paragraph {i}: The quick brown fox jumps over the lazy dog near the quiet river bank while engineers verify paged key-value caches without holes.\n"
        ));
    }
    let mut real_toks = tk.encode(&prose, true);
    while real_toks.len() < 600 {
        let extra = real_toks.clone();
        real_toks.extend_from_slice(&extra);
    }
    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };
    // 3a. 256-token seam=false span (fits in 1 step_unified chunk alongside decoding peer) + 64-tok continuation
    let span_toks = &real_toks[..256];
    let tail_toks = &real_toks[256..320];
    let peer_toks = &real_toks[320..416];

    // Reference: standalone `ChunkCache::attach_range` (sync `replay_window`) + continuation + 8 greedy decode tokens
    let ref_out: Vec<u32> = {
        let mut cc = inkling::serve::ChunkCache::new();
        eng.reset_stream(0);
        eng.set_tokens_on(0, 0, span_toks);
        eng.ensure_batch(256);
        eng.prefill_packed(&[
            PackedSeg { seq: 0, p0: 0, len: 256, want_logits: false, sample: BatchSample::greedy(), swa_min_kpos: 0 },
        ]).waitUntilCompleted();
        eng.paged_finish_prefill_on(0);
        let cid = cc.publish_native(&eng, 0, span_toks, span_toks, 0, 256, "ref", "span", 0, Publish::Share, false).unwrap();
        eng.reset_stream(0);

        let m = cc.attach_range(&eng, 1, cid, 0, 0, 0, 1, Aperture::Near).unwrap();
        assert_eq!(m.replay, 256, "seam=false 256-tok span must replay 256 tokens");
        eng.set_tokens_on(1, 256, tail_toks);
        eng.ensure_batch(64);
        eng.prefill_packed(&[
            PackedSeg { seq: 1, p0: 256, len: 64, want_logits: true, sample: BatchSample::greedy(), swa_min_kpos: eng.swa_min_kpos(1) },
        ]).waitUntilCompleted();
        eng.paged_finish_prefill_on(1);
        let mut out = Vec::new();
        let mut tok = eng.token_at_on(1, 320);
        out.push(tok);
        let mut pos = 320;
        for _ in 1..8 {
            eng.set_tokens_on(1, pos, &[tok]);
            eng.step_on(1, pos, true, true).waitUntilCompleted();
            tok = eng.token_at_on(1, pos + 1);
            out.push(tok);
            pos += 1;
        }
        cc.detach(&eng, &m);
        let _ = cc.release(&eng, cid);
        eng.reset_stream(1);
        out
    };

    // Candidate A: `PagedBatchEngine` with concurrent decoding peer (exercises `attach_range_deferred`
    // + packed `skip_full` SWA replay inside `step_unified`!)
    let cand_out: Vec<u32> = {
        let mut srv = PagedBatchEngine::new(&eng, 4).with_prefix_sharing(false);
        let (cid, _) = srv.publish_native_ex(span_toks, &[], "", "srv", "span", 0, "share", false).unwrap();
        let peer_id = srv.admit(ServeReq {
            prompt: peer_toks.to_vec(), max_new: 16, sample: BatchSample::greedy(), seed: 1, eos: None,
            contexts: Vec::new(),
        }).unwrap();
        for _ in 0..4 {
            srv.step();
            if srv.stats().decoding >= 1 { break; }
        }
        assert!(srv.stats().decoding >= 1, "peer must be decoding before admitting deferred-replay stream");
        let req_id = srv.admit(ServeReq {
            prompt: tail_toks.to_vec(), max_new: 8, sample: BatchSample::greedy(), seed: 1, eos: None,
            contexts: vec![CtxAttach { id: cid, at: 0, gain: 1, from_page: 0, pages: 0 }],
        }).unwrap();
        let outcomes = srv.run();
        let st = srv.stats();
        assert_eq!(st.mount_replayed_tokens, 256, "deferred replay must account for 256 replayed tokens");
        srv.release_peer(cid).unwrap();
        let _ = outcomes.iter().find(|o| o.id == peer_id).expect("peer finished");
        outcomes.into_iter().find(|o| o.id == req_id).expect("mounted req finished").tokens
    };
    assert_eq!(cand_out, ref_out, "packed Sarathi SWA replay (256 tok) must match synchronous attach_range token-for-token");

    // Candidate B: 512-tok seam=false span split across 2 `step_unified` chunks (511 + 1, so chunk 2
    // exercises `skip_full` len=1 + sparse Quest prefill over 15 mounted pages!)
    {
        let span512 = &real_toks[..512];
        let tail64 = &real_toks[512..576];
        let mut srv = PagedBatchEngine::new(&eng, 4).with_prefix_sharing(false);
        let (cid, _) = srv.publish_native_ex(span512, &[], "", "srv", "span512", 0, "share", false).unwrap();
        let peer_id = srv.admit(ServeReq {
            prompt: peer_toks.to_vec(), max_new: 16, sample: BatchSample::greedy(), seed: 2, eos: None,
            contexts: Vec::new(),
        }).unwrap();
        for _ in 0..4 {
            srv.step();
            if srv.stats().decoding >= 1 { break; }
        }
        let req_id = srv.admit(ServeReq {
            prompt: tail64.to_vec(), max_new: 8, sample: BatchSample::greedy(), seed: 2, eos: None,
            contexts: vec![CtxAttach { id: cid, at: 0, gain: 1, from_page: 0, pages: 0 }],
        }).unwrap();
        let outcomes = srv.run();
        let st = srv.stats();
        assert_eq!(st.mount_replayed_tokens, 512, "split deferred replay must account for 512 replayed tokens");
        srv.release_peer(cid).unwrap();
        let _ = outcomes.iter().find(|o| o.id == peer_id).expect("peer finished");
        let out512 = outcomes.into_iter().find(|o| o.id == req_id).expect("mounted 512 req finished").tokens;
        assert_eq!(out512.len(), 8);
    }

    let (end_swa, end_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };
    assert_eq!(end_swa, init_swa, "SWA page leak after sparse prefill + packed replay");
    assert_eq!(end_full, init_full, "Full page leak after sparse prefill + packed replay");
    println!("[prefill_page_set] sparse prefill (single={lp_single}, forget={lp_forget}, packed={lp_packed}) + packed Sarathi SWA replay parity PASS (8/8 exact tokens + split 511+1 sparse replay, 0 leaked pages)");
}
