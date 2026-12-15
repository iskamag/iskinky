//! The batched decode's page-set reader (docs/shared-kv.md §4.1): every stream of a step is handed
//! the page set its table maps, chosen on the host, and the listed instantiation is the same
//! implementation as the single decode's. Two differentials against the single-token decode:
//!
//!  * a stream whose context no longer covers its position range (`forget`) reads the pages that
//!    exist, in a dispatch that also carries the other stream's identity read;
//!  * `--sparse-topk` puts the Quest selection of one stream beside a short stream's contiguous
//!    range in the same batch step.
//!
//!   ./tools/inkdev.sh test paged_core --paged -- batch_page_set

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::KV_BLK;
use inkling::session::Session;
use inkling::sparse::SparseCfg;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 }

fn compare(what: &str, a: &[Vec<u32>], b: &[Vec<u32>]) {
    assert_eq!(a.len(), b.len(), "{what}: step count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len(), "{what}: step {i} vocab");
        if let Some(j) = x.iter().zip(y).position(|(p, q)| p != q) {
            panic!("{what}: step {i}: logit {j} is {} vs {}", f32::from_bits(x[j]), f32::from_bits(y[j]));
        }
    }
}

fn engine(sparse: SparseCfg, streams: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1024, streams, sparse, ..Default::default() })
}

/// `prompts.len()` streams, `steps` greedy steps; `forget` drops stream 0's logical pages 6 and 7
/// (tokens 192..256) after the prefill, `batch` runs one dispatch per position instead of one per stream
fn run(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize, forget: bool, batch: bool) -> Vec<Vec<Vec<u32>>> {
    let n = prompts.len();
    let mut sess: Vec<Session> = (0..n).map(|s| Session::with_stream(eng, tk, s)).collect();
    let mut feed: Vec<u32> = sess.iter_mut().zip(prompts).map(|(s, p)| s.prefill(p)).collect();
    if forget {
        let freed = eng.forget(0, 6 * KV_BLK, 2 * KV_BLK);
        assert_eq!(freed, 4, "two pages in each kind");
    }
    let mut poss: Vec<usize> = sess.iter().map(|s| s.n_past).collect();
    let mut out: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n];
    for i in 0..steps {
        for s in 0..n { eng.set_tokens_on(s, poss[s], &[feed[s]]); }
        if batch {
            eng.step_batch(&poss, true, true).waitUntilCompleted();
            for s in 0..n {
                poss[s] += 1;
                let l = eng.batch_logits(s);
                if i + 1 < steps { feed[s] = argmax(&l); }
                out[s].push(bits(&l));
            }
        } else {
            for s in 0..n {
                eng.step_on(s, poss[s], true, false).waitUntilCompleted();
                poss[s] += 1;
                let l = eng.logits().to_vec();
                if i + 1 < steps { feed[s] = argmax(&l); }
                out[s].push(bits(&l));
            }
        }
    }
    out
}

#[test]
#[ignore]
fn batched_decode_reads_the_mapped_page_set() {
    let _strict = crate::StrictParity::on();
    let eng = engine(SparseCfg::default(), 2);
    assert!(eng.paged_decode(), "the batched path is the paged path");
    let tk = Tokenizer::load(&eng.g);
    let prompts = [prompt(640, 0), prompt(384, 1)];
    let steps = 12;

    let plain = run(&eng, &tk, &prompts, steps, false, false);
    let edited = run(&eng, &tk, &prompts, steps, true, false);
    let batched = run(&eng, &tk, &prompts, steps, true, true);
    compare("stream 1: a forget on stream 0 leaves its context alone", &plain[1], &edited[1]);
    assert_ne!(plain[0].last(), edited[0].last(), "the forgotten tokens influenced stream 0");
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial over the mapped page set"), &edited[s], &batched[s]);
    }
    println!("[batch_page_set] forget: {steps} batched steps == serial (stream 0 reads the pages that exist, stream 1 the identity)");
}

#[test]
#[ignore]
fn batched_decode_matches_serial_with_page_selection() {
    let _strict = crate::StrictParity::on();
    // 20 and 10 full-attention pages: only the long stream has enough candidates to prune. Pin a
    // 4-page window: the production default is the 1024-token relative-bias horizon (32 pages), which
    // leaves no candidates at this 1024-token context and would make the test vacuous.
    let eng = engine(SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 }, 2);
    assert!(eng.sparse_on(), "top-k enables the Quest selector");
    let tk = Tokenizer::load(&eng.g);
    let prompts = [prompt(640, 2), prompt(320, 3)];
    let steps = 12;
    let serial = run(&eng, &tk, &prompts, steps, false, false);
    let batched = run(&eng, &tk, &prompts, steps, false, true);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with --sparse-topk"), &serial[s], &batched[s]);
    }
    println!("[batch_page_set] --sparse-topk: {steps} batched steps == serial (stream 0 selected, stream 1 identity)");

    // Compose `forget` + `--sparse-topk`: stream 0 forgets logical pages 6..8 inside the candidate
    // range while Quest selection stays active over the remaining mapped candidates.
    let sparse_forget_serial = run(&eng, &tk, &prompts, steps, true, false);
    let sparse_forget_batched = run(&eng, &tk, &prompts, steps, true, true);
    compare("stream 1: forget on stream 0 leaves stream 1 alone under --sparse-topk", &serial[1], &sparse_forget_serial[1]);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with forget + --sparse-topk"),
                &sparse_forget_serial[s], &sparse_forget_batched[s]);
    }
    println!("[batch_page_set] forget + --sparse-topk: {steps} batched steps == serial (composed cleanly)");
}

#[test]
#[ignore]
fn batched_decode_shared_pid_matches_ungrouped() {
    let ab = std::env::var("INK_AB_BENCH").is_ok_and(|v| v == "1");
    let n_streams = 4;
    let shared_len = if ab { 16384 } else { 1024 };
    let max_ctx = if ab { 17408 } else { 2048 };
    let kivi72 = std::env::var("INK_TEST_FP16").is_err();
    let fmt = kivi72.then_some(inkling::kivi::KvFmt::Kivi72);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx,
            streams: n_streams,
            full_fmt: fmt,
            swa_fmt: fmt,
            page_budget: if ab { Some(inkling::paged::PageBudget::from_env()) } else { None },
            ..Default::default()
        },
    );
    if std::env::var("INK_TEST_NOCD").is_ok() { eng.loop_cd.set(0.0); }
    assert!(eng.paged_decode());
    let tk = Tokenizer::load(&eng.g);

    let passage = "The harbour master logs every arrival in the ledger: the ferry at six, the trawler fleet at seven, and the mail boat whenever the Atlantic swell permits safe crossing past the outer breakwater. Each entry records tonnage, draft, crew count, and cargo manifest for the port authority. ";
    let mut shared_toks = tk.encode(&passage.repeat(360), true);
    shared_toks.truncate(shared_len);
    assert_eq!(shared_toks.len(), shared_len);
    let questions = [
        " Question: At what time does the ferry arrive according to the ledger? Answer:",
        " Question: Which vessel arrives at seven o'clock in the morning? Answer:",
        " Question: What four fields does each ledger entry record for the port authority? Answer:",
        " Question: What weather condition governs the mail boat crossing past the breakwater? Answer:",
    ];
    let tails: Vec<Vec<u32>> = (0..n_streams).map(|s| tk.encode(questions[s % questions.len()], false)).collect();

    let setup = || -> (Vec<usize>, Vec<u32>) {
        for s in 0..n_streams { eng.reset_stream(s); }
        let mut s0 = Session::with_stream(&eng, &tk, 0);
        let _ = s0.prefill(&shared_toks);
        let cs0 = eng.snapshot_stream_cs(0);
        let n_full_pages = shared_len / KV_BLK;
        let swa_keep = n_full_pages.min(inkling::paged::SWA_PAGES - 1);
        let swa_p0 = n_full_pages - swa_keep;
        for s in 1..n_streams {
            {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                p.share_range(0, s, 1, 0, 0, n_full_pages);
                p.share_range(0, s, 0, swa_p0, swa_p0, swa_keep);
            }
            eng.restore_stream_cs(s, &cs0);
            eng.sync_stream_tables(s);
        }
        let mut poss = Vec::with_capacity(n_streams);
        let mut feeds = Vec::with_capacity(n_streams);
        for s in 0..n_streams {
            eng.set_tokens_on(s, shared_len, &tails[s]);
            eng.ensure_batch(tails[s].len().min(eng.chunk));
            let mut p = shared_len;
            let end = shared_len + tails[s].len();
            while p < end {
                let n = (end - p).min(eng.chunk);
                let seg = inkling::engine::PackedSeg {
                    seq: s,
                    p0: p,
                    len: n,
                    want_logits: p + n == end,
                    sample: inkling::engine::BatchSample::greedy(),
                    swa_min_kpos: 0,
                };
                eng.prefill_packed(&[seg]).waitUntilCompleted();
                p += n;
            }
            eng.paged_finish_prefill_on(s);
            poss.push(end);
            feeds.push(eng.token_at_on(s, end));
        }
        (poss, feeds)
    };

    let run_mode = |no_shared: bool, steps: usize, forced: Option<&[Vec<u32>]>| -> (Vec<Vec<Vec<f32>>>, Vec<Vec<u32>>, f64) {
        if no_shared {
            unsafe {
                std::env::set_var("INK_NO_SHARED_BATCH", "1");
                std::env::remove_var("INK_FORCE_SHARED_BATCH");
            }
        } else {
            unsafe {
                std::env::remove_var("INK_NO_SHARED_BATCH");
                if !ab { std::env::set_var("INK_FORCE_SHARED_BATCH", "1"); }
            }
        }
        let (mut poss, mut feed) = setup();
        let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_streams];
        let mut toks_out: Vec<Vec<u32>> = vec![Vec::new(); n_streams];
        let t0 = std::time::Instant::now();
        let mut timed_t0 = t0;
        for i in 0..steps {
            if i == 2 { timed_t0 = std::time::Instant::now(); }
            for s in 0..n_streams { eng.set_tokens_on(s, poss[s], &[feed[s]]); }
            eng.step_batch(&poss, true, true).waitUntilCompleted();
            for s in 0..n_streams {
                poss[s] += 1;
                let l = eng.batch_logits(s);
                let tok = argmax(&l);
                toks_out[s].push(tok);
                if i + 1 < steps {
                    feed[s] = forced.map_or(tok, |f| f[s][i]);
                }
                if !ab { out[s].push(l); }
            }
        }
        let ms_step = if steps > 2 {
            timed_t0.elapsed().as_secs_f64() * 1e3 / (steps - 2) as f64
        } else {
            t0.elapsed().as_secs_f64() * 1e3 / steps.max(1) as f64
        };
        unsafe {
            std::env::remove_var("INK_NO_SHARED_BATCH");
            std::env::remove_var("INK_FORCE_SHARED_BATCH");
        }
        (out, toks_out, ms_step)
    };

    if ab {
        let steps = 26;
        let mut off_ms = Vec::new();
        let mut on_ms = Vec::new();
        for pair in 0..3 {
            let (_, _, ms_off) = run_mode(true, steps, None);
            let (_, _, ms_on) = run_mode(false, steps, None);
            println!("[shared-pid A/B pair {}] kivi72={kivi72} B={n_streams} shared={shared_len}: OFF={ms_off:.2} ms/step  ON={ms_on:.2} ms/step  delta={:+.2} ms ({:+.1}%)",
                pair + 1, ms_on - ms_off, (ms_off - ms_on) / ms_off * 100.0);
            off_ms.push(ms_off);
            on_ms.push(ms_on);
        }
        off_ms.sort_by(|a, b| a.total_cmp(b));
        on_ms.sort_by(|a, b| a.total_cmp(b));
        println!("[shared-pid A/B median] kivi72={kivi72} OFF={:.2} ms/step  ON={:.2} ms/step  speedup={:.3}x",
            off_ms[1], on_ms[1], off_ms[1] / on_ms[1]);
        return;
    }

    let kld = |p: &[f32], q: &[f32]| -> f64 {
        let pm = p.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let qm = q.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let pz: f64 = p.iter().map(|&x| ((x as f64) - pm).exp()).sum();
        let qz: f64 = q.iter().map(|&x| ((x as f64) - qm).exp()).sum();
        let lzp = pm + pz.ln();
        let lzq = qm + qz.ln();
        let mut s = 0.0f64;
        for (&a, &b) in p.iter().zip(q) {
            let lp = (a as f64) - lzp;
            let lq = (b as f64) - lzq;
            let prob = lp.exp();
            if prob > 1e-12 { s += prob * (lp - lq); }
        }
        s.max(0.0)
    };
    let steps = 8;
    let (ref_out, ref_toks, ms_off) = run_mode(true, steps, None);
    let (got_out, got_toks, ms_on) = run_mode(false, steps, Some(&ref_toks));
    let mut mean_kld = 0.0f64;
    let mut argmax_ok = 0usize;
    let total = n_streams * steps;
    for i in 0..steps {
        for s in 0..n_streams {
            if ref_toks[s][i] == got_toks[s][i] { argmax_ok += 1; }
            mean_kld += kld(&ref_out[s][i], &got_out[s][i]);
        }
    }
    mean_kld /= total as f64;
    println!("[batch_page_set] shared-PID kivi72={kivi72} B={n_streams} shared={shared_len}: argmax={argmax_ok}/{total} mean_kld={mean_kld:.2e} OFF={ms_off:.2}ms ON={ms_on:.2}ms");
    assert!(argmax_ok >= total - 1, "shared-PID decode argmax {argmax_ok}/{total} too low");
    assert!(mean_kld < 5e-3, "shared-PID decode mean_kld={mean_kld} too large");
}

#[test]
#[ignore]
fn batched_decode_proto_mem_matches_serial_with_holes_and_module_roundtrip() {
    let _strict = crate::StrictParity::on();
    let fmt = Some(inkling::kivi::KvFmt::Kivi72);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            streams: 2,
            full_fmt: fmt,
            swa_fmt: fmt,
            sparse: SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            ..Default::default()
        },
    );
    assert!(eng.sparse_on());
    let tk = Tokenizer::load(&eng.g);
    // Stream 0: 640 tok (20 pages -> 15 cold candidates > top_k=8 -> GPU ProtoMem active; the
    // 4-page window is pinned so the production 32-page default cannot swallow the candidates).
    // Stream 1: 320 tok (10 pages -> below sparse threshold -> dense in the exact same batch!)
    let prompts = [prompt(640, 7), prompt(320, 9)];
    let steps = 12;

    let serial = run(&eng, &tk, &prompts, steps, false, false);
    let d_serial = eng.proto_mem_dispatches();
    let (tracked0, mod0, cb_ready) = eng.proto_mem_stats(0);
    assert!(cb_ready, "expected GPU e-means shared codebook calibrated");
    assert!(d_serial > 0, "expected k_proto_eval_b dispatches during serial decode");
    assert!(tracked0 >= 15 && mod0 == 0, "stream 0 ProtoMem must track >= 15 pages (got {tracked0})");

    // Export stream 0's live exact-Abelian ProtoMem as a portable ~2 MiB .ipm ProtoModule!
    let exported = eng.export_proto_module(0).expect("export_proto_module");
    assert_eq!(exported.n_atoms, inkling::proto_mem::PROTO_K);
    assert!(exported.total_tokens >= 15 * 32);
    let cons = inkling::proto_mem::ProtoModule::consolidate(&[&exported, &exported], inkling::proto_mem::PROTO_K);
    assert_eq!(cons.n_atoms, inkling::proto_mem::PROTO_K);
    assert_eq!(cons.total_tokens, exported.total_tokens * 2);

    let batched = run(&eng, &tk, &prompts, steps, false, true);
    let d_batch = eng.proto_mem_dispatches();
    assert!(d_batch > d_serial, "expected k_proto_eval_b dispatches during batched decode");
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with GPU ProtoMem"), &serial[s], &batched[s]);
    }

    // Turn-boundary `forget()` holes composed with exact i64 Abelian ProtoMem + mixed-length batching:
    let holes_serial = run(&eng, &tk, &prompts, steps, true, false);
    let holes_batched = run(&eng, &tk, &prompts, steps, true, true);
    let (tracked_h, _, _) = eng.proto_mem_stats(0);
    assert!(tracked_h >= 12, "forget() must track remaining live pages (got {tracked_h})");
    compare("stream 1: forget on stream 0 leaves stream 1 bit-exact under ProtoMem", &serial[1], &holes_serial[1]);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with forget + GPU ProtoMem"), &holes_serial[s], &holes_batched[s]);
    }

    // Modular .ipm mount/unmount on a fresh short prompt (ZERO far KV pages — pure mounted module!):
    let short_p = [prompt(64, 11)];
    // The sparse prefill's own tile folds the module too (no `SteinTok`, no evaluator dispatch):
    // its last-chunk logits must move on mount and come back on unmount.
    let prefill_logits = |q: &[u32]| -> Vec<f32> {
        eng.reset_stream(0);
        eng.set_tokens_on(0, 0, q);
        let mut s = Session::with_stream(&eng, &tk, 0);
        let _ = s.prefill(q);
        eng.logits().to_vec()
    };
    let pre_unmounted = prefill_logits(&short_p[0]);
    let unmounted = run(&eng, &tk, &short_p, 4, false, false);
    let d_before = eng.proto_mem_dispatches();
    eng.mount_proto_module(&exported);
    assert_eq!(eng.proto_mem_stats(0).1, inkling::proto_mem::PROTO_K);
    let pre_mounted = prefill_logits(&short_p[0]);
    let pre_shift = pre_unmounted.iter().zip(&pre_mounted).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(pre_shift > 1e-4, "the sparse prefill's tile must fold a mounted .ipm module (shift={pre_shift})");
    let mounted = run(&eng, &tk, &short_p, 4, false, false);
    let d_after = eng.proto_mem_dispatches();
    assert!(d_after > d_before, "mounted .ipm module must trigger k_proto_eval_b on decode prompts");
    let mut max_shift = 0.0f32;
    for st_i in 0..4 {
        for (&ab, &bb) in unmounted[0][st_i].iter().zip(mounted[0][st_i].iter()) {
            let a = f32::from_bits(ab);
            let b = f32::from_bits(bb);
            assert!(b.is_finite(), "mounted .ipm module produced non-finite logit");
            max_shift = max_shift.max((a - b).abs());
        }
    }
    assert!(max_shift > 1e-4, "mounted .ipm module should causally influence short-prompt logits (shift={max_shift})");
    eng.unmount_proto_modules();
    let after_unmount = run(&eng, &tk, &short_p, 4, false, false);
    compare("unmounting .ipm module restores bit-exact baseline logits", &unmounted[0], &after_unmount[0]);
    let pre_after = prefill_logits(&short_p[0]);
    assert_eq!(bits(&pre_unmounted), bits(&pre_after), "unmounting .ipm restores the prefill's own logits");
    println!(
        "[batch_page_set] GPU Modular ProtoMem (kivi72): {steps} batched == serial (clean + forget), dispatches={d_after}, tracked={tracked_h}, ipm_shift={max_shift:.4}"
    );
}

#[test]
#[ignore]
fn batched_decode_subq2_matches_serial_with_holes() {
    let _strict = crate::StrictParity::on();
    // Force GPU 2-Hop SubQ2 activation on compact test context (`12` pages) to test full GPU
    // fit + assign + CSR + 2-hop select + Power-Law MGF ProtoMem + turn-boundary `forget()` parity.
    unsafe { std::env::set_var("INK_SUBQ_MIN_PAGES", "12"); }
    let fmt = Some(inkling::kivi::KvFmt::Kivi72);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            streams: 2,
            full_fmt: fmt,
            swa_fmt: fmt,
            sparse: SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            ..Default::default()
        },
    );
    unsafe { std::env::remove_var("INK_SUBQ_MIN_PAGES"); }
    let tk = Tokenizer::load(&eng.g);
    let prompts = [prompt(640, 17), prompt(320, 19)];
    let steps = 10;

    let serial = run(&eng, &tk, &prompts, steps, false, false);
    let sd_serial = eng.subq_dispatches();
    let sb_serial = eng.subq_builds();
    assert!(sd_serial > 0, "expected GPU 2-Hop SubQ2 dispatches during serial decode");
    assert!(sb_serial > 0, "expected GPU 2-Hop SubQ2 build during serial decode");

    let batched = run(&eng, &tk, &prompts, steps, false, true);
    let sd_batch = eng.subq_dispatches();
    assert!(sd_batch > sd_serial, "expected GPU 2-Hop SubQ2 dispatches during batched decode");
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial under GPU SubQ2"), &serial[s], &batched[s]);
    }

    let holes_serial = run(&eng, &tk, &prompts, steps, true, false);
    let holes_batched = run(&eng, &tk, &prompts, steps, true, true);
    let sb_holes = eng.subq_builds();
    assert!(sb_holes > sb_serial, "forget() holes must trigger clean GPU SubQ2 rebuild");
    compare("stream 1: forget on stream 0 leaves stream 1 bit-exact under GPU SubQ2", &serial[1], &holes_serial[1]);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with forget + GPU SubQ2"), &holes_serial[s], &holes_batched[s]);
    }
    // Zero-rebuild `forget()` on a live SubQ2 index: build during decode, forget 4/15 pages (26%),
    // then continue decoding — tombstone remap reuses the index with 0 rebuilds!
    eng.reset();
    let mut s0 = Session::with_stream(&eng, &tk, 0);
    let mut tok = s0.prefill(&prompts[0]);
    for _ in 0..2 {
        eng.set_tokens_on(0, s0.n_past, &[tok]);
        eng.step_on(0, s0.n_past, true, false).waitUntilCompleted();
        s0.n_past += 1;
        tok = argmax(eng.logits());
    }
    let sb_live = eng.subq_builds();
    let sd_live = eng.subq_dispatches();
    assert!(sd_live > 0, "expected live SubQ2 dispatches before forget");
    eng.forget(0, 6 * KV_BLK, 2 * KV_BLK);
    for _ in 0..4 {
        eng.set_tokens_on(0, s0.n_past, &[tok]);
        eng.step_on(0, s0.n_past, true, false).waitUntilCompleted();
        s0.n_past += 1;
        let lg = eng.logits();
        assert!(lg.iter().all(|x| x.is_finite()), "remapped SubQ2 decode produced non-finite logits");
        tok = argmax(lg);
    }
    assert_eq!(eng.subq_builds(), sb_live, "forget() < 50% of pages must reuse SubQ2 via tombstone remap with 0 rebuilds");
    assert!(eng.subq_dispatches() > sd_live, "remapped SubQ2 must keep dispatching after forget()");

    // Position-free cross-agent sharing: Stream 1 has its own 2-page prelude, then mounts Stream 0's
    // surviving candidate pages at a DIFFERENT offset and in SWAPPED chunk order (`[9..16, 1..6]`),
    // plus a fresh tail — must reuse Stream 0's `SubQIndex` zero-copy with 0 rebuilds!
    let sd_after_forget = eng.subq_dispatches();
    eng.reset_stream(1);
    let mut s1 = Session::with_stream(&eng, &tk, 1);
    let _ = s1.prefill(&prompt(64, 99)); // 2-page distinct prelude at logical pages 0..2
    {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().unwrap();
        // Stream 0 forgot pages 6..8; mount surviving [8..16) at dst 2..10 and [1..6) at dst 10..15 (swapped + shifted!).
        p.share_range(0, 1, 1, 8, 2, 8);
        p.share_range(0, 1, 1, 1, 10, 5);
        p.seqs[1].n_pos = 15 * KV_BLK;
    }
    eng.sync_stream_tables(1);
    s1.n_past = 15 * KV_BLK;
    let tail_toks = prompt(160, 123); // 5 trailing pages (recent window + 1 extra)
    let mut tok1 = s1.prefill(&tail_toks);
    for _ in 0..4 {
        eng.set_tokens_on(1, s1.n_past, &[tok1]);
        eng.step_on(1, s1.n_past, true, false).waitUntilCompleted();
        s1.n_past += 1;
        let lg = eng.logits();
        assert!(lg.iter().all(|x| x.is_finite()), "position-free shared SubQ2 decode produced non-finite logits");
        tok1 = argmax(lg);
    }
    assert_eq!(eng.subq_builds(), sb_live, "position-free shifted/swapped cross-stream page share must reuse SubQ2 with 0 rebuilds");
    assert!(eng.subq_dispatches() > sd_after_forget, "position-free shared SubQ2 must dispatch on stream 1");

    println!(
        "[batch_page_set] GPU 2-Hop SubQ2 v2 (kivi72): {steps} batched == serial (clean + forget) + 0-rebuild forget + 0-rebuild position-free share, subq_dispatches={}, subq_builds={}",
        eng.subq_dispatches(), eng.subq_builds(),
    );
}

#[test]
#[ignore]
fn sparse_ballot_cd_and_ipm_long_parity() {
    let fmt = Some(inkling::kivi::KvFmt::Kivi72);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 2048,
            streams: 2,
            full_fmt: fmt,
            swa_fmt: fmt,
            sparse: SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);
    // Build 1344-token prompts (42 pages -> nc = 37 candidate pages, Samuelson ceiling sqrt(36) = 6.0 >> z_min = 3.5)
    // with a planted needle inside pages 10..12 and a matching query suffix at the end so Cross-Layer
    // Ballots genuinely fire (`sparse_ballot_live_hits > 0`) and mounted `.ipm` atoms spike above live `T_cut`!
    let make_needle_prompt = |needle_text: &str, filler_salt: usize| -> Vec<u32> {
        let needle = tk.encode(needle_text, false);
        let mut out = Vec::with_capacity(1344);
        let filler_src = tk.encode(
            "In a distributed storage engine, background compaction reconciles WAL segments and refreshes page metadata across shards while balancing IO queues. ",
            false,
        );
        let mut idx = filler_salt * 17;
        while out.len() < 1344 {
            if out.len() >= 320 && out.len() < 400 {
                for &t in &needle {
                    if out.len() < 400 { out.push(t); }
                }
                continue;
            }
            out.push(filler_src[idx % filler_src.len()]);
            idx += 1;
        }
        // End with a query referencing the exact needle so induction heads spike on pages 10..12.
        let query = tk.encode(needle_text, false);
        let qlen = query.len().min(32);
        let start = out.len() - qlen;
        out[start..].copy_from_slice(&query[..qlen]);
        out
    };
    let needle0 = "SECRET_ALPHA_PASSKEY_947218 = \"cobalt-falcon-7731\"; // verify token ";
    let needle1 = "SECRET_BETA_PASSKEY_518043 = \"amber-osprey-2294\"; // verify token ";
    let prompts = [make_needle_prompt(needle0, 1), make_needle_prompt(needle1, 5)];
    let softcap = eng.softcap;
    let kl_of = |a: &[f32], b: &[f32]| -> (f64, usize, usize) {
        let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
        let ma = a.iter().map(|&x| cap(x)).fold(f32::NEG_INFINITY, f32::max);
        let mb = b.iter().map(|&x| cap(x)).fold(f32::NEG_INFINITY, f32::max);
        let mut sa = 0.0f64;
        let mut sb = 0.0f64;
        let (mut aa, mut ab) = (0usize, 0usize);
        let (mut ba, mut bb) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let cx = cap(x);
            let cy = cap(y);
            if cx > ba { ba = cx; aa = i; }
            if cy > bb { bb = cy; ab = i; }
            sa += ((cx - ma) as f64).exp();
            sb += ((cy - mb) as f64).exp();
        }
        let lsa = ma as f64 + sa.ln();
        let lsb = mb as f64 + sb.ln();
        let mut kld = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let lp = cap(x) as f64 - lsa;
            let lq = cap(y) as f64 - lsb;
            let p = lp.exp();
            if p > 1e-30 { kld += p * (lp - lq); }
        }
        (kld, aa, ab)
    };

    // 1. Bug 1b regression: `loop_cd = 1e-30` runs contrast tail L18..L23 BEFORE Passes 1-2.
    //    Assert Cross-Layer Ballots ACTUALLY FIRED (`hits > 0`), and with `in_cd_tail` suppression
    //    `1e-30` must remain bit-identical to `loop_cd = 0.0`!
    let ballot_hits_0;
    {
        let _strict = crate::StrictParity::on();
        eng.loop_cd.set(0.0);
        let ref0 = run(&eng, &tk, &[prompts[0].clone()], 6, false, false);
        ballot_hits_0 = eng.sparse_ballot_live_hits(0);
        assert!(ballot_hits_0 > 0,
            "Bug 1 test integrity failure: 0 Cross-Layer Ballots fired on 42-page needle prompt (nc=37)");
        eng.loop_cd.set(1e-30);
        let cd_eps = run(&eng, &tk, &[prompts[0].clone()], 6, false, false);
        compare("Bug 1b: sparse loop_cd=1e-30 == loop_cd=0.0 (no contrast L23 ballot pollution)", &ref0[0], &cd_eps[0]);
    }

    // 2. Bug 1a regression: `dual_tail` batched decode (`B=2`, `loop_cd=0.35`, non-strict) must stay
    //    within the same non-strict Q8_0 batched-vs-serial KLD floor as `loop_cd=0.0` (before Bug 1a
    //    fix, `L23` in `dual_tail` received 0 ballots from L05..L17).
    let measure_pair = |cd: f32| -> (f64, usize, usize) {
        eng.loop_cd.set(cd);
        let ser = run(&eng, &tk, &prompts, 6, false, false);
        let bat = run(&eng, &tk, &prompts, 6, false, true);
        let bh = eng.sparse_ballot_live_hits(0) + eng.sparse_ballot_live_hits(1);
        let mut wkl = 0.0f64;
        let mut ok = 0usize;
        for s in 0..2 {
            for st_i in 0..6 {
                let a: Vec<f32> = ser[s][st_i].iter().map(|&u| f32::from_bits(u)).collect();
                let b: Vec<f32> = bat[s][st_i].iter().map(|&u| f32::from_bits(u)).collect();
                let (kl, aa, ab) = kl_of(&a, &b);
                wkl = wkl.max(kl);
                if aa == ab { ok += 1; }
            }
        }
        (wkl, ok, bh)
    };
    let (kl_cd0, am_cd0, bh_cd0) = measure_pair(0.0);
    let (worst_kl, am_ok, bh_cd35) = measure_pair(inkling::engine::DEFAULT_LOOP_CD);
    eprintln!("[Bug 1a] non-strict B=2 vs serial (ballot_hits={bh_cd0}/{bh_cd35}): cd=0.0 worst_kl={kl_cd0:.3e} ({am_cd0}/12) | cd=0.35 dual_tail worst_kl={worst_kl:.3e} ({am_ok}/12)");
    assert!(bh_cd35 > 0, "Bug 1a test integrity failure: 0 Cross-Layer Ballots fired in dual_tail B=2");
    assert!(worst_kl < (kl_cd0 * 3.0).max(2e-2) && am_ok == 12,
        "Bug 1a: dual_tail B=2 cd=0.35 drifted beyond Q8_0 batch floor (cd0={kl_cd0:.3e}, cd035={worst_kl:.3e}, argmax={am_ok}/12)");

    // 3. Bug 4 regression: mounted `.ipm` on a LONG prompt (`live_tile == true`, 14 pages -> nc=9 > top_k=8):
    //    end `long_q` (448 tokens) with a query matching the exported `.ipm` needle (`needle0`) so mounted `.ipm`
    //    scores spike above live `T_cut`. Using `nc=9` (< ballot Samuelson floor) + 1-token prefill chunk on `n-1`
    //    ensures prefill (`at_proto_fold`) and decode (`k_proto_eval_b`) select the exact same 8 pages for `q[n-1]`.
    //    Compare against the unmounted prefill-vs-decode FP16-GEMM baseline floor AND assert `.ipm` actively shifts logits.
    eng.loop_cd.set(0.0);
    eng.reset();
    let mut s0 = Session::with_stream(&eng, &tk, 0);
    let _ = s0.prefill(&prompts[0]);
    let exported = eng.export_proto_module(0).expect("export_proto_module(0) returned None");

    let mut long_q = prompts[1][..448].to_vec(); // 14 pages -> nc=9, top_k=8 -> pf.pages=1, live_tile == true!
    let q_match = tk.encode(needle0, false);
    let qlen = q_match.len().min(32);
    let qstart = long_q.len() - qlen;
    long_q[qstart..].copy_from_slice(&q_match[..qlen]);
    let n = long_q.len();

    let run_pf_vs_dec = || -> (Vec<f32>, Vec<f32>) {
        eng.reset_stream(0);
        let mut spf = Session::with_stream(&eng, &tk, 0);
        spf.prefill_kv_only(&long_q[..n - 1]);
        let _ = spf.prefill(&long_q[n - 1..]); // 1-token prefill chunk -> `at_proto_fold` with `q_len=1`, `live_tile=true`!
        let pf = eng.logits().to_vec();

        eng.reset_stream(0);
        let mut sdec = Session::with_stream(&eng, &tk, 0);
        sdec.prefill_kv_only(&long_q[..n - 1]);
        eng.set_tokens_on(0, n - 1, &[long_q[n - 1]]);
        eng.step_on(0, n - 1, true, false).waitUntilCompleted();
        let dec = eng.logits().to_vec();
        (pf, dec)
    };

    let (pf_unm, dec_unm) = run_pf_vs_dec();
    let (unm_kl, _, _) = kl_of(&dec_unm, &pf_unm);

    eng.mount_proto_module(&exported);
    let (pf_lg, dec_lg) = run_pf_vs_dec();
    eng.unmount_proto_modules();

    let (ipm_kl, ipm_ap, ipm_ad) = kl_of(&dec_lg, &pf_lg);
    let (ipm_shift, _, _) = kl_of(&dec_unm, &dec_lg);
    eprintln!("[Bug 4] long .ipm (live_tile=true, nc=9): unmounted pf-vs-dec kl={unm_kl:.3e} | mounted kl={ipm_kl:.3e} (am {ipm_ap}=={ipm_ad}) | .ipm effect shift={ipm_shift:.3e}");
    assert!(ipm_kl < (unm_kl * 2.5).max(1.5e-2) && ipm_ap == ipm_ad,
        "Bug 4: long-prompt mounted .ipm prefill vs decode asymmetry (unm={unm_kl:.4e}, mounted={ipm_kl:.4e}, argmax {ipm_ap} vs {ipm_ad})");
    println!(
        "[batch_page_set] Bug 1+4 regression OK: ballot_hits={ballot_hits_0}/{bh_cd35}, 1e-30 bit-exact, dual_tail B=2 cd=0.35 worst_kl={worst_kl:.2e} ({am_ok}/12), long .ipm kl={ipm_kl:.2e}"
    );
}
