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
    // 20 and 10 full-attention pages: only the long stream has enough candidates to prune
    let eng = engine(SparseCfg { top_k: 8, ..Default::default() }, 2);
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
fn batched_decode_tier2_gpu_tree_matches_serial_with_holes() {
    let _strict = crate::StrictParity::on();
    struct TreeMinGuard(Option<String>);
    impl Drop for TreeMinGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.0 {
                    Some(v) => std::env::set_var("INK_SPARSE_TREE_MIN_PAGES", v),
                    None => std::env::remove_var("INK_SPARSE_TREE_MIN_PAGES"),
                }
            }
        }
    }
    let _guard = TreeMinGuard(std::env::var("INK_SPARSE_TREE_MIN_PAGES").ok());
    unsafe { std::env::set_var("INK_SPARSE_TREE_MIN_PAGES", "12"); }

    let fmt = Some(inkling::kivi::KvFmt::Kivi72);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1024,
            streams: 2,
            full_fmt: fmt,
            swa_fmt: fmt,
            sparse: SparseCfg { top_k: 8, ..Default::default() },
            ..Default::default()
        },
    );
    assert!(eng.sparse_on());
    let tk = Tokenizer::load(&eng.g);
    // Stream 0: 640 tok (20 pages -> 15 cold candidates >= 12 -> GPU Tier-2 Radix-64 tree active!)
    // Stream 1: 320 tok (10 pages -> below threshold -> Tier-1/identity in the exact same batch!)
    let prompts = [prompt(640, 7), prompt(320, 9)];
    let steps = 12;

    let serial = run(&eng, &tk, &prompts, steps, false, false);
    let d_serial = eng.sparse_tree_gpu_dispatches();
    let (tracked0, tomb0) = eng.sparse_tree_stats(0);
    assert!(d_serial > 0, "expected GPU Tier-2 tree dispatches during serial decode");
    assert!(tracked0 >= 15 && !tomb0, "stream 0 tree must track >= 15 pages with 0 tombstones (got {tracked0}, tomb={tomb0})");

    let batched = run(&eng, &tk, &prompts, steps, false, true);
    let d_batch = eng.sparse_tree_gpu_dispatches();
    assert!(d_batch > d_serial, "expected GPU Tier-2 tree dispatches during batched decode");
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with GPU Tier-2 tree"), &serial[s], &batched[s]);
    }

    // Turn-boundary `forget()` holes composed with GPU Tier-2 tree + mixed-length batching:
    let holes_serial = run(&eng, &tk, &prompts, steps, true, false);
    let holes_batched = run(&eng, &tk, &prompts, steps, true, true);
    let (tracked_h, tomb_h) = eng.sparse_tree_stats(0);
    assert!(!tomb_h && tracked_h >= 12, "forget() must leave 0 tombstones in CoW tree (got {tracked_h}, tomb={tomb_h})");
    compare("stream 1: forget on stream 0 leaves stream 1 bit-exact under Tier-2 tree", &serial[1], &holes_serial[1]);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with forget + GPU Tier-2 tree"), &holes_serial[s], &holes_batched[s]);
    }
    println!(
        "[batch_page_set] GPU Tier-2 Radix-64 tree (kivi72): {steps} batched == serial (clean + turn-boundary forget), dispatches={d_batch}, tracked={tracked_h}, tombstones=0"
    );
}
