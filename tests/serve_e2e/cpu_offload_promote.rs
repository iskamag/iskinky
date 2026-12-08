//! GPU+CPU integration tests for standalone AVX2 `CpuDecoder` and dynamic CPU↔GPU
//! decode demotion/promotion in `PagedBatchEngine`:
//! 1. `cpu_decoder_matches_gpu_and_roundtrips_promote_demote`:
//!    Prefill on GPU -> 4 GPU steps -> demote to CPU (`Engine::demote_stream_to_cpu`) ->
//!    6 pure-CPU steps (`CpuDecoder::step`) -> promote back to GPU (`Engine::promote_stream_to_gpu`) ->
//!    6 GPU steps, verifying KLD + argmax parity across the entire GPU -> CPU -> GPU round-trip
//!    (tested for BOTH `--kv8` and `--kivi72`, under default `--loop-cd 0.35`)!
//! 2. `cpu_offload_scheduler_demotes_during_long_prefill_and_promotes_back`:
//!    Runs `PagedBatchEngine::with_cpu_offload(true, 256)` with a live GPU decoding stream and an
//!    incoming 1024-token prefill: verifies the decoding stream is demoted to CPU, emits tokens
//!    concurrently while the GPU runs prefill, and is automatically promoted right back to GPU
//!    once prefill finishes (0 page leaks, exact completion)!
//!
//! Run: `tools/inkdev.sh test cpu_offload_promote`

use inkling::cpu_decode::{CpuDecoder, CpuModel};
use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK};
use inkling::paged::PageBudget;
use inkling::serve::{PagedBatchEngine, ServeReq};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;
use std::sync::{Arc, Mutex};

static GPU: Mutex<()> = Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn kld(p: &[f32], q: &[f32], softcap: f32) -> (f64, usize, usize) {
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let (mut mp, mut mq, mut ap, mut aq) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0usize, 0usize);
    for (i, (&a, &b)) in p.iter().zip(q).enumerate() {
        let ca = cap(a);
        let cb = cap(b);
        if ca > mp { mp = ca; ap = i; }
        if cb > mq { mq = cb; aq = i; }
    }
    let (mut sp, mut sq) = (0.0f64, 0.0f64);
    for (&a, &b) in p.iter().zip(q) {
        sp += ((cap(a) - mp) as f64).exp();
        sq += ((cap(b) - mq) as f64).exp();
    }
    let (lp, lq) = (mp as f64 + sp.ln(), mq as f64 + sq.ln());
    let mut kl = 0.0f64;
    for (&a, &b) in p.iter().zip(q) {
        let la = cap(a) as f64 - lp;
        let lb = cap(b) as f64 - lq;
        let pa = la.exp();
        if pa > 0.0 { kl += pa * (la - lb); }
    }
    (kl, ap, aq)
}

#[test]
#[ignore]
fn cpu_decoder_matches_gpu_and_roundtrips_promote_demote() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let prompt = "The architecture of heterogeneous CPU and GPU inference engines relies on clean page-level KV handoff so streams can demote during long prefills and promote back to the GPU immediately.";
    let (n_gpu1, n_cpu, n_gpu2) = (4usize, 6usize, 6usize);
    let total_steps = n_gpu1 + n_cpu + n_gpu2;

    for &fmt in &[inkling::kivi::KvFmt::Kv8, inkling::kivi::KvFmt::Kivi72] {
        let mode = if fmt == inkling::kivi::KvFmt::Kivi72 { "kivi72" } else { "kv8" };
        let eng = Engine::load_with_opts(
            &model(),
            LoadOpts { max_ctx: 512, kv8: true, full_fmt: Some(fmt), swa_fmt: Some(fmt), streams: 1, ..Default::default() },
        );
        assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
        let tk = Tokenizer::load(&eng.g);
        let toks = tk.encode(prompt, true);

        // (a) Pure-GPU reference across all 16 decode steps
        let (feed, ref_lgs) = {
            let mut s = Session::new(&eng, &tk);
            let first = s.prefill(&toks);
            let mut feed = vec![first];
            let mut lgs = Vec::with_capacity(total_steps);
            let mut pos = toks.len();
            for _ in 0..total_steps {
                eng.set_tokens(pos, &[*feed.last().unwrap()]);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                feed.push(eng.token_at(pos + 1));
                pos += 1;
            }
            (feed, lgs)
        };

        // (b) GPU (4 steps) -> Demote to CPU -> Pure CPU (6 steps) -> Promote back to GPU (6 steps)
        let cpu_model = Arc::new(CpuModel::from_engine(&eng).expect("AVX2 CpuModel"));
        let mut cpu_dec = CpuDecoder::new(Arc::clone(&cpu_model), 6);

        let mut s = Session::new(&eng, &tk);
        let _ = s.prefill(&toks);
        let mut pos = toks.len();
        let mut sum_kl_cpu = 0.0f64;
        let mut sum_kl_gpu2 = 0.0f64;
        let mut agree_cpu = 0usize;
        let mut agree_gpu2 = 0usize;

        // Phase 1: 4 GPU steps
        for i in 0..n_gpu1 {
            eng.set_tokens(pos, &[feed[i]]);
            eng.step(pos, true, true).waitUntilCompleted();
            pos += 1;
        }

        // Demote GPU -> CPU!
        let td0 = std::time::Instant::now();
        let mut cpu_st = eng.demote_stream_to_cpu(0, feed[n_gpu1]);
        let demote_ms = td0.elapsed().as_secs_f64() * 1e3;

        // Phase 2: 6 pure-CPU steps (zero GPU usage!)
        let tc0 = std::time::Instant::now();
        for i in n_gpu1..n_gpu1 + n_cpu {
            let (_am, lg) = cpu_dec.step(&mut cpu_st, feed[i], eng.loop_cd.get(), eng.loop_cd_pass.get());
            let (kl, ap, aq) = kld(&ref_lgs[i], lg, eng.softcap);
            sum_kl_cpu += kl;
            if ap == aq { agree_cpu += 1; }
            pos += 1;
        }
        let cpu_tps = n_cpu as f64 / tc0.elapsed().as_secs_f64();

        // Promote CPU -> GPU!
        let tp0 = std::time::Instant::now();
        eng.promote_stream_to_gpu(0, &cpu_st);
        let promote_ms = tp0.elapsed().as_secs_f64() * 1e3;

        // Phase 3: 6 GPU steps after promotion!
        for i in n_gpu1 + n_cpu..total_steps {
            eng.set_tokens(pos, &[feed[i]]);
            eng.step(pos, true, true).waitUntilCompleted();
            let (kl, ap, aq) = kld(&ref_lgs[i], eng.logits(), eng.softcap);
            sum_kl_gpu2 += kl;
            if ap == aq { agree_gpu2 += 1; }
            pos += 1;
        }

        let mean_kl_cpu = sum_kl_cpu / n_cpu as f64;
        let mean_kl_gpu2 = sum_kl_gpu2 / n_gpu2 as f64;
        eprintln!(
            "[hetero+{mode}] demote={demote_ms:.2} ms | CPU {n_cpu} tok @ {cpu_tps:.2} tok/s (KLD={mean_kl_cpu:.6}, argmax={agree_cpu}/{n_cpu}) | promote={promote_ms:.2} ms | GPU post-promote (KLD={mean_kl_gpu2:.6}, argmax={agree_gpu2}/{n_gpu2})"
        );
        assert!(mean_kl_cpu < 0.015, "{mode}: CPU decoder KLD too high: {mean_kl_cpu}");
        assert!(agree_cpu + 1 >= n_cpu, "{mode}: CPU decoder argmax too low: {agree_cpu}/{n_cpu}");
        assert!(mean_kl_gpu2 < 0.015, "{mode}: post-promote GPU KLD too high: {mean_kl_gpu2}");
        assert!(agree_gpu2 + 1 >= n_gpu2, "{mode}: post-promote GPU argmax too low: {agree_gpu2}/{n_gpu2}");
    }
}

#[test]
#[ignore]
fn cpu_offload_scheduler_demotes_during_long_prefill_and_promotes_back() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1536,
            kv8: true,
            streams: 4,
            page_budget: Some(PageBudget::with_mib_and_split(512, 0.55)),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);

    let short_prompt = tk.encode("Count from one to twenty carefully: 1, 2, 3, 4,", true);
    // ~1024-token long prompt (2 prefill chunks of 512 = ~380 ms on RX 6800, plenty of time for CPU to emit 3-5 tokens!)
    let mut long_text = String::from("Summarize the key principles of distributed systems:\n");
    for i in 0..70 {
        long_text.push_str(&format!("Section {i}: Consensus protocols balance consistency, availability, and partition tolerance across replicated state machines.\n"));
    }
    let long_prompt: Vec<u32> = tk.encode(&long_text, true).into_iter().take(1024).collect();

    let mut srv = PagedBatchEngine::new(&eng, 4)
        .with_prefix_sharing(false)
        .with_cpu_offload(true, 256);

    // 1. Admit short decoding stream and advance it into Decoding (2 GPU decode steps).
    let id1 = srv.admit(ServeReq::greedy(short_prompt, 24, Some(tk.eos))).unwrap();
    for _ in 0..3 {
        srv.step();
    }
    assert_eq!(srv.stats().decoding, 1, "stream 1 should be actively decoding on GPU");

    // 2. Now admit the 1024-token long prefill while stream 1 is decoding!
    let id2 = srv.admit(ServeReq::greedy(long_prompt, 12, Some(tk.eos))).unwrap();

    // Run to completion!
    let t0 = std::time::Instant::now();
    let outcomes = srv.run();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let st = srv.stats();

    eprintln!(
        "[hetero serve] wall={wall:.1} ms | demotions={} promotions={} cpu_tokens={} | total_gen={} | free pages SWA {}/{} full {}/{}",
        st.cpu_demotions, st.cpu_promotions, st.cpu_decode_tokens, st.gen_tokens,
        st.free_swa_pages, st.total_swa_pages, st.free_full_pages, st.total_full_pages
    );
    assert_eq!(outcomes.len(), 2);
    assert_eq!(outcomes[0].id, id1);
    assert_eq!(outcomes[1].id, id2);
    assert!(!outcomes[0].tokens.is_empty() && !outcomes[1].tokens.is_empty());
    assert!(st.cpu_demotions >= 1, "expected stream 1 to demote to CPU during long 1024-tok prefill");
    assert!(st.cpu_decode_tokens >= 1, "expected CPU to emit tokens concurrently during GPU prefill");
    assert!(st.cpu_promotions >= 1, "expected CPU stream to promote back to GPU once prefill finished");
    assert_eq!(st.free_swa_pages, st.total_swa_pages, "SWA page leak after hetero demote/promote");
    assert_eq!(st.free_full_pages, st.total_full_pages, "full page leak after hetero demote/promote");
}

/// A demoted stream detaches its context mount (the CPU copy already holds the rows) and keeps
/// decoding; promotion continues from the copied pages without re-attaching the mount.
#[test]
#[ignore]
fn a_demoted_stream_detaches_its_mount_and_keeps_decoding() {
    use inkling::serve::CtxAttach;
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1536,
            kv8: true,
            streams: 4,
            page_budget: Some(PageBudget::with_mib_and_split(512, 0.55)),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);
    let mut srv = PagedBatchEngine::new(&eng, 4)
        .with_prefix_sharing(false)
        .with_cpu_offload(true, 256);
    let passage = tk.encode(
        "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, stopping \
         only at the salt marsh and the old ferry pier, where the guard hands the mail to the \
         ferryman and the ferryman signs for it in a book under the bench.", true);
    let (cid, _) = srv.publish_context(&passage, "rail", "night timetable", 0, "real").expect("publish");
    let ctx_tokens = srv.shared_list().into_iter().find(|c| c.id == cid).expect("listed").tokens;

    let short = tk.encode("Count from one to twenty carefully: 1, 2, 3, 4,", true);
    let id1 = srv.admit(ServeReq { contexts: vec![CtxAttach::new(cid, 1, 0)],
                                   ..ServeReq::greedy(short, 24, Some(tk.eos)) }).expect("admit mounted stream");
    for _ in 0..3 { srv.step(); }
    assert_eq!(srv.stats().decoding, 1, "the mounted stream should be decoding");
    assert_eq!(srv.peer_stats().attached_ctx, 1, "the stream holds one mount");

    let mut long_text = String::from("Summarize the key principles of distributed systems:\n");
    for i in 0..70 {
        long_text.push_str(&format!("Section {i}: Consensus protocols balance consistency, availability, and partition tolerance across replicated state machines.\n"));
    }
    let long_prompt: Vec<u32> = tk.encode(&long_text, true).into_iter().take(1024).collect();
    let id2 = srv.admit(ServeReq::greedy(long_prompt, 12, Some(tk.eos))).expect("admit long prefill");

    let outcomes = srv.run();
    let st = srv.stats();
    assert!(st.cpu_demotions >= 1, "expected the mounted stream to demote");
    assert!(st.cpu_decode_tokens >= 1, "the CPU copy must keep decoding");
    assert_eq!(srv.peer_stats().attached_ctx, 0, "demotion must detach the mount");
    assert_eq!(srv.peer_stats().live, 1, "only the published context stays live");
    let o1 = outcomes.iter().find(|o| o.id == id1).expect("mounted outcome");
    let o2 = outcomes.iter().find(|o| o.id == id2).expect("long outcome");
    assert!(!o1.tokens.is_empty() && !o2.tokens.is_empty());
    assert!(o1.cached_tokens >= ctx_tokens, "the mounted context stays credited");
    srv.release_peer(cid).expect("release");
    assert_eq!(srv.peer_stats().live, 0, "the published context is freed");
    let st = srv.stats();
    assert_eq!(st.free_swa_pages, st.total_swa_pages, "SWA page leak after demote/promote");
    assert_eq!(st.free_full_pages, st.total_full_pages, "full page leak after demote/promote");
    println!("[hetero serve] mounted stream: {ctx_tokens} cached, {} CPU tokens, mount detached",
             st.cpu_decode_tokens);
}

fn run_loop_kv_cpu_role(mode: &str) {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");
    std::env::set_var("INK_LOOP_KV", mode);

    let prompt = "The architecture of heterogeneous CPU and GPU inference engines relies on clean page-level KV handoff so streams can demote during long prefills and promote back to the GPU immediately.";
    let (n_gpu1, n_cpu, n_gpu2) = (4usize, 6usize, 6usize);
    let total_steps = n_gpu1 + n_cpu + n_gpu2;

    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1536,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            streams: 4,
            page_budget: Some(PageBudget::with_mib_and_split(512, 0.55)),
            ..Default::default()
        },
    );
    std::env::remove_var("INK_LOOP_KV");
    assert_eq!(eng.loop_kv.describe(), mode);
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(prompt, true);

    // 1. Pure-GPU reference across all 16 decode steps under INK_LOOP_KV + --kivi72 + --loop-cd
    let (feed, ref_lgs) = {
        let mut s = Session::new(&eng, &tk);
        let first = s.prefill(&toks);
        let mut feed = vec![first];
        let mut lgs = Vec::with_capacity(total_steps);
        let mut pos = toks.len();
        for _ in 0..total_steps {
            eng.set_tokens(pos, &[*feed.last().unwrap()]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            feed.push(eng.token_at(pos + 1));
            pos += 1;
        }
        (feed, lgs)
    };

    // 2. GPU (4) -> Demote -> Pure CPU (6) -> Promote -> GPU (6)
    let cpu_model = Arc::new(CpuModel::from_engine(&eng).expect("AVX2 CpuModel"));
    let mut cpu_dec = CpuDecoder::new(Arc::clone(&cpu_model), 6);

    let mut s = Session::new(&eng, &tk);
    let _ = s.prefill(&toks);
    let mut pos = toks.len();
    for i in 0..n_gpu1 {
        eng.set_tokens(pos, &[feed[i]]);
        eng.step(pos, true, true).waitUntilCompleted();
        pos += 1;
    }

    let mut cpu_st = eng.demote_stream_to_cpu(0, feed[n_gpu1]);

    // 2a. Verify demote -> immediate promote is bit-identical on GPU (proves zero page/slot corruption).
    {
        eng.promote_stream_to_gpu(0, &cpu_st);
        eng.set_tokens(pos, &[feed[n_gpu1]]);
        eng.step(pos, true, true).waitUntilCompleted();
        let max_d = ref_lgs[n_gpu1].iter().zip(eng.logits()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_d, 0.0, "{mode}: demote->promote roundtrip drifted by {max_d:e}");
        eng.reset_stream(0);
    }

    let mut sum_kl_cpu = 0.0f64;
    let mut agree_cpu = 0usize;
    let tc0 = std::time::Instant::now();
    for i in n_gpu1..n_gpu1 + n_cpu {
        let (_am, lg) = cpu_dec.step(&mut cpu_st, feed[i], eng.loop_cd.get(), eng.loop_cd_pass.get());
        let (kl, ap, aq) = kld(&ref_lgs[i], lg, eng.softcap);
        sum_kl_cpu += kl;
        if ap == aq { agree_cpu += 1; }
        pos += 1;
    }
    let cpu_tps = n_cpu as f64 / tc0.elapsed().as_secs_f64();

    eng.promote_stream_to_gpu(0, &cpu_st);
    let mut sum_kl_gpu2 = 0.0f64;
    let mut agree_gpu2 = 0usize;
    for i in n_gpu1 + n_cpu..total_steps {
        eng.set_tokens(pos, &[feed[i]]);
        eng.step(pos, true, true).waitUntilCompleted();
        let (kl, ap, aq) = kld(&ref_lgs[i], eng.logits(), eng.softcap);
        sum_kl_gpu2 += kl;
        if ap == aq { agree_gpu2 += 1; }
        pos += 1;
    }

    let mean_kl_cpu = sum_kl_cpu / n_cpu as f64;
    let mean_kl_gpu2 = sum_kl_gpu2 / n_gpu2 as f64;
    eprintln!(
        "[hetero+kivi72+loop_kv={mode}] CPU {n_cpu} tok @ {cpu_tps:.2} tok/s (KLD={mean_kl_cpu:.6}, argmax={agree_cpu}/{n_cpu}) | GPU post-promote (KLD={mean_kl_gpu2:.6}, argmax={agree_gpu2}/{n_gpu2})"
    );
    // `l02` stays ~0.0003 KLD; `last` feeds Pass 2's KV to Pass 0/1 so MoE routers are more sensitive
    // to Q8_0 CPU activation quantization (~0.024 KLD, 6/6 argmax, bit-exact demote->promote).
    let kld_lim = if mode == "last" { 0.05 } else { 0.015 };
    assert!(mean_kl_cpu < kld_lim, "{mode}: CPU decoder KLD too high: {mean_kl_cpu}");
    assert!(agree_cpu + 1 >= n_cpu, "{mode}: CPU decoder argmax too low: {agree_cpu}/{n_cpu}");
    assert!(mean_kl_gpu2 < kld_lim, "{mode}: post-promote GPU KLD too high: {mean_kl_gpu2}");
    assert!(agree_gpu2 + 1 >= n_gpu2, "{mode}: post-promote GPU argmax too low: {agree_gpu2}/{n_gpu2}");

    // 3. Scheduler demote/promote end-to-end under INK_LOOP_KV + --kivi72 + --cpu-offload (l02)
    if mode == "l02" {
        let short_prompt = tk.encode("Count from one to twenty carefully: 1, 2, 3, 4,", true);
        let mut long_text = String::from("Summarize the key principles of distributed systems:\n");
        for i in 0..70 {
            long_text.push_str(&format!("Section {i}: Consensus protocols balance consistency, availability, and partition tolerance across replicated state machines.\n"));
        }
        let long_prompt: Vec<u32> = tk.encode(&long_text, true).into_iter().take(1024).collect();
        let mut srv = PagedBatchEngine::new(&eng, 4)
            .with_prefix_sharing(false)
            .with_cpu_offload(true, 256);
        let id1 = srv.admit(ServeReq::greedy(short_prompt, 24, Some(tk.eos))).unwrap();
        for _ in 0..3 { srv.step(); }
        let id2 = srv.admit(ServeReq::greedy(long_prompt, 12, Some(tk.eos))).unwrap();
        let outcomes = srv.run();
        let st = srv.stats();
        eprintln!(
            "[hetero serve kivi72+l02] demotions={} promotions={} cpu_tokens={} | free SWA {}/{} full {}/{}",
            st.cpu_demotions, st.cpu_promotions, st.cpu_decode_tokens,
            st.free_swa_pages, st.total_swa_pages, st.free_full_pages, st.total_full_pages
        );
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes.iter().any(|o| o.id == id1) && outcomes.iter().any(|o| o.id == id2));
        assert!(st.cpu_demotions >= 1 && st.cpu_decode_tokens >= 1 && st.cpu_promotions >= 1);
        assert_eq!(st.free_swa_pages, st.total_swa_pages, "SWA page leak");
        assert_eq!(st.free_full_pages, st.total_full_pages, "full page leak");
    }
}

#[test]
#[ignore]
fn cpu_decoder_loop_kv_kivi_roundtrip_and_scheduler() {
    if let Ok(mode) = std::env::var("CPU_LOOP_KV_MODE") {
        run_loop_kv_cpu_role(&mode);
        return;
    }
    let exe = std::env::current_exe().unwrap();
    for mode in ["l02", "last"] {
        let st = std::process::Command::new(&exe)
            .args(["--exact", "cpu_offload_promote::cpu_decoder_loop_kv_kivi_roundtrip_and_scheduler", "--ignored", "--nocapture"])
            .env("CPU_LOOP_KV_MODE", mode)
            .status().unwrap();
        assert!(st.success(), "cpu_decoder_loop_kv_kivi {mode} failed");
    }
}
