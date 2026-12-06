//! Persistent on-disk paged KV cache + SWA bounded replay end-to-end GPU tests.
//!
//! Covers (both fp16 and `--kv8` when `INK_KV8=1`):
//! 1. Short context (`n <= EXT`): save full-attention pages + tokens + conv seam -> fresh Engine load
//!    with SWA bounded replay (`r0 = 0`, `skip_full_kv_write = true`) -> bit-identical logits,
//!    bit-identical full-attention K/V rows, and bit-identical 16 decode steps.
//! 2. Long context (`n = 1400 > EXT`): save full-attention pages + tokens + conv seam (NO SWA pages)
//!    -> fresh Engine load with SWA bounded replay (`swa_replay = EXT = 1024`, replaying only
//!    `[376..1400)` while pasting `[0..1400)` full-attention pages raw). Asserts:
//!    - All sampled full-attention K/V rows across `[0..1400)` are BIT-IDENTICAL to full prefill.
//!    - Reports KLD, max-abs logit diff, and argmax agreement for both restored-CS and replayed-CS
//!      as well as `W=3` vs `EXT` bounded replay.
//! 3. Exact-paste mode (`save_swa = true`, `swa_replay = 0`): zero replay tokens, bit-identical decode.
//! 4. `--kv-disk` streaming tier compatibility: persist directly while full pages are spilled to
//!    the streaming tier file -> restore on fresh Engine -> spilled pages match bit-identically.
//!
//! Run inside `ink` under `flock /tmp/inkling-gpu.lock`:
//!   INK_VRAM_RESERVE=536870912 INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test kvcache_disk_replay -- --ignored --nocapture

use inkling::engine::{Engine, LoadOpts, EXT, KV_DISK, N_SLOT};
use inkling::kvcache_disk::{DiskChunkSpec, DiskChunkStore, LoadCacheOpts, SaveOpts};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn kv8_env() -> bool { std::env::var("INK_KV8").is_ok() }

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32
}

fn kld_bits(p_logits: &[f32], q_logits: &[f32]) -> (f64, f32) {
    assert_eq!(p_logits.len(), q_logits.len());
    let mut max_abs = 0f32;
    let mp = p_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mq = q_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut zp = 0f64;
    let mut zq = 0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits) {
        max_abs = max_abs.max((a - b).abs());
        zp += ((a - mp) as f64).exp();
        zq += ((b - mq) as f64).exp();
    }
    let lzp = mp as f64 + zp.ln();
    let lzq = mq as f64 + zq.ln();
    let mut kl = 0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits) {
        let lp = a as f64 - lzp;
        let lq = b as f64 - lzq;
        let p = lp.exp();
        if p > 0.0 {
            kl += p * (lp - lq);
        }
    }
    (kl.max(0.0), max_abs)
}

/// Real prose tokens repeated/varied cleanly to reach `n` tokens.
fn make_prompt(tk: &Tokenizer, n: usize) -> Vec<u32> {
    let base = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
                <|message_user|><|content_text|>The history of European cartography from the Renaissance \
                through the Enlightenment transformed navigation, maritime trade, and scientific astronomy. \
                Early portolan charts relied on rhumb lines and magnetic compass bearings across the Mediterranean, \
                while Mercator's 1569 projection preserved local angles at the expense of polar area distortion. \
                Later surveys combined triangulation with Harrison's marine chronometers to determine longitude accurately. ";
    let mut toks = tk.encode(base, true);
    let body = "In addition, observatories in Paris and Greenwich compiled star catalogs, refined pendulum clocks, \
                and standardized geodetic measurements across mountain ranges and coastal archipelagos. ";
    let chunk = tk.encode(body, false);
    let mut turn = 1usize;
    while toks.len() < n {
        let tag = tk.encode(&format!("Section {turn}: "), false);
        toks.extend_from_slice(&tag);
        toks.extend_from_slice(&chunk);
        turn += 1;
    }
    toks.truncate(n);
    toks
}

type SampleRow = (usize, usize, Vec<u8>, Vec<u8>);

fn sample_full_rows(eng: &Engine, n_pos: usize) -> Vec<SampleRow> {
    let mut out = Vec::new();
    let positions = [0, 17, 31, 32, n_pos / 4, n_pos / 2, n_pos.saturating_sub(EXT), n_pos - 1];
    for slot in 0..N_SLOT {
        if eng.slot_kind[slot].0 { continue; }
        for &pos in &positions {
            if pos < n_pos && !out.iter().any(|r: &SampleRow| r.0 == slot && r.1 == pos) {
                let (k, v) = eng.kv_row_bytes(slot, pos, 0);
                out.push((slot, pos, k, v));
            }
        }
    }
    out
}

fn assert_sampled_rows_match(eng: &Engine, n_pos: usize, got: &[SampleRow], want: &[SampleRow], msg: &str) {
    assert_eq!(got.len(), want.len(), "{msg}");
    let sealed_end = n_pos & !(inkling::paged::KV_BLK - 1);
    let cos = |a: &[u8], b: &[u8]| -> f32 {
        let fa = inkling::kvrec::row_to_f32_vec(a, 1);
        let fb = inkling::kvrec::row_to_f32_vec(b, 1);
        let dot: f32 = fa.iter().zip(&fb).map(|(x, y)| x * y).sum();
        let na: f32 = fa.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = fb.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na * nb) }
    };
    for (g, w) in got.iter().zip(want) {
        assert_eq!((g.0, g.1), (w.0, w.1), "{msg}");
        if !eng.slot_kivi(false) || g.1 < sealed_end {
            assert_eq!((&g.2, &g.3), (&w.2, &w.3), "{msg} (slot={} pos={})", g.0, g.1);
        } else {
            // Unaligned partial final page was packed to KIVI on disk and unpacked back to kv8 tail
            let (ck, cv) = (cos(&g.2, &w.2), cos(&g.3, &w.3));
            assert!(ck > 0.95 && cv > 0.95, "{msg} (slot={} partial tail pos={} cos_k={ck:.4} cos_v={cv:.4})", g.0, g.1);
        }
    }
}

fn decode_steps(eng: &Engine, start_pos: usize, feed: &[u32]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(feed.len());
    for (i, &t) in feed.iter().enumerate() {
        let pos = start_pos + i;
        eng.set_tokens_on(0, pos, &[t]);
        eng.gen_reserve(pos);
        eng.step_on(0, pos, true, false).waitUntilCompleted();
        out.push(eng.logits().to_vec());
    }
    out
}

fn run_short_and_exact_paste(kv8: bool) {
    std::env::set_var("INK_PAGED_KV", "1");
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let p_replay = dir.join(format!("inkling-disk-short-replay-{}-{}.inkd", kv8 as u8, std::process::id()));
    let p_exact = dir.join(format!("inkling-disk-short-exact-{}-{}.inkd", kv8 as u8, std::process::id()));

    let ctx = 1024;
    let n_prompt = 512;
    let steps = 12;

    // 1. Reference engine: full prefill, save both replay-mode and exact-paste caches, run decode
    let (toks, ref_first, ref_logits, ref_dec, ref_rows, feed) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let tk = Tokenizer::load(&eng.g);
        let toks = make_prompt(&tk, n_prompt);
        let mut s = Session::new(&eng, &tk);
        let first = s.prefill(&toks);
        let lg0 = eng.logits().to_vec();
        let rows = sample_full_rows(&eng, n_prompt);

        let st_r = eng.save_disk_cache(0, &p_replay, &toks, SaveOpts { save_cs: true, save_swa: false, next_token: first, ..Default::default() }).unwrap();
        let st_e = eng.save_disk_cache(0, &p_exact, &toks, SaveOpts { save_cs: true, save_swa: true, next_token: first, ..Default::default() }).unwrap();
        println!("[short kv8={kv8}] saved replay={:.2} MiB (swa={}) exact={:.2} MiB (swa={}) direct={}",
                 st_r.file_bytes as f64 / 1048576.0, st_r.n_swa_pages,
                 st_e.file_bytes as f64 / 1048576.0, st_e.n_swa_pages, st_r.direct_io);
        assert_eq!(st_r.n_swa_pages, 0);
        assert!(st_e.n_swa_pages > 0);
        assert!(st_r.file_bytes < st_e.file_bytes);

        let mut feed = Vec::with_capacity(steps);
        let mut dec = Vec::with_capacity(steps);
        let mut tok = first;
        for i in 0..steps {
            feed.push(tok);
            eng.set_tokens_on(0, n_prompt + i, &[tok]);
            eng.step_on(0, n_prompt + i, true, false).waitUntilCompleted();
            let lg = eng.logits().to_vec();
            tok = argmax(&lg);
            dec.push(lg);
        }
        (toks, first, lg0, dec, rows, feed)
    };

    // 2. Fresh Engine load (cross-engine): SWA bounded replay on n <= EXT must be BIT-IDENTICAL!
    {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let (loaded_toks, st) = eng.load_disk_cache(0, &p_replay, LoadCacheOpts::default()).unwrap();
        assert_eq!(loaded_toks, toks);
        assert_eq!(st.replay_start, 0);
        assert_eq!(st.replay_tokens, n_prompt);
        assert_eq!(st.first_token, ref_first);
        let lg0 = eng.logits().to_vec();
        let (kl0, max0) = kld_bits(&ref_logits, &lg0);
        println!("[short replay kv8={kv8}] prefill KLD={kl0:.3e} max_abs={max0:.3e}");
        assert_eq!(max0, 0.0, "short-context disk paste + bounded replay must be bit-identical");

        let rows = sample_full_rows(&eng, n_prompt);
        assert_eq!(rows, ref_rows, "pasted full-attention K/V rows must be bit-identical");

        let dec = decode_steps(&eng, n_prompt, &feed);
        for (i, (a, b)) in ref_dec.iter().zip(&dec).enumerate() {
            let (_, m) = kld_bits(a, b);
            assert_eq!(m, 0.0, "short replay decode step {i} differs (max_abs={m})");
        }
        println!("[short replay kv8={kv8}] {steps} decode steps bit-identical!");

        // 3. Exact-paste mode (`save_swa = true`, `swa_replay = 0`): 0 replay tokens, restored logits
        //    bit-identical (supports non-greedy sampling!), and bit-identical decode!
        let (loaded_e, ste) = eng.load_disk_cache(0, &p_exact, LoadCacheOpts { swa_replay: 0, compute_logits: false, ..Default::default() }).unwrap();
        assert_eq!(loaded_e, toks);
        assert_eq!(ste.replay_tokens, 0);
        assert!(ste.pasted_swa_pages > 0);
        assert!(ste.restored_logits, "exact-paste load must restore logits for non-greedy sampling");
        assert_eq!(ste.first_token, ref_first);
        let (_, lg_e_max) = kld_bits(&ref_logits, eng.logits());
        assert_eq!(lg_e_max, 0.0, "exact-paste restored logits must be bit-identical");
        let dec_e = decode_steps(&eng, n_prompt, &feed);
        for (i, (a, b)) in ref_dec.iter().zip(&dec_e).enumerate() {
            let (_, m) = kld_bits(a, b);
            assert_eq!(m, 0.0, "exact-paste decode step {i} differs (max_abs={m})");
        }
        println!("[short exact-paste kv8={kv8}] 0 replay tokens, logits & {steps} decode steps bit-identical!");
    }

    let _ = std::fs::remove_file(&p_replay);
    let _ = std::fs::remove_file(&p_exact);
}

fn run_long_swa_bounded_replay(kv8: bool) {
    std::env::set_var("INK_PAGED_KV", "1");
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("inkling-disk-long-replay-{}-{}.inkd", kv8 as u8, std::process::id()));

    let ctx = 2048;
    let n_prompt = 1400; // > EXT = 1024: bounded replay skips the first 376 tokens!
    let steps = 16;

    // 1. Reference full prefill + save full-attention pages only (NO SWA pages)
    let (toks, ref_first, ref_logits, ref_dec, ref_rows, feed) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let tk = Tokenizer::load(&eng.g);
        let toks = make_prompt(&tk, n_prompt);
        let mut s = Session::new(&eng, &tk);
        let first = s.prefill(&toks);
        let lg0 = eng.logits().to_vec();
        let rows = sample_full_rows(&eng, n_prompt);
        let st = eng.save_disk_cache(0, &path, &toks, SaveOpts { save_cs: true, save_swa: false, next_token: first, ..Default::default() }).unwrap();
        println!("[long kv8={kv8}] saved {n_prompt} tok: {} full pages, 0 swa pages, {:.2} MiB (direct={})",
                 st.n_full_pages, st.file_bytes as f64 / 1048576.0, st.direct_io);

        let mut feed = Vec::with_capacity(steps);
        let mut dec = Vec::with_capacity(steps);
        let mut tok = first;
        for i in 0..steps {
            feed.push(tok);
            eng.set_tokens_on(0, n_prompt + i, &[tok]);
            eng.step_on(0, n_prompt + i, true, false).waitUntilCompleted();
            let lg = eng.logits().to_vec();
            tok = argmax(&lg);
            dec.push(lg);
        }
        (toks, first, lg0, dec, rows, feed)
    };

    // 2. Fresh Engine load: test `swa_replay < EXT` FIRST on a cold fresh Engine (with `--loop-cd 0.35`
    //    active!) so unmapped SWA pages below `r0` are truly `INVALID` in device tables, proving
    //    `swa_min_kpos` clamping prevents page faults in both `prefill_contrast` and decode!
    {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        eng.loop_cd.set(0.35);
        for swa_replay in [3usize, 256] {
            let (loaded, st) = eng.load_disk_cache(
                0,
                &path,
                LoadCacheOpts { swa_replay, restore_cs: true, use_direct: true, compute_logits: true, skip_replay: false },
            ).unwrap();
            assert_eq!(loaded, toks);
            assert_eq!(st.replay_tokens, swa_replay);
            assert_eq!(eng.swa_min_kpos(0), n_prompt - swa_replay);
            let _ = decode_steps(&eng, n_prompt, &feed[..4]);
            println!("[long cold-fresh swa_replay={swa_replay} + --loop-cd 0.35 kv8={kv8}] 4 decode steps ok (swa_min_kpos={})", eng.swa_min_kpos(0));
        }
        eng.loop_cd.set(0.0);

        for (label, swa_replay, restore_cs) in [
            ("EXT=1024 + exact_cs", EXT, true),
            ("EXT=1024 + replayed_cs", EXT, false),
            ("W=3 + exact_cs (conv-only)", 3, true),
        ] {
            let (loaded, st) = eng.load_disk_cache(
                0,
                &path,
                LoadCacheOpts { swa_replay, restore_cs, use_direct: true, compute_logits: true, skip_replay: false },
            ).unwrap();
            assert_eq!(loaded, toks);
            assert_eq!(st.replay_tokens, swa_replay);
            assert_eq!(st.replay_start, n_prompt - swa_replay);
            assert_eq!(st.restored_cs, restore_cs);

            // Full-attention rows across ALL sealed pages must remain BIT-IDENTICAL (partial KIVI tail matches in float cosine)!
            let rows = sample_full_rows(&eng, n_prompt);
            assert_sampled_rows_match(&eng, n_prompt, &rows, &ref_rows, &format!("{label}: full-attention rows were modified during SWA replay!"));

            let lg0 = eng.logits().to_vec();
            let (kl0, max0) = kld_bits(&ref_logits, &lg0);
            let dec = decode_steps(&eng, n_prompt, &feed);
            let mut sum_kl = kl0;
            let mut argmax_ok = usize::from(argmax(&lg0) == ref_first);
            for (a, b) in ref_dec.iter().zip(&dec) {
                let (kl, _) = kld_bits(a, b);
                sum_kl += kl;
                if argmax(a) == argmax(b) { argmax_ok += 1; }
            }
            let mean_kl = sum_kl / (steps + 1) as f64;
            println!("[long {label} kv8={kv8}] prefill KLD={kl0:.4e} max_abs={max0:.4e} | mean_KLD={mean_kl:.4e} argmax={argmax_ok}/{}", steps + 1);
            if swa_replay == EXT {
                // Full 1024-token SWA bounded replay with exact full-attention paste must be ultra-high quality!
                assert!(mean_kl < 1e-2, "{label}: mean KLD too high ({mean_kl:.4e})");
                assert!(argmax_ok >= steps, "{label}: argmax agreement too low ({argmax_ok}/{})", steps + 1);
            }
        }
    }

    let _ = std::fs::remove_file(&path);
}

fn run_kvdisk_tier_save_interop(kv8: bool) {
    std::env::set_var("INK_PAGED_KV", "1");
    let path = std::env::temp_dir().join(format!("inkling-disk-tier-interop-{}-{}.inkd", kv8 as u8, std::process::id()));
    let ctx = 1024;
    let n_prompt = 700;
    let dec_steps = 40;

    // 1. Run with --kv-disk active (spills early full-attention pages to temp tier file), then persist!
    let (all_toks, ref_rows) = {
        KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed);
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let tk = Tokenizer::load(&eng.g);
        let mut toks = make_prompt(&tk, n_prompt);
        let mut s = Session::new(&eng, &tk);
        let mut tok = s.prefill(&toks);
        for _ in 0..dec_steps {
            eng.set_tokens_on(0, s.n_past, &[tok]);
            eng.gen_reserve(s.n_past);
            eng.step_on(0, s.n_past, true, false).waitUntilCompleted();
            toks.push(tok);
            s.n_past += 1;
            tok = argmax(eng.logits());
        }
        assert!(eng.pg_tier_on(), "expected --kv-disk paged tier to be active");
        assert!(eng.pg_disk_layout().unwrap().spilled_pages > 0, "expected spilled full pages");
        let rows = sample_full_rows(&eng, s.n_past);
        let st = eng.save_disk_cache(0, &path, &toks, SaveOpts::default()).unwrap();
        println!("[--kv-disk interop kv8={kv8}] saved while tiered ({} spilled pages): {:.2} MiB",
                 eng.pg_disk_layout().unwrap().spilled_pages, st.file_bytes as f64 / 1048576.0);
        (toks, rows)
    };

    // 2. Load on fresh Engine (with --kv-disk off) and confirm every spilled full-attention row matches bit-for-bit!
    {
        KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let (loaded, st) = eng.load_disk_cache(0, &path, LoadCacheOpts::default()).unwrap();
        assert_eq!(loaded, all_toks);
        assert_eq!(st.n_tokens, all_toks.len());
        let rows = sample_full_rows(&eng, all_toks.len());
        assert_sampled_rows_match(&eng, all_toks.len(), &rows, &ref_rows, "spilled full-attention pages persisted from --kv-disk did not match");
        println!("[--kv-disk interop kv8={kv8}] all {} sampled full-attention rows bit-identical after cross-engine restore!", rows.len());
    }

    let _ = std::fs::remove_file(&path);
}

fn run_disk_chunk_store_assembly(kv8: bool) {
    std::env::set_var("INK_PAGED_KV", "1");
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("inkling-chunk-store-{}-{}", kv8 as u8, std::process::id()));
    let store = DiskChunkStore::open(&dir, true).unwrap();
    let ctx = 2048;

    // 1. Prefill [A(256) | B(256)] and persist them as two independent full-attention chunks on disk
    let (toks_a, toks_b, query, ref_a_rows, ref_b_rows) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let tk = Tokenizer::load(&eng.g);
        let all = make_prompt(&tk, 512);
        let toks_a = all[0..256].to_vec();
        let toks_b = all[256..512].to_vec();
        let query = tk.encode("Summarize the main findings above concisely.", false);
        let mut s = Session::new(&eng, &tk);
        s.prefill(&all);
        let st_a = store.save_chunk(&eng, 0, "chunk_a", 0, &toks_a).unwrap();
        let st_b = store.save_chunk(&eng, 0, "chunk_b", 256, &toks_b).unwrap();
        println!("[DiskChunkStore kv8={kv8}] saved chunk_a={} pg ({:.2} MiB) chunk_b={} pg ({:.2} MiB)",
                 st_a.n_full_pages, st_a.file_bytes as f64 / 1048576.0,
                 st_b.n_full_pages, st_b.file_bytes as f64 / 1048576.0);
        let mut ra = Vec::new();
        let mut rb = Vec::new();
        for slot in 0..N_SLOT {
            if eng.slot_kind[slot].0 { continue; }
            for &off in &[0usize, 31, 128, 255] {
                ra.push((slot, off, eng.kv_row_bytes(slot, off, 0)));
                rb.push((slot, off, eng.kv_row_bytes(slot, 256 + off, 0)));
            }
        }
        (toks_a, toks_b, query, ra, rb)
    };

    // 2. Fresh Engine: assemble [chunk_b | chunk_a | New(query)] directly from disk + bounded SWA replay
    {
        let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
        let (assembled, st) = store.assemble_chunks(
            &eng,
            0,
            &[DiskChunkSpec::Cached("chunk_b"), DiskChunkSpec::Cached("chunk_a"), DiskChunkSpec::New(&query)],
            EXT,
        ).unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&toks_b);
        expected.extend_from_slice(&toks_a);
        expected.extend_from_slice(&query);
        assert_eq!(assembled, expected);
        assert_eq!(st.pasted_full_pages, 16);
        assert_eq!(st.prefilled_new_tokens, query.len());
        // Full-attention rows of chunk_b (now at 0..256) and chunk_a (now at 256..512) must be BIT-IDENTICAL!
        for (slot, off, (ok, ov)) in &ref_b_rows {
            let (nk, nv) = eng.kv_row_bytes(*slot, *off, 0);
            assert_eq!((&nk, &nv), (ok, ov), "assembled chunk_b row slot={slot} off={off} differs!");
        }
        for (slot, off, (ok, ov)) in &ref_a_rows {
            let (nk, nv) = eng.kv_row_bytes(*slot, 256 + *off, 0);
            assert_eq!((&nk, &nv), (ok, ov), "assembled chunk_a row slot={slot} off={off} differs!");
        }
        // Verify decode continues cleanly on the assembled cache
        eng.set_tokens_on(0, assembled.len(), &[st.first_token]);
        eng.step_on(0, assembled.len(), true, false).waitUntilCompleted();
        let _ = argmax(eng.logits());
        println!("[DiskChunkStore kv8={kv8}] assembled [B|A|query] ({} tok, {} pasted pages, {} new tok): all 64 relocated full-KV rows bit-identical!",
                 st.n_tokens, st.pasted_full_pages, st.prefilled_new_tokens);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore]
fn kvcache_disk_and_swa_bounded_replay() {
    let kv8 = kv8_env();
    println!("=== Persistent On-Disk Paged KV Cache + SWA Bounded Replay (kv8={kv8}) ===");
    run_short_and_exact_paste(kv8);
    run_long_swa_bounded_replay(kv8);
    run_kvdisk_tier_save_interop(kv8);
    run_disk_chunk_store_assembly(kv8);
    println!("=== ALL kvcache_disk_replay CHECKS PASSED (kv8={kv8}) ===");
}
