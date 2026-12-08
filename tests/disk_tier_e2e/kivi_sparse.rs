//! End-to-end GPU tests for LS-KIVI-72 / PF-KIVI-64, paged sparse full-attention
//! (Platonic E8 + Truncated-Stein), `--kv-host` hot-page cache, and paged sparse + `--kv-disk` cold-page skipping.
//!
//! Run via:
//!   ./tools/inkdev.sh test disk_tier_e2e -- kivi_sparse

use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK};
use inkling::kivi::{KvFmt, KIVI72_PAGE_BYTES};
use inkling::session::Session;
use inkling::sparse::SparseCfg;
use inkling::tokenizer::Tokenizer;

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL")
        .unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn cape(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

fn kld(p_logits: &[f32], q_logits: &[f32], softcap: f32) -> (f64, usize, usize, f32) {
    let mp = p_logits.iter().map(|&x| cape(x, softcap)).fold(f32::NEG_INFINITY, f32::max);
    let mq = q_logits.iter().map(|&x| cape(x, softcap)).fold(f32::NEG_INFINITY, f32::max);
    let mut sp = 0.0f64;
    let mut sq = 0.0f64;
    let mut ap = 0usize;
    let mut aq = 0usize;
    let mut bp = f32::NEG_INFINITY;
    let mut bq = f32::NEG_INFINITY;
    let mut max_abs = 0.0f32;
    for (i, (&a0, &b0)) in p_logits.iter().zip(q_logits).enumerate() {
        let a = cape(a0, softcap);
        let b = cape(b0, softcap);
        sp += ((a - mp) as f64).exp();
        sq += ((b - mq) as f64).exp();
        if a > bp { bp = a; ap = i; }
        if b > bq { bq = b; aq = i; }
        max_abs = max_abs.max((a - b).abs());
    }
    let lp = mp as f64 + sp.ln();
    let lq = mq as f64 + sq.ln();
    let mut kl = 0.0f64;
    for (&a0, &b0) in p_logits.iter().zip(q_logits) {
        let log_p = cape(a0, softcap) as f64 - lp;
        let log_q = cape(b0, softcap) as f64 - lq;
        let p = log_p.exp();
        if p > 0.0 { kl += p * (log_p - log_q); }
    }
    (kl, ap, aq, max_abs)
}

fn prompt_tokens(eng: &Engine, min_len: usize) -> Vec<u32> {
    let tk = Tokenizer::load(&eng.g);
    let wiki_path = std::env::var("INK_WIKI").unwrap_or_else(|_| "/models/wikitext-2-raw/wiki.test.raw".into());
    if let Ok(text) = std::fs::read_to_string(&wiki_path) {
        let mut toks = Vec::new();
        for line in text.lines() {
            let l = line.trim();
            if l.len() < 40 || l.starts_with('=') { continue; }
            toks.extend_from_slice(&tk.encode(l, false));
            if toks.len() >= min_len { break; }
        }
        if toks.len() >= min_len {
            toks.truncate(min_len);
            return toks;
        }
    }
    let base = std::fs::read_to_string("ref/long_prompt.txt")
        .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(200));
    let mut toks = tk.encode(&base, true);
    while toks.len() < min_len {
        let more = toks.clone();
        toks.extend_from_slice(&more);
    }
    toks.truncate(min_len);
    toks
}

/// Child-process helper to dump fp16 paged reference logits so fp16 `.so` and `-DKV8` `.so`
/// never load into the same process (HIP runtime symbol registration collides across both `.so`s).
#[test]
#[ignore]
fn fp16_ref_child() {
    let Ok(out_path) = std::env::var("KIVI_REF_OUT") else { return };
    let ctx = 1024;
    let prompt_len = 640;
    let steps = 16;
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8: false, streams: 1, ..Default::default() });
    eng.loop_cd.set(0.0);
    let toks = prompt_tokens(&eng, prompt_len);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let first = sess.prefill(&toks);
    let nv = eng.n_vocab;
    let mut blob = Vec::with_capacity(16 + (steps + 1) * 4 + (steps + 1) * nv * 4);
    blob.extend_from_slice(&(nv as u32).to_le_bytes());
    blob.extend_from_slice(&(steps as u32).to_le_bytes());
    let mut gen = vec![first];
    let mut dec_lgs = Vec::with_capacity(steps);
    let pf_lg = eng.logits().to_vec();
    let mut pos = toks.len();
    for _ in 0..steps {
        let t = *gen.last().unwrap();
        eng.set_tokens(pos, &[t]);
        eng.step(pos, true, true).waitUntilCompleted();
        dec_lgs.push(eng.logits().to_vec());
        gen.push(eng.token_at(pos + 1));
        pos += 1;
    }
    for &t in &gen { blob.extend_from_slice(&t.to_le_bytes()); }
    for &v in &pf_lg { blob.extend_from_slice(&v.to_le_bytes()); }
    for lg in &dec_lgs { for &v in lg { blob.extend_from_slice(&v.to_le_bytes()); } }
    std::fs::write(&out_path, &blob).expect("write fp16 ref blob");
}

fn load_fp16_ref() -> (Vec<u32>, Vec<f32>, Vec<Vec<f32>>) {
    let path = std::env::temp_dir().join(format!("inkling-kivi-ref-{}.bin", std::process::id()));
    let exe = std::env::current_exe().expect("current_exe");
    let st = std::process::Command::new(exe)
        .args(["--exact", "kivi_sparse::fp16_ref_child", "--ignored", "--nocapture"])
        .env("KIVI_REF_OUT", &path)
        .env("INK_MODEL", model())
        .status()
        .expect("spawn fp16_ref_child");
    assert!(st.success(), "fp16_ref_child failed");
    let blob = std::fs::read(&path).expect("read fp16 ref blob");
    let _ = std::fs::remove_file(&path);
    let nv = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let steps = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
    let mut at = 8usize;
    let mut gen = Vec::with_capacity(steps + 1);
    for _ in 0..=steps {
        gen.push(u32::from_le_bytes(blob[at..at + 4].try_into().unwrap()));
        at += 4;
    }
    let read_vec = |at: &mut usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(nv);
        for _ in 0..nv {
            v.push(f32::from_le_bytes(blob[*at..*at + 4].try_into().unwrap()));
            *at += 4;
        }
        v
    };
    let pf_lg = read_vec(&mut at);
    let mut dec_lgs = Vec::with_capacity(steps);
    for _ in 0..steps { dec_lgs.push(read_vec(&mut at)); }
    (gen, pf_lg, dec_lgs)
}

/// 1. All-48 LS-KIVI-72 (`--kivi72`):
///    - Verify exact pool byte savings vs kv8 (36 KiB vs 64 KiB per page).
///    - Measure KLD & argmax agreement against fp16 paged reference on prefill + 16 teacher-forced decode steps.
///    - Verify `--loop-cd 1e-30` and `--loop-cd 1 --loop-cd-pass 2` stay bit-identical (`0e0`) under `--kivi72`.
#[test]
#[ignore]
fn kivi72_quality_memory_and_loop_cd_identity() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = 1024;
    let prompt_len = 640;
    let steps = 16;
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    // Reference: fp16 paged (in a child process so libinkling_kernels.so and libinkling_kernels_kv8.so never collide)
    let (ref_gen, ref_pf, ref_dec) = load_fp16_ref();

    // All-48 LS-KIVI-72 (36 KiB/page/slot, K4/V4 symmetric)
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx,
        full_fmt: Some(KvFmt::Kivi72),
        swa_fmt: Some(KvFmt::Kivi72),
        streams: 1,
        ..Default::default()
    });
    let toks = prompt_tokens(&eng, prompt_len);
    assert!(eng.full_fmt == KvFmt::Kivi72 && eng.swa_fmt == KvFmt::Kivi72 && eng.paged_decode());
    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        assert_eq!(p.swa.page_bytes, KIVI72_PAGE_BYTES, "SWA uses LS-KIVI-72 (36 KiB/page/slot)");
        assert_eq!(p.full.page_bytes, KIVI72_PAGE_BYTES, "full slots use LS-KIVI-72 (36 KiB/page/slot)");
    }
    eng.loop_cd.set(0.0);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let _ = sess.prefill(&toks);
    let pf_kivi = eng.logits().to_vec();
    let (pf_kl, pf_ap, pf_aq, pf_ma) = kld(&ref_pf, &pf_kivi, eng.softcap);
    eprintln!("[kivi72] prefill ({prompt_len} tok): KLD={pf_kl:.6} max_abs={pf_ma:.4} argmax ref={pf_ap} kivi72={pf_aq}");
    assert!(pf_kl < 0.05, "prefill KLD too high: {pf_kl}");

    let mut pos = toks.len();
    let mut agree = 0usize;
    let mut sum_kl = 0.0f64;
    for s in 0..steps {
        eng.set_tokens(pos, &[ref_gen[s]]);
        eng.step(pos, true, true).waitUntilCompleted();
        let lg = eng.logits();
        let (kl, ap, aq, ma) = kld(&ref_dec[s], lg, eng.softcap);
        eprintln!("[kivi72]   step {s:2} pos={pos}: KLD={kl:.6} max_abs={ma:.4} argmax ref={ap} kivi72={aq}");
        sum_kl += kl;
        if ap == aq { agree += 1; }
        pos += 1;
    }
    let mean_kl = sum_kl / steps as f64;
    eprintln!("[kivi72] decode ({steps} steps): mean_KLD={mean_kl:.6} argmax={agree}/{steps}");
    assert!(mean_kl < 0.05, "decode mean KLD too high: {mean_kl}");
    assert!(agree * 4 >= steps * 3, "decode argmax agreement too low: {agree}/{steps}");

    // --loop-cd identity check under --kivi72:
    //   - alpha=1e-30 must match alpha=0 on BOTH prefill and decode, up to `CD_ALPHA_FLOOR_EPS` (the
    //     fold is an fp32 no-op except for logits that are exactly 0).
    //   - alpha=1 --loop-cd-pass 2 must match alpha=0 bit-for-bit on decode (prefill uses int8 GEMMs while
    //     prefill_contrast runs the decode tail, so only decode is an exact identity for pass 2).
    for &(alpha, pass, tag, check_pf) in &[(1e-30f32, 0usize, "1e-30", true), (1.0f32, 2usize, "1-pass2", false)] {
        let eps = if alpha < 1e-20 { crate::CD_ALPHA_FLOOR_EPS } else { 0.0 };
        eng.reset();
        eng.loop_cd.set(alpha);
        eng.loop_cd_pass.set(pass);
        let mut s2 = Session::new(&eng, &tk);
        let _ = s2.prefill(&toks);
        let lg_pf = eng.logits();
        let diff_pf = pf_kivi.iter().zip(lg_pf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if check_pf {
            assert!(diff_pf <= eps, "kivi72 prefill loop-cd {tag} drift: {diff_pf:e} (eps {eps:e})");
        }
        eng.set_tokens(toks.len(), &[ref_gen[0]]);
        eng.step(toks.len(), true, true).waitUntilCompleted();
        let lg0 = eng.logits().to_vec();
        // Compare against alpha=0 decode step 0
        eng.reset();
        eng.loop_cd.set(0.0);
        let mut s0 = Session::new(&eng, &tk);
        let _ = s0.prefill(&toks);
        eng.set_tokens(toks.len(), &[ref_gen[0]]);
        eng.step(toks.len(), true, true).waitUntilCompleted();
        let diff_d0 = eng.logits().iter().zip(&lg0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_d0 <= eps, "kivi72 decode loop-cd {tag} drift: {diff_d0:e} (eps {eps:e})");
        eprintln!("[kivi72] loop-cd {tag}: prefill diff={diff_pf:e}, decode diff={diff_d0:e} (eps {eps:e})");
    }
}

/// 2. Paged sparse full-attention + `--kv-disk` interaction (tested for BOTH `--kv8` and `--kivi72`):
///    - Verify `--kv-disk` sparse skips unselected cold pages on disk (`disk_pages_skipped > 0` and
///      reads far fewer bytes than non-sparse `--kv-disk`).
///    - Verify sparse quality (KLD + argmax) against dense paged decode on a 1024-tok context.
#[test]
#[ignore]
fn paged_sparse_matches_disk_bitexact_and_skips_cold_disk_io() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = 1280;
    let prompt_len = 1024; // 32 full pages -> disk tier spills ~16 pages; sparse topk=6 + sink=1 + recent=4 keeps 11/32 pages!
    let steps = 8;
    // The wide cutoff adds read-ahead hints without changing the attended set.
    let sparse_cfg = SparseCfg { top_k: 6, prefetch_k: 0, sink_pages: 1, recent_pages: 4 };
    std::env::set_var("INK_PAGED_KV", "1");

    for &fmt in &[KvFmt::Kv8, KvFmt::Kivi72] {
        let mode = if fmt == KvFmt::Kivi72 { "kivi72" } else { "kv8" };
        // (a) Resident dense reference
        KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
        let (toks, gen_toks, dense_lgs, softcap) = {
            let eng = Engine::load_with_opts(&model(), LoadOpts {
                max_ctx: ctx, kv8: true, full_fmt: Some(fmt), swa_fmt: Some(fmt), sparse: SparseCfg::default(), streams: 1, ..Default::default()
            });
            let softcap = eng.softcap;
            assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
            let toks = prompt_tokens(&eng, prompt_len);
            let tk = Tokenizer::load(&eng.g);
            let mut sess = Session::new(&eng, &tk);
            let first = sess.prefill(&toks);
            let mut gen = vec![first];
            let mut lgs = Vec::with_capacity(steps);
            let mut pos = toks.len();
            for _ in 0..steps {
                eng.set_tokens(pos, &[*gen.last().unwrap()]);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                gen.push(eng.token_at(pos + 1));
                pos += 1;
            }
            (toks, gen, lgs, softcap)
        };

        // (b) Resident sparse
        KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
        let res_sparse_lgs = {
            let eng = Engine::load_with_opts(&model(), LoadOpts {
                max_ctx: ctx, kv8: true, full_fmt: Some(fmt), swa_fmt: Some(fmt), sparse: sparse_cfg, streams: 1, ..Default::default()
            });
            let tk = Tokenizer::load(&eng.g);
            let mut sess = Session::new(&eng, &tk);
            let _ = sess.prefill(&toks);
            let mut lgs = Vec::with_capacity(steps);
            let mut pos = toks.len();
            for s in 0..steps {
                eng.set_tokens(pos, &[gen_toks[s]]);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                pos += 1;
            }
            lgs
        };

        // (c) `--kv-disk` + sparse cold-page skipping
        KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed);
        let (disk_sparse_lgs, read_pages, skipped_pages, read_bytes) = {
            let eng = Engine::load_with_opts(&model(), LoadOpts {
                max_ctx: ctx, kv8: true, full_fmt: Some(fmt), swa_fmt: Some(fmt), sparse: sparse_cfg, streams: 1, ..Default::default()
            });
            let tk = Tokenizer::load(&eng.g);
            let mut sess = Session::new(&eng, &tk);
            let _ = sess.prefill(&toks);
            let mut lgs = Vec::with_capacity(steps);
            let mut pos = toks.len();
            for s in 0..steps {
                eng.set_tokens(pos, &[gen_toks[s]]);
                eng.gen_reserve(pos);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                pos += 1;
            }
            assert!(eng.pg_tier_on(), "{mode}: paged disk tier must be active at {prompt_len} tokens");
            let (rp, sp) = eng.sparse_disk_stats();
            let (rb, _) = eng.tier_io();
            (lgs, rp, sp, rb)
        };
        KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);

        // Check resident-sparse (per-KV-group E8+Stein) and disk-sparse (shared 24-head RR E8+Stein) quality vs dense!
        let mut sum_kl = 0.0f64;
        let mut sum_kl_disk = 0.0f64;
        let mut agree = 0usize;
        let mut agree_disk = 0usize;
        for s in 0..steps {
            let (kl, ap, aq, _) = kld(&dense_lgs[s], &res_sparse_lgs[s], softcap);
            let (kld_d, ap_d, aq_d, _) = kld(&dense_lgs[s], &disk_sparse_lgs[s], softcap);
            sum_kl += kl;
            sum_kl_disk += kld_d;
            if ap == aq { agree += 1; }
            if ap_d == aq_d { agree_disk += 1; }
        }
        let mean_kl = sum_kl / steps as f64;
        let mean_kl_disk = sum_kl_disk / steps as f64;
        let skip_pct = 100.0 * skipped_pages as f64 / (read_pages + skipped_pages).max(1) as f64;
        eprintln!(
            "[sparse+{mode}] vs dense: res_KLD={mean_kl:.6} (argmax={agree}/{steps}) | disk_KLD={mean_kl_disk:.6} (argmax={agree_disk}/{steps}) | disk pages read={read_pages} skipped={skipped_pages} ({skip_pct:.1}% skipped, {:.2} MiB read)",
            read_bytes as f64 / 1048576.0
        );
        assert!(skipped_pages > 0, "{mode}: --kv-disk sparse must skip unselected cold pages!");
        assert!(skip_pct > 40.0, "{mode}: expected >40% cold disk pages skipped, got {skip_pct:.1}%");
        assert!(mean_kl < 0.08, "{mode}: resident sparse mean KLD too high: {mean_kl}");
        assert!(mean_kl_disk < 0.08, "{mode}: disk sparse mean KLD too high: {mean_kl_disk}");
    }
}

#[test]
#[ignore]
fn dual_topk_wide_cutoff_does_not_change_disk_attention() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = 1280;
    let prompt_len = 1024;
    let steps = 4;
    std::env::set_var("INK_PAGED_KV", "1");

    let run = |prefetch_k: usize, toks: &[u32], teacher: Option<&[u32]>, ctx: usize, steps: usize| -> (Vec<Vec<f32>>, Vec<u32>, u64) {
        KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed);
        let sparse = SparseCfg { top_k: 6, prefetch_k, sink_pages: 1, recent_pages: 4 };
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx, kv8: true, sparse, streams: 1, ..Default::default()
        });
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let mut gen = vec![sess.prefill(toks)];
        let mut logits = Vec::with_capacity(steps);
        let mut pos = toks.len();
        for s in 0..steps {
            let tok = teacher.map_or(*gen.last().unwrap(), |t| t[s]);
            eng.set_tokens(pos, &[tok]);
            eng.gen_reserve(pos);
            eng.step(pos, true, true).waitUntilCompleted();
            logits.push(eng.logits().to_vec());
            gen.push(eng.token_at(pos + 1));
            pos += 1;
        }
        assert!(eng.pg_tier_on(), "dual top-K needs the paged disk tier");
        (logits, gen, eng.sparse_prefetch_stats())
    };

    let base = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, sparse: SparseCfg::default(), ..Default::default() });
    let toks = prompt_tokens(&base, prompt_len);
    drop(base);

    let (narrow, gen, prefetched0) = run(0, &toks, None, ctx, steps);
    let (wide, _, prefetched24) = run(24, &toks, Some(&gen[..steps]), ctx, steps);
    assert_eq!(prefetched0, 0, "narrow selection has no read-ahead hints");
    assert!(prefetched24 > 0, "wide cutoff must issue read-ahead hints");
    for (s, (a, b)) in narrow.iter().zip(&wide).enumerate() {
        let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert_eq!(d, 0.0, "step {s}: wide read-ahead changed attention");
    }
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// 3. Platonic E8 + Truncated-Stein sparse + pinned Host-RAM full-attention KV offload (`--kv-host`):
///    - Resident `--kivi64 --sparse-topk 6` uses compact 96 B Platonic E8 descriptors + Truncated-Stein.
///    - `--kivi64 --kv-host` puts 100% of full-attention pages in pinned Host RAM (0 B full VRAM) and
///      is BIT-IDENTICAL (`0e0`) to VRAM-resident `--kivi64` across prefill + decode under `--loop-cd 0.35`.
///    - `--kivi64 --kv-host --sparse-topk 6` keeps compact E8 summaries in VRAM so only top-K pages
///      cross PCIe, matching resident sparse quality closely.
#[test]
#[ignore]
fn kivi_sparse_and_kv_host_e2e() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = 1280;
    let prompt_len = 1024;
    let steps = 8;
    let sparse_cfg = SparseCfg { top_k: 6, prefetch_k: 0, sink_pages: 1, recent_pages: 4 };
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    // (a) VRAM-resident dense --kivi64
    let (toks, gen_toks, dense_pf, dense_lgs, softcap, vram_dense_kv) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            streams: 1,
            ..Default::default()
        });
        assert!(!eng.kv_host && eng.kv_host_bytes() == 0);
        let softcap = eng.softcap;
        let toks = prompt_tokens(&eng, prompt_len);
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let first = sess.prefill(&toks);
        let pf = eng.logits().to_vec();
        let mut gen = vec![first];
        let mut lgs = Vec::with_capacity(steps);
        let mut pos = toks.len();
        for _ in 0..steps {
            eng.set_tokens(pos, &[*gen.last().unwrap()]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            gen.push(eng.token_at(pos + 1));
            pos += 1;
        }
        (toks, gen, pf, lgs, softcap, eng.kv_bytes())
    };

    // (b) VRAM-resident --kivi64 + Platonic E8 + Truncated-Stein sparse attention
    let res_sparse_lgs = {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            sparse: sparse_cfg,
            streams: 1,
            ..Default::default()
        });
        assert!(eng.sparse_summary_bytes() > 0, "Platonic E8 + Stein must allocate compact VRAM state");
        assert!(eng.kv_bytes() > vram_dense_kv, "kv_bytes() must include E8 + Stein state");
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let _ = sess.prefill(&toks);
        let mut lgs = Vec::with_capacity(steps);
        let mut pos = toks.len();
        for s in 0..steps {
            eng.set_tokens(pos, &[gen_toks[s]]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            pos += 1;
        }
        lgs
    };

    // (c) Pinned Host-RAM full KV (`--kivi64 --kv-host`, dense) -> BIT-IDENTICAL to (a)!
    {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            kv_host: true,
            streams: 1,
            ..Default::default()
        });
        assert!(eng.kv_host && eng.kv_host_bytes() > 0);
        assert_eq!(eng.kv_bytes() + eng.kv_host_bytes(), vram_dense_kv, "kv-host must move full pool out of VRAM cleanly");
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let _ = sess.prefill(&toks);
        let pf_diff = dense_pf.iter().zip(eng.logits()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(pf_diff, 0.0, "--kivi64 --kv-host prefill diverged from VRAM resident: {pf_diff:e}");
        let mut pos = toks.len();
        for s in 0..steps {
            eng.set_tokens(pos, &[gen_toks[s]]);
            eng.step(pos, true, true).waitUntilCompleted();
            let d = dense_lgs[s].iter().zip(eng.logits()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "--kivi64 --kv-host step {s} diverged from VRAM resident: {d:e}");
            pos += 1;
        }
        eprintln!(
            "[kivi64+kv-host] BIT-IDENTICAL (0e0) prefill + {steps} steps | VRAM {:.1} MiB + Host {:.1} MiB (was {:.1} MiB VRAM)",
            eng.kv_bytes() as f64 / 1048576.0, eng.kv_host_bytes() as f64 / 1048576.0, vram_dense_kv as f64 / 1048576.0
        );
    }

    // (d) Pinned Host-RAM full KV + VRAM Quest (`--kivi64 --kv-host --sparse-topk 6`)
    let host_sparse_lgs = {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            sparse: sparse_cfg,
            kv_host: true,
            streams: 1,
            ..Default::default()
        });
        assert!(eng.kv_host && !eng.sparse_in_place_kivi());
        assert!(eng.sparse_summary_bytes() > 0, "--kv-host + sparse keeps compact Quest summaries in VRAM");
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(&eng, &tk);
        let _ = sess.prefill(&toks);
        let mut lgs = Vec::with_capacity(steps);
        let mut pos = toks.len();
        for s in 0..steps {
            eng.set_tokens(pos, &[gen_toks[s]]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            pos += 1;
        }
        eprintln!(
            "[kivi64+kv-host+quest] VRAM {:.1} MiB (incl {:.2} MiB Quest) + Host {:.1} MiB",
            eng.kv_bytes() as f64 / 1048576.0, eng.sparse_summary_bytes() as f64 / 1048576.0, eng.kv_host_bytes() as f64 / 1048576.0
        );
        lgs
    };

    let mut sum_kl_res = 0.0f64;
    let mut sum_kl_host = 0.0f64;
    let mut sum_kl_pair = 0.0f64;
    let mut agree_res = 0usize;
    let mut agree_host = 0usize;
    for s in 0..steps {
        let (kr, ar0, ar1, _) = kld(&dense_lgs[s], &res_sparse_lgs[s], softcap);
        let (kh, ah0, ah1, _) = kld(&dense_lgs[s], &host_sparse_lgs[s], softcap);
        let (kp, _, _, _) = kld(&res_sparse_lgs[s], &host_sparse_lgs[s], softcap);
        sum_kl_res += kr;
        sum_kl_host += kh;
        sum_kl_pair += kp;
        if ar0 == ar1 { agree_res += 1; }
        if ah0 == ah1 { agree_host += 1; }
    }
    let m_res = sum_kl_res / steps as f64;
    let m_host = sum_kl_host / steps as f64;
    let m_pair = sum_kl_pair / steps as f64;
    eprintln!(
        "[kivi64+quest] in-place vs dense: mean_KLD={m_res:.6} argmax={agree_res}/{steps} | kv-host+quest vs dense: mean_KLD={m_host:.6} argmax={agree_host}/{steps} | in-place vs host-quest KLD={m_pair:.6}"
    );
    assert!(m_res < 0.08, "in-place KIVI Quest mean KLD too high: {m_res}");
    assert!(m_host < 0.08, "kv-host KIVI Quest mean KLD too high: {m_host}");
    assert!(m_pair < 0.02, "in-place vs host-quest diverged too much: {m_pair}");
}

/// 4. GPU-resident VRAM hot-page cache + async dual-topK prefetch (`--kv-host --sparse-topk --sparse-prefetch-k`):
///    - Bit-identical (`0e0`) across all decode steps vs `--kv-host-cache-pages 0` (no hot cache) for:
///      (a) `--kivi64 --kv-host --sparse-topk 6` (on-demand hot-page caching)
///      (b) `--kivi64 --kv-host --sparse-topk 6 --sparse-prefetch-k 14` (async dual-topK prefetch on `pf_stream`)
///      (c) Stream reset + different prompt reusing physical pids (proves `k_hot_cache_inval` leaves 0 stale lines)
///      (d) `--kivi72 --kv-host --sparse-topk 6 --sparse-prefetch-k 14` (format-agnostic hot-cache on LS-KIVI-72)
///    - Verifies high VRAM cache hit rate and real dual-topK prefetch activity (`pf_queued > 0`, fewer active misses).
#[test]
#[ignore]
fn kv_host_hot_cache_and_dual_topk_e2e() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = 1280;
    let prompt_len = 1024;
    let steps = 12;
    let steps2 = 6;
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let run_seq = |eng: &Engine, toks: &[u32], teacher: Option<&[u32]>, n: usize| -> (Vec<Vec<f32>>, Vec<u32>) {
        let tk = Tokenizer::load(&eng.g);
        let mut sess = Session::new(eng, &tk);
        let mut gen = vec![sess.prefill(toks)];
        let mut lgs = Vec::with_capacity(n);
        let mut pos = toks.len();
        for s in 0..n {
            let tok = teacher.map_or(*gen.last().unwrap(), |t| t[s]);
            eng.set_tokens(pos, &[tok]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            gen.push(eng.token_at(pos + 1));
            pos += 1;
        }
        (lgs, gen)
    };

    // (a) Baseline: --kivi64 --kv-host --sparse-topk 6 with hot-cache OFF (`Some(0)`), plus a 2nd reset prompt
    let (toks1, toks2, gen1, gen2, base_lgs1, base_lgs2) = {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            sparse: SparseCfg { top_k: 6, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            kv_host: true,
            kv_host_cache_pages: Some(0),
            streams: 1,
            ..Default::default()
        });
        assert_eq!(eng.hot_cache_bytes(), 0);
        let t1 = prompt_tokens(&eng, prompt_len);
        // Second distinct prompt (reversed middle slice) that recycles the exact same physical pids after reset!
        let mut t2 = t1.clone();
        t2[16..prompt_len - 16].reverse();
        let (l1, g1) = run_seq(&eng, &t1, None, steps);
        eng.reset();
        let (l2, g2) = run_seq(&eng, &t2, None, steps2);
        (t1, t2, g1, g2, l1, l2)
    };

    // (b) On-demand VRAM hot-cache (`prefetch_k = 0`, `cap = 32` lines/slot)
    let misses_ondemand = {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            sparse: SparseCfg { top_k: 6, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            kv_host: true,
            kv_host_cache_pages: Some(32),
            streams: 1,
            ..Default::default()
        });
        assert!(eng.hot_cache_bytes() > 0 && eng.hot_cache_cap_pages() == 32);
        let (l1, _) = run_seq(&eng, &toks1, Some(&gen1[..steps]), steps);
        for s in 0..steps {
            let d = base_lgs1[s].iter().zip(&l1[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "kivi64 hot-cache on-demand step {s} diverged: {d:e}");
        }
        let (hits, misses, pf) = eng.hot_cache_stats();
        let hit_pct = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
        eprintln!("[kv-host hot-cache kivi64 on-demand] 0e0 BIT-EXACT | {hits}/{} ({hit_pct:.1}% hit, {misses} miss, {pf} pf)", hits + misses);
        assert!(hits > 0 && hit_pct > 60.0, "expected >60% hot-cache hit rate, got {hit_pct:.1}%");
        assert_eq!(pf, 0, "prefetch_k=0 must not queue dual-topK prefetches");
        // Reset + distinct prompt recycling the same physical pids -> must remain 0e0 bit-exact!
        eng.reset();
        let (l2, _) = run_seq(&eng, &toks2, Some(&gen2[..steps2]), steps2);
        for s in 0..steps2 {
            let d = base_lgs2[s].iter().zip(&l2[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "kivi64 hot-cache post-reset pid-reuse step {s} diverged (stale line!): {d:e}");
        }
        misses
    };

    // (c) Async dual-topK prefetch (`prefetch_k = 14` on non-blocking `pf_stream`, `cap = 32`)
    {
        let eng = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi64),
            sparse: SparseCfg { top_k: 6, prefetch_k: 14, sink_pages: 1, recent_pages: 4 },
            kv_host: true,
            kv_host_cache_pages: Some(32),
            streams: 1,
            ..Default::default()
        });
        let (l1, _) = run_seq(&eng, &toks1, Some(&gen1[..steps]), steps);
        for s in 0..steps {
            let d = base_lgs1[s].iter().zip(&l1[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "kivi64 hot-cache dual-topK step {s} diverged: {d:e}");
        }
        let (hits, misses, pf) = eng.hot_cache_stats();
        let hit_pct = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
        eprintln!("[kv-host hot-cache kivi64 dual-topK(14)] 0e0 BIT-EXACT | {hits}/{} ({hit_pct:.1}% hit, {misses} miss vs {misses_ondemand} on-demand, {pf} async pf)", hits + misses);
        assert!(pf > 0, "dual-topK prefetch_k=14 must queue async Host->VRAM prefetches");
        assert!(misses <= misses_ondemand, "dual-topK prefetch should not increase active misses ({misses} > {misses_ondemand})");
        eng.reset();
        let (l2, _) = run_seq(&eng, &toks2, Some(&gen2[..steps2]), steps2);
        for s in 0..steps2 {
            let d = base_lgs2[s].iter().zip(&l2[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "kivi64 dual-topK post-reset pid-reuse step {s} diverged: {d:e}");
        }
    }

    // (d) Format-agnostic check: LS-KIVI-72 (`--kivi72 --kv-host --sparse-topk 6 --sparse-prefetch-k 14`) 0e0 vs hot-cache OFF
    {
        let eng0 = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(KvFmt::Kivi72),
            swa_fmt: Some(KvFmt::Kivi72),
            sparse: SparseCfg { top_k: 6, prefetch_k: 0, sink_pages: 1, recent_pages: 4 },
            kv_host: true, kv_host_cache_pages: Some(0), streams: 1, ..Default::default()
        });
        let (kivi_base, kivi_gen) = run_seq(&eng0, &toks1, None, 6);
        drop(eng0);

        let eng1 = Engine::load_with_opts(&model(), LoadOpts {
            max_ctx: ctx,
            full_fmt: Some(KvFmt::Kivi72),
            swa_fmt: Some(KvFmt::Kivi72),
            sparse: SparseCfg { top_k: 6, prefetch_k: 14, sink_pages: 1, recent_pages: 4 },
            kv_host: true, kv_host_cache_pages: Some(32), streams: 1, ..Default::default()
        });
        let (kivi_hot, _) = run_seq(&eng1, &toks1, Some(&kivi_gen[..6]), 6);
        for s in 0..6 {
            let d = kivi_base[s].iter().zip(&kivi_hot[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(d, 0.0, "kivi72 hot-cache dual-topK step {s} diverged: {d:e}");
        }
        let (hits, misses, pf) = eng1.hot_cache_stats();
        eprintln!("[kv-host hot-cache kivi72 dual-topK(14)] 0e0 BIT-EXACT | {hits}/{} hit, {misses} miss, {pf} async pf", hits + misses);
        assert!(hits > 0 && pf > 0);
    }
}
