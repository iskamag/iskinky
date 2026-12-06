//! Paged decode with and without the disk tier (`--kv-disk` + `INK_PAGED_KV=1`), bit for bit: the same
//! prompt, the same teacher-forced tokens, every logit of every step compared as raw f32 bits plus the
//! K/V rows of full-attention slots the tier has spilled to its file. Needs the IQ4_XS model and a GPU;
//! ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_disk_bitexact -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit page variant. `PAGED_DISK_FULL=1` adds the 2K-context case. Two processes:
//! the resident run writes the reference, the tiered run replays the tokens — the first engine has to be
//! gone before the second one is mapped.

use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK, HD, N_SLOT};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

/// Serialize the two 14 GiB GPU tests in this binary so `cargo test --test paged_disk_bitexact -- --ignored`
/// does not OOM without `--test-threads=1` (child processes run in separate address spaces).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

/// one sampled row: (slot, position, K bytes, V bytes) of KV group 0
type Row = (usize, usize, Vec<u8>, Vec<u8>);

fn sample_rows(eng: &Engine, n_prompt: usize, n_pos: usize) -> Vec<Row> {
    let mut out: Vec<Row> = Vec::new();
    // full-attention slots hold every position: sample a page that was spilled first (position 0), ones
    // from the middle of the prompt and the newest
    for slot in 0..N_SLOT {
        if eng.slot_kind[slot].0 { continue; }
        for pos in [0, n_prompt / 3, n_prompt / 2, n_prompt, n_pos / 2, n_pos - 1] {
            if pos < n_pos && !out.iter().any(|r| r.0 == slot && r.1 == pos) {
                let (k, v) = eng.kv_row_bytes(slot, pos, 0);
                out.push((slot, pos, k, v));
            }
        }
    }
    // sliding-window slots only keep their window: the newest position
    for slot in 0..N_SLOT {
        if !eng.slot_kind[slot].0 { continue; }
        let (k, v) = eng.kv_row_bytes(slot, n_pos - 1, 0);
        out.push((slot, n_pos - 1, k, v));
    }
    println!("  {} rows sampled ({} bytes per K or V row)", out.len(), HD * if eng.kv8 { 1 } else { 2 });
    out
}

/// Prefill and run `steps` decode steps. Returns the logits after the prefill and after every step, the
/// tokens, the sampled K/V rows and the K/V byte accounting of the run.
fn collect(ctx: usize, prompt: &[u32], feed: Option<&[u32]>, steps: usize, kv8: bool, disk: bool)
    -> (Vec<Vec<f32>>, Vec<u32>, Vec<Row>, [usize; 5]) {
    KV_DISK.store(disk, std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
    assert!(eng.paged_decode(), "this test is the paged path");
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD, "Engine must enable --loop-cd by default");
    let tk = Tokenizer::load(&eng.g);
    let mut s = Session::new(&eng, &tk);
    s.prefill(prompt);
    let mut out = vec![eng.logits().to_vec()];
    let mut fed = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = match feed { Some(f) => f[i], None => eng.logits().iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 };
        fed.push(t);
        eng.set_tokens(s.n_past, &[t]);
        eng.gen_reserve(s.n_past);       // --kv-disk swaps the pool in here, with nothing in flight
        eng.step(s.n_past, true, false).waitUntilCompleted();
        out.push(eng.logits().to_vec());
        s.n_past += 1;
    }
    // a second prompt after a tiered decode: the prefill brings every spilled page back into the pool
    // and the decode after it tiers again (enter -> leave -> enter)
    let more = prompt[..32].to_vec();
    s.prefill(&all_more(&more, steps));
    out.push(eng.logits().to_vec());
    for _ in 0..8 {
        let t = match feed { Some(f) => f[fed.len()], None => eng.logits().iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 };
        fed.push(t);
        eng.set_tokens(s.n_past, &[t]);
        eng.gen_reserve(s.n_past);
        eng.step(s.n_past, true, false).waitUntilCompleted();
        out.push(eng.logits().to_vec());
        s.n_past += 1;
    }
    let rows = sample_rows(&eng, prompt.len(), s.n_past);
    // accounting: the pool, the file and the staging must add up to the layout the tier reports
    let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
    let n_full = N_SLOT - n_swa;
    let swa_pages = inkling::paged::swa_pages(eng.chunk);
    let ctx_pages = eng.max_ctx.div_ceil(inkling::paged::KV_BLK);
    let (pool, spilled, staging, pb) = match eng.pg_disk_layout() {
        Some(l) => (l.pool_pages, l.spilled_pages, if eng.pg_tier_on() { l.staging_bytes() } else { 0 }, l.page_bytes),
        None => (ctx_pages, 0, 0, eng.kind_page_bytes(1)),
    };
    let swa_pb = eng.kind_page_bytes(0);
    let tail_swa = if eng.slot_kivi(true) { inkling::kivi::tail_region_bytes(1, n_swa) } else { 0 };
    let tail_full = if eng.slot_kivi(false) { inkling::kivi::tail_region_bytes(1, n_full) } else { 0 };
    let expected_pool = n_swa * swa_pages * swa_pb + tail_swa + n_full * pool * pb + tail_full + (swa_pages + ctx_pages) * 8;
    println!("  layout: {spilled} of {ctx_pages} full pages in the file, pool {pool} pages, staging {staging} bytes, disk {} bytes",
             spilled * n_full * pb);
    assert_eq!(eng.paged_bytes(), expected_pool, "paged_bytes does not match the layout");
    // + 32: the two 16-byte placeholders the dense rings leave behind in paged mode
    assert_eq!(eng.kv_bytes(), eng.paged_bytes() + staging + 32, "kv_bytes does not match the layout");
    assert_eq!(eng.kv_disk_bytes(s.n_past), spilled * n_full * pb, "kv_disk_bytes does not match the file");
    let acc = [eng.paged_bytes(), eng.kv_bytes(), eng.kv_disk_bytes(s.n_past), spilled, ctx_pages];
    (out, fed, rows, acc)
}

/// the second prefill's tokens: distinct from the first prompt so the rows cannot agree by accident
fn all_more(seed: &[u32], steps: usize) -> Vec<u32> { seed.iter().map(|&t| (t.wrapping_mul(31).wrapping_add(steps as u32)) % 50_000).collect() }

fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let mut worst = 0f32;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len());
        let mut step = 0f32;
        for (&p, &q) in x.iter().zip(y) {
            if p.to_bits() != q.to_bits() { step = step.max((p - q).abs()); worst = worst.max(step); }
        }
        println!("  step {i}: max abs diff {step:e}");
    }
    worst
}

fn dump(path: &str, logits: &[Vec<f32>], fed: &[u32], rows: &[Row]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    b.extend_from_slice(&(logits[0].len() as u32).to_le_bytes());
    b.extend_from_slice(&(fed.len() as u32).to_le_bytes());
    b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for v in logits { for &x in v { b.extend_from_slice(&x.to_le_bytes()); } }
    for &x in fed { b.extend_from_slice(&x.to_le_bytes()); }
    for (slot, pos, k, v) in rows {
        b.extend_from_slice(&(*slot as u32).to_le_bytes());
        b.extend_from_slice(&(*pos as u32).to_le_bytes());
        b.extend_from_slice(&(k.len() as u32).to_le_bytes());
        b.extend_from_slice(k);
        b.extend_from_slice(v);
    }
    std::fs::write(path, b).unwrap();
}

fn load(path: &str) -> (Vec<Vec<f32>>, Vec<u32>, Vec<Row>) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (np, nv, nf, nr) = (u(0), u(4), u(8), u(12));
    let mut o = 16;
    let mut logits = Vec::new();
    for _ in 0..np { logits.push((0..nv).map(|_| { let x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect::<Vec<f32>>()); }
    let fed: Vec<u32> = (0..nf).map(|_| { let x = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect();
    let mut rows = Vec::new();
    for _ in 0..nr {
        let (slot, pos, n) = (u(o), u(o + 4), u(o + 8));
        o += 12;
        let k = b[o..o + n].to_vec(); o += n;
        let v = b[o..o + n].to_vec(); o += n;
        rows.push((slot, pos, k, v));
    }
    (logits, fed, rows)
}

fn case(ctx: usize, n_prompt: usize, steps: usize, path: &str) {
    let pr = prompt(n_prompt);
    if std::env::var("PAGED_DISK_ROLE").is_err() {
        let exe = std::env::current_exe().unwrap();
        for role in ["resident", "disk"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "paged_disk::paged_disk_is_bit_identical", "--ignored", "--nocapture"])
                .env("PAGED_DISK_ROLE", role).env("PAGED_DISK_CTX", ctx.to_string())
                .env("PAGED_DISK_NS", n_prompt.to_string()).env("PAGED_DISK_STEPS", steps.to_string())
                .env("PAGED_DISK_FILE", path)
                .status().unwrap();
            assert!(st.success(), "{role} pass failed");
        }
        return;
    }
    let role = std::env::var("PAGED_DISK_ROLE").unwrap();
    let kv8 = std::env::var("INK_KV8").is_ok();
    std::env::set_var("INK_PAGED_KV", "1");
    if role == "resident" {
        let (logits, fed, rows, acc) = collect(ctx, &pr, None, steps, kv8, false);
        assert_eq!(acc[2], 0, "nothing is on disk without --kv-disk");
        eprintln!("resident: paged {} bytes, K/V {} bytes", acc[0], acc[1]);
        dump(path, &logits, &fed, &rows);
    } else {
        let (ref_logits, fed, ref_rows) = load(path);
        let (logits, fed2, rows, acc) = collect(ctx, &pr, Some(&fed), steps, kv8, true);
        assert_eq!(fed, fed2);
        assert_eq!(ref_rows.len(), rows.len());
        let mut bad = 0;
        for ((rs, rp, rk, rv), (s, p, k, v)) in ref_rows.iter().zip(&rows) {
            assert_eq!((rs, rp), (s, p));
            if rk != k || rv != v {
                let dk: Vec<usize> = (0..rk.len()).filter(|&d| rk[d] != k[d]).collect();
                let dv: Vec<usize> = (0..rv.len()).filter(|&d| rv[d] != v[d]).collect();
                println!("slot {s} pos {p} DIFFERS: {} K bytes, {} V bytes {:?}", dk.len(), dv.len(), &dv[..dv.len().min(8)]);
                bad += 1;
            }
        }
        println!("{} sampled K/V rows: {bad} differ", rows.len());
        let worst = compare(&ref_logits, &logits);
        println!("ctx {ctx}: {} positions x {} logits, max abs diff {worst:e}", ref_logits.len(), ref_logits[0].len());
        assert!(worst == 0.0, "ctx {ctx}: the tiered logits differ from the resident ones");
        assert_eq!(bad, 0, "a spilled K/V row differs from the resident one");
        assert!(acc[3] > 0, "no page left the pool: this case does not exercise the tier ({} of {} pages spilled)", acc[3], acc[4]);
        println!("tiered: paged {} bytes, K/V {} bytes, {} bytes of pages only on disk", acc[0], acc[1], acc[2]);
    }
}

#[test]
#[ignore]
fn paged_disk_is_bit_identical() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let envn = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    if std::env::var("PAGED_DISK_ROLE").is_ok() {
        let ctx = envn("PAGED_DISK_CTX", 1024);
        case(ctx, envn("PAGED_DISK_NS", 700), envn("PAGED_DISK_STEPS", 96), &std::env::var("PAGED_DISK_FILE").unwrap());
        return;
    }
    let dir = std::env::temp_dir();
    // per-process names: two checkouts (or a rerun) must not share the parent's dump files
    let tag = std::process::id();
    let dir = dir.to_str().unwrap().to_string();
    case(1024, 700, 96, &format!("{dir}/paged-disk-1024-{tag}.bin"));
    // a pool that starts out holding the whole prompt: the first steps read every key from the pool and
    // only later from the file (the combine is the fused one until the first page leaves)
    case(1088, 512, 96, &format!("{dir}/paged-disk-1088-{tag}.bin"));
    // a 2K context spills four times as many pages and divides the cold part into several rounds
    if std::env::var("PAGED_DISK_FULL").is_ok() { case(2112, 1500, 128, &format!("{dir}/paged-disk-2112-{tag}.bin")); }
}

/// `--loop-cd` identity (`1e-30` and `1 --loop-cd-pass 2`) and default contrast (`DEFAULT_LOOP_CD`) on
/// paged resident and paged `--kv-disk` (fp16 and `INK_KV8=1`), single process.
#[test]
#[ignore]
fn paged_disk_loop_cd_identity() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("INK_PAGED_KV", "1");
    let kv8 = std::env::var("INK_KV8").is_ok();
    KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1024, kv8, streams: 1, ..Default::default() });
    assert!(eng.paged_decode(), "this test is the paged path");
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD, "Engine must enable --loop-cd by default");
    let tk = Tokenizer::load(&eng.g);

    let run_one = |pr: &[u32], steps: usize, feed: Option<&[u32]>, alpha: f32, pass: usize, expect_tier: bool| {
        eng.loop_cd.set(alpha);
        eng.loop_cd_pass.set(pass);
        let mut s = Session::new(&eng, &tk);
        s.prefill(pr);
        let mut out = vec![eng.logits().to_vec()];
        let mut fed = Vec::with_capacity(steps);
        let mut warm = false;
        for i in 0..steps {
            let t = match feed {
                Some(f) => f[i],
                None => eng.logits().iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32,
            };
            fed.push(t);
            eng.set_tokens(s.n_past, &[t]);
            eng.gen_reserve(s.n_past);
            eng.step(s.n_past, true, false).waitUntilCompleted();
            out.push(eng.logits().to_vec());
            s.n_past += 1;
            warm |= eng.pg_tier_on();
        }
        assert_eq!(warm, expect_tier, "paged tier engagement mismatch (expect_tier={expect_tier})");
        if expect_tier {
            assert!(eng.pg_disk_layout().is_some_and(|l| l.spilled_pages > 0), "no page left the pool");
        }
        let rows = sample_rows(&eng, pr.len(), s.n_past);
        (out, fed, rows)
    };

    for (label, n_prompt, steps, expect_tier) in [("paged-resident", 128usize, 16usize, false), ("paged-disk", 700, 32, true)] {
        let pr = prompt(n_prompt);
        let (base_l, fed, base_r) = run_one(&pr, steps, None, 0.0, 0, expect_tier);
        for (alpha, pass, name, check_from, ident_eps) in [
            (1e-30f32, 0usize, "--loop-cd 1e-30", Some(0usize), crate::CD_ALPHA_FLOOR_EPS),
            // decode steps re-run the exact same decode tail with the same conv state (2z - z = z);
            // prefill step 0 contrasts prefill int8 GEMM against decode tail + post-tail conv state
            (1.0, 2, "--loop-cd 1 --loop-cd-pass 2", Some(1usize), 0.0),
            (DEFAULT_LOOP_CD, 0, "default --loop-cd", None, 0.0),
        ] {
            let (l, _, r) = run_one(&pr, steps, Some(&fed), alpha, pass, expect_tier);
            assert_eq!(base_r, r, "{label} {name}: K/V rows differ from plain run");
            let from = check_from.unwrap_or(0);
            let worst = compare(&base_l[from..], &l[from..]);
            println!("{label} ({}) {name}: {} compared steps max abs diff {worst:e}", if kv8 { "kv8" } else { "fp16" }, l.len() - from);
            if check_from.is_some() {
                assert!(worst <= ident_eps, "{label} {name}: identity logits differ (max {worst:e}, eps {ident_eps:e})");
            } else {
                assert!(worst > 0.0, "{label} {name}: default loop-cd had no effect on logits");
            }
        }
    }
}
