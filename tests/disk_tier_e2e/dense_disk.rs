//! The dense disk tier (`--kv-disk` on the position rings) is bit-identical to a resident run, fp16
//! and kv8: the same prompt and teacher-forced tokens, every logit of every step compared as raw f32
//! bits plus the K/V rows of positions that live in the file. Needs the IQ4_XS model and a GPU;
//! ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test dense_disk_bitexact -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit cache. Two processes: the resident run writes the reference, the tiered
//! run replays the tokens -- the first engine has to be gone before the second one is mapped.

use inkling::engine::{Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK, HD, N_SLOT};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

/// Serialize the two 14 GiB GPU tests in this binary so `cargo test --test dense_disk_bitexact -- --ignored`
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
    // the tier writes the cold part of both kinds to the file: sample the oldest positions, the
    // boundary area and the newest rows (which are in the hot ring)
    for slot in 0..N_SLOT {
        let (swa, _) = eng.slot_kind[slot];
        let oldest = if swa { n_pos.saturating_sub(inkling::engine::EXT) } else { 0 };
        for pos in [oldest, oldest + 1, n_prompt / 2, n_prompt, n_pos / 2, n_pos - 1] {
            if pos < n_pos && !out.iter().any(|r| r.0 == slot && r.1 == pos) {
                let (k, v) = eng.kv_row_bytes(slot, pos, 0);
                out.push((slot, pos, k, v));
            }
        }
    }
    println!("  {} rows sampled ({} bytes per K or V row)", out.len(), HD * if eng.kv8 { 1 } else { 2 });
    out
}

/// Prefill and run `steps` decode steps. Returns the logits after the prefill and after every step,
/// the tokens, the sampled K/V rows and the K/V byte accounting of the run.
fn collect(ctx: usize, prompt: &[u32], feed: Option<&[u32]>, steps: usize, kv8: bool, disk: bool)
    -> (Vec<Vec<f32>>, Vec<u32>, Vec<Row>, [usize; 4]) {
    KV_DISK.store(disk, std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
    assert!(!eng.paged_decode(), "this test is the dense path");
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD, "Engine must enable --loop-cd by default");
    let tk = Tokenizer::load(&eng.g);
    let mut s = Session::new(&eng, &tk);
    s.prefill(prompt);
    let mut out = vec![eng.logits().to_vec()];
    let mut fed = Vec::with_capacity(steps);
    let mut warm = false;
    for i in 0..steps {
        let t = match feed { Some(f) => f[i], None => eng.logits().iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 };
        fed.push(t);
        eng.set_tokens(s.n_past, &[t]);
        eng.gen_reserve(s.n_past);       // the tier is entered (or resized) here, with nothing in flight
        eng.step(s.n_past, true, false).waitUntilCompleted();
        out.push(eng.logits().to_vec());
        s.n_past += 1;
        warm |= eng.dense_tier_on();
    }
    // a second prefill after a tiered decode: `tier_leave` puts the whole cache back in memory for the
    // prefill and the first decode step after it enters the tier again
    let more: Vec<u32> = prompt[..32].iter().map(|&t| t.wrapping_mul(31).wrapping_add(7) % 50_000).collect();
    s.prefill(&more);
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
    let acc = [eng.kv_bytes(), eng.kv_exact_bytes(s.n_past), eng.kv_disk_bytes(s.n_past), warm as usize];
    if disk {
        assert!(warm, "the tier never engaged: this case does not exercise it");
        assert!(acc[2] > 0, "no position is only in the file");
    } else {
        assert_eq!(acc[2], 0, "nothing is on disk without --kv-disk");
    }
    (out, fed, rows, acc)
}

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
    if std::env::var("DENSE_DISK_ROLE").is_err() {
        let exe = std::env::current_exe().unwrap();
        for role in ["resident", "disk"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "dense_disk::dense_disk_is_bit_identical", "--ignored", "--nocapture"])
                .env("DENSE_DISK_ROLE", role).env("DENSE_DISK_CTX", ctx.to_string())
                .env("DENSE_DISK_NS", n_prompt.to_string()).env("DENSE_DISK_STEPS", steps.to_string())
                .env("DENSE_DISK_FILE", path)
                .env_remove("INK_PAGED_KV")
                .status().unwrap();
            assert!(st.success(), "{role} pass failed");
        }
        return;
    }
    let role = std::env::var("DENSE_DISK_ROLE").unwrap();
    let kv8 = std::env::var("INK_KV8").is_ok();
    let pr = prompt(n_prompt);
    if role == "resident" {
        let (logits, fed, rows, acc) = collect(ctx, &pr, None, steps, kv8, false);
        eprintln!("resident: K/V {} bytes (all in memory {})", acc[0], acc[1]);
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
                println!("slot {s} pos {p} DIFFERS: {} K bytes, {} V bytes; ref K {:?} got K {:?}",
                         dk.len(), dv.len(), &rk[..8], &k[..8]);
                bad += 1;
            }
        }
        println!("{} sampled K/V rows: {bad} differ", rows.len());
        let worst = compare(&ref_logits, &logits);
        println!("ctx {ctx}: {} positions x {} logits, max abs diff {worst:e}", ref_logits.len(), ref_logits[0].len());
        println!("tiered: K/V {} bytes in memory, {} bytes on disk, {} on disk all-in-memory", acc[0], acc[2], acc[1]);
        assert!(worst == 0.0, "ctx {ctx}: the tiered logits differ from the resident ones");
        assert_eq!(bad, 0, "a row only in the file differs from the resident one");
    }
}

#[test]
#[ignore]
fn dense_disk_is_bit_identical() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let envn = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    if std::env::var("DENSE_DISK_ROLE").is_ok() {
        let ctx = envn("DENSE_DISK_CTX", 1024);
        case(ctx, envn("DENSE_DISK_NS", 700), envn("DENSE_DISK_STEPS", 96), &std::env::var("DENSE_DISK_FILE").unwrap());
        return;
    }
    let dir = std::env::temp_dir();
    // per-process names: two checkouts (or a rerun) must not share the parent's dump files
    let tag = format!("{}-{}", if std::env::var("INK_KV8").is_ok() { "kv8" } else { "fp16" }, std::process::id());
    case(1024, 700, 96, &format!("{}/dense-disk-1024-{tag}.bin", dir.to_str().unwrap()));
    // a prompt that fits entirely before the tier is entered: everything is spilled at `TIER_MIN`
    case(1088, 512, 96, &format!("{}/dense-disk-1088-{tag}.bin", dir.to_str().unwrap()));
    // past the sliding window: the swa ring wraps, so its file reads cross the ring seam
    if std::env::var("DENSE_DISK_FULL").is_ok() {
        case(2112, 1200, 96, &format!("{}/dense-disk-2112-{tag}.bin", dir.to_str().unwrap()));
    }
}

/// `--loop-cd` identity (`1e-30` and `1 --loop-cd-pass 2`) and default contrast (`DEFAULT_LOOP_CD`) on
/// dense resident and dense `--kv-disk` (fp16 and `INK_KV8=1`), single process.
#[test]
#[ignore]
fn dense_disk_loop_cd_identity() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    std::env::remove_var("INK_PAGED_KV");
    let kv8 = std::env::var("INK_KV8").is_ok();
    KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed);
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1024, kv8, streams: 1, ..Default::default() });
    assert!(!eng.paged_decode(), "this test is the dense path");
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
            warm |= eng.dense_tier_on();
        }
        assert_eq!(warm, expect_tier, "dense tier engagement mismatch (expect_tier={expect_tier})");
        if expect_tier { assert!(eng.kv_disk_bytes(s.n_past) > 0, "no position is only in the file"); }
        let rows = sample_rows(&eng, pr.len(), s.n_past);
        (out, fed, rows)
    };

    for (label, n_prompt, steps, expect_tier) in [("dense-resident", 128usize, 16usize, false), ("dense-disk", 700, 32, true)] {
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
