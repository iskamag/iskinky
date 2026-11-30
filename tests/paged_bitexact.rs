//! Dense vs paged single-stream decode, bit for bit: identical prompt, teacher-forced tokens, every
//! logit of every step compared as raw f32 bits (and the K/V row of every slot at the first decoded
//! position). Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_bitexact -- --ignored --nocapture
//!
//! The test runs itself twice, one engine per process (dense writes the tokens and logits, paged
//! replays them). Loading a second 14 GiB engine into the same process is what the fault below is
//! about: the first run's engine has to be gone before the second one is mapped.

use inkling::engine::{Engine, HD, NKV, N_SLOT};
use inkling::paged::KV_BLK;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

thread_local! { static ROWS: std::cell::RefCell<Option<Vec<(Vec<u16>, Vec<u16>)>>> = const { std::cell::RefCell::new(None) }; }

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13)) % 50_000) as u32).collect() }

/// K and V of group 0 for one (slot, position), wherever the cache is: the dense ring or the page pool
fn kv_row(eng: &Engine, slot: usize, pos: usize) -> (Vec<u16>, Vec<u16>) {
    let (swa, i) = eng.slot_kind[slot];
    let read = |buf: &inkling::metal::Buf, base: usize| -> Vec<u16> {
        let p = buf.contents().as_ptr() as *const u16;
        unsafe { std::slice::from_raw_parts(p.add(base), HD) }.to_vec()
    };
    if let Some(p) = eng.paged.borrow().as_ref() {
        let (class, table) = if swa { (&p.swa, &p.seq.swa) } else { (&p.full, &p.seq.full) };
        let pid = table.entries[table.index_of(pos / KV_BLK)];
        assert!(pid != u32::MAX, "page {pos} is not mapped");
        let k = class.row(pid, i, 0, 0, pos % KV_BLK);
        let v = class.row(pid, i, 1, 0, pos % KV_BLK);
        (read(&class.buf, k), read(&class.buf, v))
    } else {
        let (kb, vb, cap) = eng.kv_slot(slot);
        let buf = if swa { eng.kv_swa.borrow() } else { eng.kv_full.borrow() };
        let idx = if swa { pos % cap as usize } else { pos };
        (read(&buf, kb as usize + idx * HD), read(&buf, vb as usize + idx * HD))
    }
}

/// prefill `prompt` and run `steps` decode steps. `feed` (the paged pass) forces the tokens and the
/// paged run must reproduce the dense logits bit for bit. Returns the logits after the prefill and
/// after every step, the tokens, the K/V rows at `prompt.len()` and the K/V bytes held at the end.
fn collect(ctx: usize, prompt: &[u32], feed: Option<&[u32]>, steps: usize) -> (Vec<Vec<f32>>, Vec<u32>, Vec<(Vec<u16>, Vec<u16>)>, usize) {
    let eng = Engine::load(&model(), ctx);
    let tk = Tokenizer::load(&eng.g);
    let mut s = Session::new(&eng, &tk);
    let first = s.prefill(prompt);
    let mut out = vec![eng.logits().to_vec()];
    let mut fed = Vec::with_capacity(steps);
    let mut tok = first;
    for i in 0..steps {
        let t = match feed { Some(f) => f[i], None => eng.logits().iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 };
        fed.push(t);
        eng.set_tokens(s.n_past, &[t]);
        eng.step(s.n_past, true, false).waitUntilCompleted();
        s.n_past += 1;
        tok = t;
        out.push(eng.logits().to_vec());
    }
    let _ = tok;
    let rows: Vec<(Vec<u16>, Vec<u16>)> = (0..N_SLOT).map(|sl| kv_row(&eng, sl, prompt.len())).collect();
    let bytes = eng.kv_bytes();
    (out, fed, rows, bytes)
}

fn lse(v: &[f32]) -> f32 { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() }

fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let mut worst = 0f32;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len());
        let (lx, ly) = (lse(x), lse(y));
        let mut step = 0f32;
        for (&p, &q) in x.iter().zip(y) {
            if p.to_bits() != q.to_bits() {
                step = step.max((p - q).abs());
                if p != q { let _ = ((p - lx).exp() as f64) * (((p - lx) - (q - ly)) as f64); }
                worst = worst.max((p - q).abs());
            }
        }
        println!("  step {i}: max abs diff {step:e}");
    }
    worst
}

fn dump(path: &str, logits: &[Vec<f32>], fed: &[u32], rows: &[(Vec<u16>, Vec<u16>)]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    b.extend_from_slice(&(logits[0].len() as u32).to_le_bytes());
    b.extend_from_slice(&(fed.len() as u32).to_le_bytes());
    for v in logits { for &x in v { b.extend_from_slice(&x.to_le_bytes()); } }
    for &x in fed { b.extend_from_slice(&x.to_le_bytes()); }
    for (k, v) in rows { for &x in k.iter().chain(v.iter()) { b.extend_from_slice(&x.to_le_bytes()); } }
    std::fs::write(path, b).unwrap();
}

fn load(path: &str) -> (Vec<Vec<f32>>, Vec<u32>, Vec<(Vec<u16>, Vec<u16>)>) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (np, nv, nf) = (u(0), u(4), u(8));
    let mut o = 12;
    let mut logits = Vec::new();
    for _ in 0..np { logits.push((0..nv).map(|_| { let x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect::<Vec<f32>>()); }
    let fed: Vec<u32> = (0..nf).map(|_| { let x = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; x }).collect();
    let mut rows = Vec::new();
    for _ in 0..N_SLOT {
        let k = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        let v = (0..HD).map(|_| { let x = u16::from_le_bytes(b[o..o + 2].try_into().unwrap()); o += 2; x }).collect();
        rows.push((k, v));
    }
    (logits, fed, rows)
}

fn case(ctx: usize, n_prompt: usize, steps: usize, path: &str) {
    let pr = prompt(n_prompt);
    if std::env::var("PAGED_TEST_ROLE").is_err() {
        let exe = std::env::current_exe().unwrap();
        for role in ["dense", "paged"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "paged_decode_is_bit_identical", "--ignored", "--nocapture"])
                .env("PAGED_TEST_ROLE", role).env("PAGED_TEST_CTX", ctx.to_string())
                .env("PAGED_TEST_NS", n_prompt.to_string()).env("PAGED_TEST_STEPS", steps.to_string())
                .env("PAGED_TEST_FILE", path)
                .status().unwrap();
            assert!(st.success(), "{role} pass failed");
        }
        return;
    }
    let role = std::env::var("PAGED_TEST_ROLE").unwrap();
    if role == "dense" {
        std::env::remove_var("INK_PAGED_KV");
        let (logits, fed, rows, bytes) = collect(ctx, &pr, None, steps);
        eprintln!("dense: {bytes} bytes of K/V at {} tokens", n_prompt + steps);
        dump(&path, &logits, &fed, &rows);
    } else {
        std::env::set_var("INK_PAGED_KV", "1");
        let (ref_logits, fed, ref_rows) = load(&path);
        let (logits, fed2, rows, bytes) = collect(ctx, &pr, Some(&fed), steps);
        assert_eq!(fed, fed2);
        let mut bad = 0;
        for sl in 0..N_SLOT {
            if ref_rows[sl] != rows[sl] {
                let dk = &ref_rows[sl].0; let pk = &rows[sl].0;
                let dv = &ref_rows[sl].1; let pv = &rows[sl].1;
                let kd: Vec<usize> = (0..HD).filter(|&d| dk[d] != pk[d]).collect();
                let vd: Vec<usize> = (0..HD).filter(|&d| dv[d] != pv[d]).collect();
                println!("slot {sl} ({}) DIFFERS: {} K dims, {} V dims {} first V {:?} vs {:?}",
                         if sl < 6 { "full" } else { "swa" }, kd.len(), vd.len(),
                         if vd.is_empty() { "none".to_string() } else { format!("{:?}", &vd[..vd.len().min(6)]) },
                         if vd.is_empty() { [0u16; 3] } else { [dv[vd[0]], dv[(vd[0]+1).min(HD-1)], dv[(vd[0]+2).min(HD-1)]] },
                         if vd.is_empty() { [0u16; 3] } else { [pv[vd[0]], pv[(vd[0]+1).min(HD-1)], pv[(vd[0]+2).min(HD-1)]] });
                bad += 1;
            }
        }
        if bad == 0 { println!("K/V rows at pos {n_prompt}: all {N_SLOT} slots byte-identical"); }
        let worst = compare(&ref_logits, &logits);
        println!("ctx {ctx}: {} positions x {} logits, max abs diff {worst:e}", ref_logits.len(), ref_logits[0].len());
        println!("paged: {bytes} bytes of K/V at {} tokens", n_prompt + steps);
        assert!(worst == 0.0, "ctx {ctx}: dense and paged logits differ");
        assert_eq!(bad, 0);
    }
}

#[test]
#[ignore]
fn paged_decode_is_bit_identical() {
    if let Ok(role) = std::env::var("PAGED_TEST_ROLE") {
        let envn = |k: &str, d: usize| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
        let ctx = envn("PAGED_TEST_CTX", 1024);
        case(ctx, envn("PAGED_TEST_NS", 100), envn("PAGED_TEST_STEPS", 8), &std::env::var("PAGED_TEST_FILE").unwrap());
        let _ = role;
        return;
    }
    let dir = std::env::temp_dir();
    let dir = dir.to_str().unwrap().to_string();
    case(1024, 100, 8, &format!("{dir}/paged-1024.bin"));
    case(1024, 1000, 16, &format!("{dir}/paged-1024b.bin"));
    // the 4K case is what the design asks for; opt in because it holds dense + paged at once
    if std::env::var("PAGED_TEST_FULL").is_ok() { case(4160, 4096, 16, &format!("{dir}/paged-4160.bin")); }
}
