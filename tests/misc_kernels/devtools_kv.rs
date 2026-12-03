//! The K/V dev tools read every cache layout: `kv_dump` and `kv_screen` on the dense rings and on
//! the page pool, fp16 and kv8. The oracle is the *other* layout: dense and paged prefill produce the
//! same rows and the same prepared queries (docs/paged-kv.md), so both tools must return the same
//! bytes and the same fractions. Needs the IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test devtools_kv -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit records. Two processes: the dense run writes the reference, the paged
//! run replays it -- the first engine has to be gone before the second one is mapped.

use inkling::engine::{Engine, LoadOpts, EXT, NH, NKV, N_SLOT};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(29)) % 50_000) as u32).collect() }

/// every row of a dump must be the row the per-row reader returns, and the payload must end exactly
/// where the layout says (a mis-sized slot or group would leave a tail or miss one)
fn dump_is_consistent(eng: &Engine, n: usize) -> (Vec<u8>, Vec<u8>) {
    let (swa, full) = eng.kv_dump(n);
    let (mut i, mut j) = (0usize, 0usize);
    for slot in 0..N_SLOT {
        let (is_swa, _) = eng.slot_kind[slot];
        let p0 = if is_swa { n.saturating_sub(EXT) } else { 0 };
        for which in 0..2 { for g in 0..NKV {
            let want = eng.kv_rows_bytes(slot, which, g, p0, n);
            let got = if is_swa { &swa[i..i + want.len()] } else { &full[j..j + want.len()] };
            assert_eq!(got, &want[..], "slot {slot} which {which} group {g} at {p0}..{n}");
            if is_swa { i += want.len(); } else { j += want.len(); }
        } }
    }
    assert_eq!((i, j), (swa.len(), full.len()), "dump payload has a tail");
    println!("  kv_dump: {} positions, {} bytes sliding-window + {} bytes full-attention",
             n, swa.len(), full.len());
    (swa, full)
}

/// the query screen on this layout; also checks the prepared queries are finite and not the garbage a
/// half/f32 width mix-up would produce
fn screen(eng: &Engine, n: usize, nq: usize) -> Vec<(f32, f64, f64)> {
    let margins = [8.0f32, 12.0, 17.0, 25.0];
    let out = eng.kv_screen(n, nq, &margins);
    let mut peak = 0f32;
    for t in n - nq..n { for h in 0..NH {
        let (q, _) = eng.prepared_q(t, h);
        peak = peak.max(q.iter().fold(0f32, |m, &x| m.max(x.abs())));
    } }
    assert!(peak > 1e-3, "prepared queries look like the wrong width (peak |q| = {peak:e})");
    assert!(out.iter().all(|&(_, mean, worst)| mean > 0.0 && mean <= 1.0 && worst > 0.0 && worst <= 1.0),
            "a key-share fraction is outside (0, 1]: {out:?}");
    println!("  kv_screen: {nq} queries x {n} keys -> {out:?}");
    out
}

fn dump(path: &str, swa: &[u8], full: &[u8], screen: &[(f32, f64, f64)]) {
    let mut b = Vec::new();
    b.extend_from_slice(&(swa.len() as u64).to_le_bytes());
    b.extend_from_slice(&(full.len() as u64).to_le_bytes());
    b.extend_from_slice(&(screen.len() as u64).to_le_bytes());
    for &(m, x, y) in screen { b.extend_from_slice(&m.to_le_bytes()); b.extend_from_slice(&x.to_le_bytes()); b.extend_from_slice(&y.to_le_bytes()); }
    b.extend_from_slice(swa);
    b.extend_from_slice(full);
    std::fs::write(path, b).unwrap();
}

fn load(path: &str) -> (Vec<u8>, Vec<u8>, Vec<(f32, f64, f64)>) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    let (ns, nf, nm) = (u(0), u(8), u(16));
    let mut o = 24;
    let mut screen = Vec::new();
    for _ in 0..nm {
        let m = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let x = f64::from_le_bytes(b[o + 4..o + 12].try_into().unwrap());
        let y = f64::from_le_bytes(b[o + 12..o + 20].try_into().unwrap());
        screen.push((m, x, y));
        o += 20;
    }
    let swa = b[o..o + ns].to_vec(); o += ns;
    let full = b[o..o + nf].to_vec();
    (swa, full, screen)
}

fn case(ctx: usize, n_short: usize, n_long: usize, nq: usize, path: &str) {
    let kv8 = std::env::var("INK_KV8").is_ok();
    if std::env::var("DEVTOOLS_KV_ROLE").is_err() {
        let exe = std::env::current_exe().unwrap();
        for role in ["dense", "paged"] {
            let st = std::process::Command::new(&exe)
                .args(["--exact", "devtools_kv::dev_tools_read_every_layout", "--ignored", "--nocapture"])
                .env("DEVTOOLS_KV_ROLE", role)
                .env("DEVTOOLS_KV_CTX", ctx.to_string())
                .env("DEVTOOLS_KV_SHORT", n_short.to_string())
                .env("DEVTOOLS_KV_LONG", n_long.to_string())
                .env("DEVTOOLS_KV_NQ", nq.to_string())
                .env("DEVTOOLS_KV_FILE", path)
                .env_remove("INK_PAGED_KV")
                .status().unwrap();
            assert!(st.success(), "{role} pass failed");
        }
        return;
    }
    let paged = std::env::var("DEVTOOLS_KV_ROLE").unwrap() == "paged";
    if paged { std::env::set_var("INK_PAGED_KV", "1"); }
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams: 1, ..Default::default() });
    assert_eq!(eng.paged_decode(), paged, "layout flag did not take");
    let tk = Tokenizer::load(&eng.g);
    let p = prompt(n_long);
    // the screen reads the queries of one prefill chunk, so its prompt must fit one
    assert!(n_short <= eng.chunk);
    let mut s = Session::new(&eng, &tk);
    s.prefill(&p[..n_short]);
    let scr = screen(&eng, n_short, nq);
    drop(s);
    // a long prompt: the sliding-window ring wraps (dense) / pages retire (paged), so the dump has to
    // read positions that are not at their buffer's start
    let mut s = Session::new(&eng, &tk);
    s.prefill(&p[..n_long]);
    let (swa, full) = dump_is_consistent(&eng, n_long);
    if !paged {
        dump(path, &swa, &full, &scr);
        println!("dense {}: wrote the reference", if kv8 { "kv8" } else { "fp16" });
    } else {
        let (rswa, rfull, rscr) = load(path);
        assert_eq!(swa.len(), rswa.len(), "sliding-window payload size");
        assert_eq!(full.len(), rfull.len(), "full-attention payload size");
        let first = swa.iter().zip(&rswa).position(|(a, b)| a != b);
        assert_eq!(first, None, "sliding-window payload differs from the dense one at byte {first:?}");
        let first = full.iter().zip(&rfull).position(|(a, b)| a != b);
        assert_eq!(first, None, "full-attention payload differs from the dense one at byte {first:?}");
        assert_eq!(scr, rscr, "the paged screen differs from the dense one");
        println!("paged {}: payload and screen are bit-identical to dense", if kv8 { "kv8" } else { "fp16" });
    }
}

#[test]
#[ignore]
fn dev_tools_read_every_layout() {
    let envn = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    if std::env::var("DEVTOOLS_KV_ROLE").is_ok() {
        case(envn("DEVTOOLS_KV_CTX", 2048), envn("DEVTOOLS_KV_SHORT", 200), envn("DEVTOOLS_KV_LONG", 1100),
             envn("DEVTOOLS_KV_NQ", 48), &std::env::var("DEVTOOLS_KV_FILE").unwrap());
        return;
    }
    let dir = std::env::temp_dir();
    let tag = format!("{}-{}", if std::env::var("INK_KV8").is_ok() { "kv8" } else { "fp16" }, std::process::id());
    case(2048, 200, 1100, 48, &format!("{}/devtools-{tag}.bin", dir.to_str().unwrap()));
}
