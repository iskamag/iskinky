//! `Engine::snapshot` / `restore` on the paged cache: the meta blob puts the page tables and the
//! allocator back, the payload restores the sliding-window pages, and a rerun of the same decode
//! steps is bit-identical. The first run crosses page boundaries and retires sliding-window pages,
//! so a restore has to re-own pids the run handed back and rewrite pages the run reused. Needs the
//! IQ4_XS model and a GPU; ignored by default.
//!
//!   INK_PAGED_KV=1 INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_snapshot -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit pages. `SNAP_STREAMS=2` additionally snapshots two streams' tables.

use inkling::engine::{Engine, KvSnapshot, LoadOpts};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(17 + salt * 101)) % 50_000) as u32).collect()
}

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 }

/// teacher-forced feed: the tokens a plain run from `snap` itself emits, so every step is a new page
/// position and the feeds of the two runs are the same
fn feed(eng: &Engine, snap: &KvSnapshot, stream: usize, n: usize, steps: usize) -> Vec<u32> {
    eng.restore(snap);
    let mut v = Vec::with_capacity(steps);
    for i in 0..steps {
        eng.set_tokens_on(stream, n + i, &[if i == 0 { 0 } else { v[i - 1] }]);
        eng.step_on(stream, n + i, true, false).waitUntilCompleted();
        v.push(argmax(eng.logits()));
    }
    v
}

/// run `steps` decode steps from the snapshot; every logit as raw bits
fn run(eng: &Engine, snap: &KvSnapshot, stream: usize, n: usize, feed: &[u32]) -> Vec<Vec<u32>> {
    eng.restore(snap);
    let mut out = Vec::with_capacity(feed.len());
    for (i, &t) in feed.iter().enumerate() {
        eng.set_tokens_on(stream, n + i, &[t]);
        eng.step_on(stream, n + i, true, false).waitUntilCompleted();
        out.push(eng.logits().iter().map(|x| x.to_bits()).collect());
    }
    out
}

fn case(ctx: usize, n_prompt: usize, steps: usize, streams: usize) {
    let kv8 = std::env::var("INK_KV8").is_ok();
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: ctx, kv8, streams, ..Default::default() });
    assert!(eng.paged_decode(), "this test is the paged path");
    let tk = Tokenizer::load(&eng.g);
    let ps: Vec<Vec<u32>> = (0..streams).map(|s| prompt(n_prompt, s)).collect();
    for (s, p) in ps.iter().enumerate() { Session::with_stream(&eng, &tk, s).prefill(p); }
    let snap = eng.snapshot();
    assert!(!snap.paged_meta().is_empty(), "a paged snapshot must carry its meta blob");
    println!("{streams} stream(s), {n_prompt} tokens: {} bytes of page payload, {} bytes of meta",
             snap.payload_len(), snap.paged_meta().len());
    for s in 0..streams {
        let f = feed(&eng, &snap, s, n_prompt, steps);
        let a = run(&eng, &snap, s, n_prompt, &f);
        // a snapshot taken after a restore, and a rerun from it: restore must not leave behind page
        // ids or table entries the first run happened to pick
        eng.restore(&snap);
        let snap2 = eng.snapshot();
        let b = run(&eng, &snap2, s, n_prompt, &f);
        assert_eq!(a, b, "stream {s}: a rerun from a snapshot of the restored state differs");
        // and the original snapshot restores again after the rerun
        let c = run(&eng, &snap, s, n_prompt, &f);
        assert_eq!(a, c, "stream {s}: the rerun after restore is not bit-identical");
        println!("  stream {s}: {steps} steps bit-identical across 3 restores ({} logits each)", a[0].len());
    }
}

#[test]
#[ignore]
fn paged_snapshot_restores_the_decode_state() {
    // 1100 tokens: the window is full and the prefill already retired two pages; 96 steps cross
    // three more page boundaries, freeing sliding-window pages the rerun has to re-own
    case(2048, 1100, 96, 1);
    // a snapshot holds every stream's tables; a restore puts them all back
    if std::env::var("SNAP_STREAMS").is_ok() { case(1024, 420, 40, 2); }
    println!("paged snapshot/restore: ok ({})", if std::env::var("INK_KV8").is_ok() { "kv8" } else { "fp16" });
}
