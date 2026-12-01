//! Two independent sequences on one paged engine (Phase 3a): per-stream page tables, conv state and
//! token rows. The same engine runs each prompt alone and then both interleaved (A step, B step);
//! every logit of every step must match as raw bits.
//!
//!   INK_PAGED_KV=1 INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_streams -- --ignored --nocapture
//!   INK_KV8=1 adds the 8-bit page variant.

use inkling::engine::{Engine, LoadOpts};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 }

struct Run {
    /// prefill logits, then the logits after every decode step
    logits: Vec<Vec<u32>>,
    /// input token of every decode step (the first is the prefill's argmax)
    feed: Vec<u32>,
    n_past: usize,
}

/// prefill `toks` on `stream` and decode `steps` tokens, teacher-forcing each argmax
fn alone(eng: &Engine, tk: &Tokenizer, stream: usize, toks: &[u32], steps: usize) -> Run {
    let mut s = Session::with_stream(eng, tk, stream);
    let mut feed = vec![s.prefill(toks)];
    let mut logits = vec![bits(eng.logits())];
    for i in 0..steps {
        eng.set_tokens_on(stream, s.n_past, &[feed[i]]);
        eng.step_on(stream, s.n_past, true, false).waitUntilCompleted();
        s.n_past += 1;
        logits.push(bits(eng.logits()));
        if i + 1 < steps { feed.push(argmax(eng.logits())); }
    }
    Run { logits, feed, n_past: s.n_past }
}

fn compare(what: &str, a: &[Vec<u32>], b: &[Vec<u32>]) {
    assert_eq!(a.len(), b.len(), "{what}: step count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len(), "{what}: step {i} vocab");
        if let Some(j) = x.iter().zip(y).position(|(p, q)| p != q) {
            let (p, q) = (f32::from_bits(x[j]), f32::from_bits(y[j]));
            panic!("{what}: step {i} differs at logit {j}: {} vs {}", p.to_bits(), q.to_bits());
        }
    }
}

#[test]
#[ignore]
fn two_streams_match_their_single_stream_runs() {
    assert!(std::env::var("INK_PAGED_KV").is_ok(), "this test needs INK_PAGED_KV=1");
    let kv8 = std::env::var("INK_KV8").is_ok();
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 512, kv8, streams: 2, ..Default::default() });
    assert_eq!(eng.streams, 2);
    assert!(eng.paged_decode(), "the two-stream path is the paged path");
    let tk = Tokenizer::load(&eng.g);
    let (a, b) = (prompt(96, 0), prompt(71, 1));
    let steps = 40;

    // stream 0 alone, then stream 1 alone (each clears only its own stream)
    let ra = alone(&eng, &tk, 0, &a, steps);
    let rb = alone(&eng, &tk, 1, &b, steps);
    println!("  alone: A {} steps, B {} steps", ra.logits.len(), rb.logits.len());
    assert_eq!(ra.n_past, a.len() + steps);
    assert_eq!(rb.n_past, b.len() + steps);

    // both streams again, one prefill each and then interleaved decode steps
    let mut sa = Session::with_stream(&eng, &tk, 0);
    let mut sb = Session::with_stream(&eng, &tk, 1);
    assert_eq!(sa.prefill(&a), ra.feed[0], "A prefill argmax");
    let la = bits(eng.logits());
    assert_eq!(sb.prefill(&b), rb.feed[0], "B prefill argmax");
    let lb = bits(eng.logits());
    assert_eq!(la, ra.logits[0], "A prefill logits");
    assert_eq!(lb, rb.logits[0], "B prefill logits");

    // the two sequences must not alias pages: each holds its own page ids
    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        for kind in 0..2 {
            let map = |s: usize| -> std::collections::HashSet<u32> {
                let t = if kind == 0 { &p.seqs[s].swa } else { &p.seqs[s].full };
                t.entries.iter().cloned().filter(|&x| x != u32::MAX).collect()
            };
            let (x, y) = (map(0), map(1));
            assert!(!x.is_empty() && !y.is_empty(), "kind {kind}: both sequences map pages");
            assert!(x.is_disjoint(&y), "kind {kind}: streams share pages without prefix sharing");
        }
        assert_eq!(p.seqs[0].cs, 0);
        assert_eq!(p.seqs[1].cs, 1);
    }

    let mut la = vec![la];
    let mut lb = vec![lb];
    for i in 0..steps {
        eng.set_tokens_on(0, sa.n_past, &[ra.feed[i]]);
        eng.step_on(0, sa.n_past, true, false).waitUntilCompleted();
        sa.n_past += 1;
        la.push(bits(eng.logits()));
        eng.set_tokens_on(1, sb.n_past, &[rb.feed[i]]);
        eng.step_on(1, sb.n_past, true, false).waitUntilCompleted();
        sb.n_past += 1;
        lb.push(bits(eng.logits()));
    }
    compare("stream 0", &ra.logits, &la);
    compare("stream 1", &rb.logits, &lb);
    assert_eq!(sa.n_past, ra.n_past);
    assert_eq!(sb.n_past, rb.n_past);
    println!("  interleaved: {} / {} steps, logits bit-identical", steps, steps);
}
