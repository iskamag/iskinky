//! Batched decode (phase 3b): four independent sequences on one paged engine, one token per sequence
//! per dispatch. The same engine runs every stream alone (its own `step_on`) and then all four in one
//! `step_batch`; every logit of every decode step and every greedy token must match as raw bits.
//!
//!   INK_PAGED_KV=1 INK_MODEL=/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf \
//!     cargo test --release --test paged_batch -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit page variant; `INK_BATCH_TIME=1` adds the interleaved serial/batched
//! timing of one decode step (three alternations; the numbers a commit message quotes).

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
    /// logits after every decode step
    logits: Vec<Vec<u32>>,
    /// input token of every decode step (the first is the prefill's argmax)
    feed: Vec<u32>,
}

/// Prefill the streams in turn, then decode `steps` tokens per stream, one stream at a time.
fn serial(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize) -> Vec<Run> {
    let mut out = Vec::new();
    for (s, toks) in prompts.iter().enumerate() {
        let mut ses = Session::with_stream(eng, tk, s);
        let mut feed = vec![ses.prefill(toks)];
        let mut logits = Vec::new();
        for i in 0..steps {
            eng.set_tokens_on(s, ses.n_past, &[feed[i]]);
            eng.step_on(s, ses.n_past, true, false).waitUntilCompleted();
            ses.n_past += 1;
            logits.push(bits(eng.logits()));
            if i + 1 < steps { feed.push(argmax(eng.logits())); }
        }
        out.push(Run { logits, feed });
    }
    out
}

/// The same, but every decode step advances all streams in one batched dispatch.
fn batched(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize) -> Vec<Run> {
    let mut ses: Vec<Session> = (0..prompts.len()).map(|s| Session::with_stream(eng, tk, s)).collect();
    let feed0: Vec<u32> = prompts.iter().enumerate().map(|(s, toks)| ses[s].prefill(toks)).collect();
    let mut poss: Vec<usize> = ses.iter().map(|s| s.n_past).collect();
    let mut runs: Vec<Run> = feed0.iter().map(|&t| Run { logits: Vec::new(), feed: vec![t] }).collect();
    for i in 0..steps {
        for s in 0..prompts.len() { eng.set_tokens_on(s, poss[s], &[runs[s].feed[i]]); }
        eng.step_batch(&poss, true, true).waitUntilCompleted();
        for s in 0..prompts.len() {
            runs[s].logits.push(bits(&eng.batch_logits(s)));
            poss[s] += 1;
            if i + 1 < steps { runs[s].feed.push(argmax(&eng.batch_logits(s))); }
        }
    }
    runs
}

fn compare(what: &str, a: &[u32], b: &[u32], step: usize) {
    assert_eq!(a.len(), b.len(), "{what}: step {step} vocab");
    if let Some(j) = a.iter().zip(b).position(|(p, q)| p != q) {
        let (p, q) = (f32::from_bits(a[j]), f32::from_bits(b[j]));
        panic!("{what}: step {step} differs at logit {j}: {} vs {}", p.to_bits(), q.to_bits());
    }
}

#[test]
#[ignore]
fn four_streams_match_their_single_stream_runs() {
    assert!(std::env::var("INK_PAGED_KV").is_ok(), "this test needs INK_PAGED_KV=1");
    let kv8 = std::env::var("INK_KV8").is_ok();
    // 4 x 256 tokens: the sliding-window pool (41 pages x 40 slots per stream) dominates; the weights
    // must still fit so the engine stays fully resident (the batched path has no host tier)
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 256, kv8, streams: 4 });
    assert_eq!(eng.streams, 4);
    assert!(eng.paged_decode(), "the batched path is the paged path");
    let tk = Tokenizer::load(&eng.g);
    let prompts: Vec<Vec<u32>> = [(96usize, 0usize), (71, 1), (53, 2), (40, 3)].iter().map(|&(n, s)| prompt(n, s)).collect();
    let steps = 64;          // the phase's acceptance: 4 x 64 greedy steps bit-exact vs singles

    assert_eq!(eng.batch_info(), (0, 0), "no batched arena before the first batched step");
    let rs = serial(&eng, &tk, &prompts, steps);
    let rb = batched(&eng, &tk, &prompts, steps);
    let (arena_streams, arena_bytes) = eng.batch_info();
    assert_eq!(arena_streams, 4);
    println!("  batched arena: {arena_streams} slices, {:.1} MiB", arena_bytes as f64 / 1048576.0);
    for (s, (a, b)) in rs.iter().zip(&rb).enumerate() {
        println!("  stream {s}: {} steps, feed {:?}..", a.feed.len(), &a.feed[..3]);
        assert_eq!(a.feed, b.feed, "stream {s}: greedy tokens");
        assert_eq!(a.logits.len(), b.logits.len(), "stream {s}: step count");
        for i in 0..a.logits.len() {
            compare(&format!("stream {s}"), &a.logits[i], &b.logits[i], i);
        }
    }
    println!("  4 x {steps} batched steps are bit-identical to the single-stream runs");

    if std::env::var("INK_BATCH_TIME").is_ok() {
        // interleaved A/B: 8 serial steps (one dispatch set per stream) vs 8 batched steps, 3 pairs
        let n = prompts.len();
        let mut p: Vec<usize> = (0..n).map(|_| 0).collect();
        for (s, pr) in prompts.iter().enumerate() { p[s] = pr.len() + steps; }
        let mut blocks = |label: &str, batched: bool, reps: usize| -> f64 {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                if batched {
                    for s in 0..n { eng.set_tokens_on(s, p[s], &[68014]); }
                    eng.step_batch(&p, true, true).waitUntilCompleted();
                    for s in 0..n { p[s] += 1; }
                } else {
                    for s in 0..n {
                        eng.set_tokens_on(s, p[s], &[68014]);
                        eng.step_on(s, p[s], true, true).waitUntilCompleted();
                        p[s] += 1;
                    }
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            println!("  {label}: {ms:.2} ms per step");
            ms
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        for pair in 0..3 {
            a.push(blocks(&format!("serial[{pair}]"), false, 8));
            b.push(blocks(&format!("batched[{pair}]"), true, 8));
        }
        a.sort_by(f64::total_cmp);
        b.sort_by(f64::total_cmp);
        println!("  serial median {:.2} ms/step, batched median {:.2} ms/step, speedup {:.2}x",
                 a[1], b[1], a[1] / b[1]);
    }
}
