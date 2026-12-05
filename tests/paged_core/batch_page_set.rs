//! The batched decode's page-set reader (docs/shared-kv.md §4.1): every stream of a step is handed
//! the page set its table maps, chosen on the host, and the listed instantiation is the same
//! implementation as the single decode's. Two differentials against the single-token decode:
//!
//!  * a stream whose context no longer covers its position range (`forget`) reads the pages that
//!    exist, in a dispatch that also carries the other stream's identity read;
//!  * `--sparse-topk` puts the Quest selection of one stream beside a short stream's contiguous
//!    range in the same batch step.
//!
//!   ./tools/inkdev.sh test paged_core --paged -- batch_page_set

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::KV_BLK;
use inkling::session::Session;
use inkling::sparse::SparseCfg;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

fn argmax(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 }

fn compare(what: &str, a: &[Vec<u32>], b: &[Vec<u32>]) {
    assert_eq!(a.len(), b.len(), "{what}: step count");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.len(), y.len(), "{what}: step {i} vocab");
        if let Some(j) = x.iter().zip(y).position(|(p, q)| p != q) {
            panic!("{what}: step {i}: logit {j} is {} vs {}", f32::from_bits(x[j]), f32::from_bits(y[j]));
        }
    }
}

fn engine(sparse: SparseCfg, streams: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1024, streams, sparse, ..Default::default() })
}

/// `prompts.len()` streams, `steps` greedy steps; `forget` drops stream 0's logical pages 6 and 7
/// (tokens 192..256) after the prefill, `batch` runs one dispatch per position instead of one per stream
fn run(eng: &Engine, tk: &Tokenizer, prompts: &[Vec<u32>], steps: usize, forget: bool, batch: bool) -> Vec<Vec<Vec<u32>>> {
    let n = prompts.len();
    let mut sess: Vec<Session> = (0..n).map(|s| Session::with_stream(eng, tk, s)).collect();
    let mut feed: Vec<u32> = sess.iter_mut().zip(prompts).map(|(s, p)| s.prefill(p)).collect();
    if forget {
        let freed = eng.paged.borrow_mut().as_mut().unwrap().forget(0, 6 * KV_BLK, 2 * KV_BLK);
        assert_eq!(freed, 4, "two pages in each kind");
        eng.sync_stream_tables(0);
    }
    let mut poss: Vec<usize> = sess.iter().map(|s| s.n_past).collect();
    let mut out: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n];
    for i in 0..steps {
        for s in 0..n { eng.set_tokens_on(s, poss[s], &[feed[s]]); }
        if batch {
            eng.step_batch(&poss, true, true).waitUntilCompleted();
            for s in 0..n {
                poss[s] += 1;
                let l = eng.batch_logits(s);
                if i + 1 < steps { feed[s] = argmax(&l); }
                out[s].push(bits(&l));
            }
        } else {
            for s in 0..n {
                eng.step_on(s, poss[s], true, false).waitUntilCompleted();
                poss[s] += 1;
                let l = eng.logits().to_vec();
                if i + 1 < steps { feed[s] = argmax(&l); }
                out[s].push(bits(&l));
            }
        }
    }
    out
}

#[test]
#[ignore]
fn batched_decode_reads_the_mapped_page_set() {
    let _strict = crate::StrictParity::on();
    let eng = engine(SparseCfg::default(), 2);
    assert!(eng.paged_decode(), "the batched path is the paged path");
    let tk = Tokenizer::load(&eng.g);
    let prompts = [prompt(640, 0), prompt(384, 1)];
    let steps = 12;

    let plain = run(&eng, &tk, &prompts, steps, false, false);
    let edited = run(&eng, &tk, &prompts, steps, true, false);
    let batched = run(&eng, &tk, &prompts, steps, true, true);
    compare("stream 1: a forget on stream 0 leaves its context alone", &plain[1], &edited[1]);
    assert_ne!(plain[0].last(), edited[0].last(), "the forgotten tokens influenced stream 0");
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial over the mapped page set"), &edited[s], &batched[s]);
    }
    println!("[batch_page_set] forget: {steps} batched steps == serial (stream 0 reads the pages that exist, stream 1 the identity)");
}

#[test]
#[ignore]
fn batched_decode_matches_serial_with_page_selection() {
    let _strict = crate::StrictParity::on();
    // 20 and 10 full-attention pages: only the long stream has enough candidates to prune
    let eng = engine(SparseCfg { top_k: 8, ..Default::default() }, 2);
    assert!(eng.sparse_on(), "top-k enables the Quest selector");
    let tk = Tokenizer::load(&eng.g);
    let prompts = [prompt(640, 2), prompt(320, 3)];
    let steps = 12;
    let serial = run(&eng, &tk, &prompts, steps, false, false);
    let batched = run(&eng, &tk, &prompts, steps, false, true);
    for s in 0..2 {
        compare(&format!("stream {s}: batched vs serial with --sparse-topk"), &serial[s], &batched[s]);
    }
    println!("[batch_page_set] --sparse-topk: {steps} batched steps == serial (stream 0 selected, stream 1 identity)");
}
