//! Packed WHT-KV4 prefill bit-exactness + auto single-stream `--spec-lookup` in `PagedBatchEngine`.
//!
//! Run: `./tools/inkdev.sh test paged_serve_kv4`

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::serve::{PagedBatchEngine, ServeReq};
use inkling::session::Session;
use inkling::specdec::SpecCfg;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL")
        .unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn synth_prompt(n: usize, salt: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i.wrapping_mul(7919).wrapping_add(13 + salt * 101)) % 50_000) as u32)
        .collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

fn single_stream_greedy(eng: &Engine, tk: &Tokenizer, prompt: &[u32], steps: usize) -> Vec<u32> {
    let mut ses = Session::with_stream(eng, tk, 0);
    let tok0 = ses.prefill(prompt);
    let mut out = Vec::with_capacity(steps);
    if steps > 0 {
        out.push(tok0);
        let mut cur = tok0;
        for _ in 1..steps {
            eng.set_tokens_on(0, ses.n_past, &[cur]);
            eng.step_on(0, ses.n_past, true, false).waitUntilCompleted();
            ses.n_past += 1;
            cur = argmax(eng.logits());
            out.push(cur);
        }
    }
    eng.reset_stream(0);
    out
}

#[test]
#[ignore]
fn paged_serve_kv4_packed_and_spec_lookup() {
    let budget = PageBudget { total_mib: Some(512), swa_split: Some(0.55) };
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 1536,
            kv8: true,
            kv4: true,
            streams: 4,
            page_budget: Some(budget),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);

    // 1. Packed KV4 prefill must match single-stream KV4 paged prefill token-for-token!
    let p0 = synth_prompt(73, 1);
    let p1 = synth_prompt(109, 2);
    let ref_g0 = single_stream_greedy(&eng, &tk, &p0, 8);
    let ref_g1 = single_stream_greedy(&eng, &tk, &p1, 8);
    let mut sched = PagedBatchEngine::new(&eng, 4).with_prefix_sharing(false);
    let id0 = sched.admit(ServeReq::greedy(p0, 8, None)).unwrap();
    let id1 = sched.admit(ServeReq::greedy(p1, 8, None)).unwrap();
    let outs = sched.run();
    assert_eq!(outs[0].id, id0);
    assert_eq!(outs[1].id, id1);
    assert_eq!(outs[0].tokens, ref_g0, "packed KV4 seq 0 diverged from single-stream KV4");
    assert_eq!(outs[1].tokens, ref_g1, "packed KV4 seq 1 diverged from single-stream KV4");

    // 2. Auto single-stream --spec-lookup in PagedBatchEngine must match greedy bit-for-bit!
    let code_prompt = tk.encode(
        "Repeat the exact function verbatim:\n```python\ndef sieve_of_eratosthenes(n):\n    if n < 2:\n        return []\n    is_prime = [True] * (n + 1)\n    is_prime[0] = is_prime[1] = False\n    for p in range(2, int(n ** 0.5) + 1):\n        if is_prime[p]:\n            for m in range(p * p, n + 1, p):\n                is_prime[m] = False\n    return [i for i, ok in enumerate(is_prime) if ok]\n```\nExact copy:\n```python\n",
        true,
    );
    let mut base = PagedBatchEngine::new(&eng, 4).with_prefix_sharing(false);
    base.admit(ServeReq::greedy(code_prompt.clone(), 48, Some(tk.eos))).unwrap();
    let base_out = base.run();

    let mut spec = PagedBatchEngine::new(&eng, 4)
        .with_prefix_sharing(false)
        .with_spec(SpecCfg::lookup(3));
    spec.admit(ServeReq::greedy(code_prompt, 48, Some(tk.eos))).unwrap();
    let spec_out = spec.run();
    let st = spec.stats();
    assert_eq!(spec_out[0].tokens, base_out[0].tokens, "PagedBatchEngine --spec-lookup diverged from greedy");
    assert!(st.spec.verify_rounds > 0 && st.spec.draft_accepted > 0, "expected speculative drafts accepted");
    assert_eq!(st.free_swa_pages, st.total_swa_pages, "SWA leak after kv4+spec_lookup");
    assert_eq!(st.free_full_pages, st.total_full_pages, "full leak after kv4+spec_lookup");
    eprintln!(
        "[paged_serve_kv4] kv4 packed exact + spec-lookup exact ({} tok, rounds={}, acc={}/{} = {:.1}%, 0 leaks)",
        spec_out[0].tokens.len(), st.spec.verify_rounds, st.spec.draft_accepted, st.spec.draft_proposed,
        100.0 * st.spec.accept_rate()
    );
}
