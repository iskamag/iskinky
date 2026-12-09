//! Two controlled A/Bs on a real long prompt, without a dense reference (infeasible past ~64K):
//!
//! 1. `atoms` — the normalized fp16 evaluator atoms (`k_proto_atoms` / `ProtoAtomFull`) vs the exact
//!    i64 `ProtoHeadState` path (`INK_PROTO_ATOMS=0`). Same engine, same corpus, same teacher tokens;
//!    the KLD must be ~0, i.e. the fold's state-read reduction changed no arithmetic that matters.
//! 2. `fold` — the ProtoMem prefill fold on vs off (`INK_SPARSE_PREFILL_FOLD=0` + `INK_SPARSE_STEIN_OFF`),
//!    teacher-forced, to price the fold at the real context on two distributions.
//!
//!   INK_AB_DOC=target/mi/mezzano_lisp INK_AB_CTX=262144 INK_AB_KVHOST=1 \
//!     ./tools/inkdev.sh test paged_core --paged -- fold_ab
//!
//! Ignored by default; needs the IQ4_XS model and a GPU.

use inkling::engine::{Engine, LoadOpts};
use inkling::kivi::KvFmt;
use inkling::paged::{PageBudget, KV_BLK};
use inkling::sparse::{SparseCfg, DEFAULT_RECENT_PAGES};
use inkling::tokenizer::Tokenizer;

fn model() -> String { std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into()) }

fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// Concatenated text of `dir`: Lisp for the Mezzano corpus, LaTeX/Markdown for prose.
fn corpus(dir: &str) -> String {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { walk(&p, out); }
            else if p.extension().is_some_and(|x| matches!(x.to_str(), Some("lisp" | "tex" | "md"))) { out.push(p); }
        }
    }
    let mut files = Vec::new();
    walk(std::path::Path::new(dir), &mut files);
    files.sort();
    let mut text = String::new();
    for p in &files {
        if let Ok(s) = std::fs::read_to_string(p) { text.push_str(&s); text.push('\n'); }
        if text.len() > 4_000_000 { break; }
    }
    assert!(!text.is_empty(), "no text in {dir}");
    text
}

fn kld(p: &[f32], q: &[f32]) -> (f64, usize, usize) {
    let (mut mp, mut mq) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (&a, &b) in p.iter().zip(q) { mp = mp.max(a); mq = mq.max(b); }
    let (lp, lq): (Vec<f64>, Vec<f64>) = (p.iter().map(|&x| (x - mp) as f64).collect(), q.iter().map(|&x| (x - mq) as f64).collect());
    let (sp, sq): (f64, f64) = (lp.iter().map(|x| x.exp()).sum(), lq.iter().map(|x| x.exp()).sum());
    let kl = lp.iter().zip(&lq).map(|(a, b)| (a - sp.ln()).exp() * ((a - sp.ln()) - (b - sq.ln()))).sum::<f64>();
    let arg = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    (kl.max(0.0), arg(&lp), arg(&lq))
}

/// Prefill + `steps` decode steps. `teacher` supplies every step's input token; returns the prefill
/// logits, the prefill's sampled token, the tokens the run fed (teacher or its own samples) and the
/// per-step logits.
fn run(toks: &[u32], ctx: usize, sparse: SparseCfg, kv_host: bool, teacher: Option<&[u32]>, steps: usize)
    -> (Vec<f32>, u32, Vec<u32>, Vec<Vec<f32>>) {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx, streams: 1, full_fmt: Some(KvFmt::Kivi72), swa_fmt: Some(KvFmt::Kivi72),
        sparse, page_budget: Some(PageBudget::from_env()), kv_host,
        kv_host_mib: if kv_host { Some(4096) } else { None },
        ..Default::default()
    });
    assert!(eng.paged_decode() && eng.sparse_on(), "needs a sparse paged engine");
    let tk = Tokenizer::load(&eng.g);
    eng.reset_stream(0);
    let mut s = inkling::session::Session::new(&eng, &tk);
    let mut tok = s.prefill(toks);
    let pre = eng.logits().to_vec();
    let pre_tok = tok;
    if std::env::var_os("INK_AB_DEBUG").is_some() {
        let mut lbg = f32::NAN;
        if eng.proto_mem_dispatches() > 0 {
            let slot = eng.debug_prefill_list_slot(0);
            let st = eng.debug_stein_tok(slot);
            lbg = f32::from_le_bytes(st[0..4].try_into().unwrap());
        }
        eprintln!("[fold_ab] listed={} proto_dispatches={} sb0 l_bg[0]={lbg:?}",
                  eng.listed_prefills.get(), eng.proto_mem_dispatches());
    }
    let mut pos = toks.len();
    let mut lgs = Vec::with_capacity(steps);
    let mut fed = Vec::with_capacity(steps);
    for i in 0..steps {
        if let Some(t) = teacher { tok = t[i]; }
        fed.push(tok);
        eng.set_tokens(pos, &[tok]);
        eng.step(pos, true, true).waitUntilCompleted();
        lgs.push(eng.logits().to_vec());
        tok = eng.token_at(pos + 1);
        pos += 1;
    }
    (pre, pre_tok, fed, lgs)
}

fn steps_stats(a: &[Vec<f32>], b: &[Vec<f32>], pre_a: &[f32], pre_b: &[f32]) -> String {
    let (pkl, _, _) = kld(pre_a, pre_b);
    let mut sum = 0.0; let mut ok = 0; let mut per = Vec::new();
    for (x, y) in a.iter().zip(b) {
        let (kl, ap, aq) = kld(x, y);
        per.push(format!("{kl:.4}")); sum += kl; ok += usize::from(ap == aq);
    }
    format!("prefill KL={pkl:.3e}, decode mean KL={:.4e}, argmax {ok}/{} steps [{}]", sum / a.len().max(1) as f64, a.len(), per.join(" "))
}

#[test]
#[ignore]
fn fold_ab() {
    let dir = std::env::var("INK_AB_DOC").unwrap_or_else(|_| "target/mi/mezzano_lisp".into());
    let ctx = env_usize("INK_AB_CTX", 32768);
    let steps = env_usize("INK_AB_STEPS", 8);
    let k = env_usize("INK_AB_K", 32);
    let recent = env_usize("INK_AB_RECENT", DEFAULT_RECENT_PAGES);
    let kv_host = std::env::var("INK_AB_KVHOST").ok().as_deref() == Some("1");
    let is_lisp = dir.ends_with("mezzano_lisp");
    let question = std::env::var("INK_AB_QUESTION").unwrap_or_else(|_| if is_lisp {
        "\n<|message_user|><|content_text|>Using the source above, explain in one sentence what the scheduler does and name one function it uses.<|end_message|><|message_model|><|content_text|>".into()
    } else {
        "\n<|message_user|><|content_text|>In one sentence, what is the main mechanism this paper proposes?<|end_message|><|message_model|><|content_text|>".into()
    });
    let sparse = SparseCfg { top_k: k, prefetch_k: 0, sink_pages: 2, recent_pages: recent };

    // Build the prompt at `ctx`: document truncated, question appended.
    let text = corpus(&dir);
    let tk_eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 4096, streams: 1, full_fmt: Some(KvFmt::Kivi72), swa_fmt: Some(KvFmt::Kivi72),
        sparse, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&tk_eng.g);
    let q = tk.encode(&question, true);
    let mut toks = tk.encode(&text, false);
    assert!(toks.len() > q.len() + 1024, "corpus {dir} is only {} tokens", toks.len());
    toks.truncate((ctx - steps - 8 - q.len()).min(toks.len()));
    toks.extend_from_slice(&q);
    drop(tk_eng);
    println!("[fold_ab] doc={dir} ctx={ctx} prompt={} tok ({} pages) k={k} recent={recent} kvhost={kv_host}",
             toks.len(), toks.len() / KV_BLK);

    // Arm A: shipped path. The tokens it actually fed are the shared teacher for every other arm.
    std::env::remove_var("INK_PROTO_ATOMS");
    let (pre_a, _pre_tok, teacher, lg_a) = run(&toks, ctx, sparse, kv_host, None, steps);

    // 1. atoms vs exact i64 state, both on A's inputs (same fold formula).
    std::env::set_var("INK_PROTO_ATOMS", "0");
    let (pre_b, _, _, lg_b) = run(&toks, ctx, sparse, kv_host, Some(&teacher), steps);
    std::env::remove_var("INK_PROTO_ATOMS");
    println!("[fold_ab] atoms vs i64: {}", steps_stats(&lg_a, &lg_b, &pre_a, &pre_b));

    // 2. fold on vs off on the same inputs (prefill fold off + decode fold off).
    std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0");
    std::env::set_var("INK_SPARSE_STEIN_OFF", "1");
    let (pre_off, _, _, lg_off) = run(&toks, ctx, sparse, kv_host, Some(&teacher), steps);
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    std::env::remove_var("INK_SPARSE_STEIN_OFF");
    println!("[fold_ab] fold on vs off: {}", steps_stats(&lg_a, &lg_off, &pre_a, &pre_off));

    // 2b. prefill fold off only (decode fold stays on), to split prefill vs decode contributions.
    std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0");
    let (pre_pf, _, _, lg_pf) = run(&toks, ctx, sparse, kv_host, Some(&teacher), steps);
    std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
    println!("[fold_ab] prefill-fold off only: {}", steps_stats(&lg_a, &lg_pf, &pre_a, &pre_pf));
}
