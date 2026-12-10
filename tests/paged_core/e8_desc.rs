//! `PageE8Desc` provenance and sparse-attention fidelity, measured on the engine:
//! - 96-byte descriptors baked into an `.ikv` cartridge must be **byte-identical** to
//!   `k_summarize_e8_pages` over the same pages (a mount then skips GPU summarization losslessly).
//! - A mounted cartridge must reproduce a raw prefill's full-vocabulary logits exactly.
//! - Sparse decode's KLD against exact (dense) attention over the same pages, with and without the
//!   ProtoMem background term, for several `top_k`.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test paged_core --paged -- e8_desc

use inkling::engine::{Engine, LoadOpts};
use inkling::ikv::{pack_ikv, PackOpts};
use inkling::kivi::KvFmt;
use inkling::paged::{PageBudget, KV_BLK};
use inkling::serve::{PagedBatchEngine, ServeReq};
use inkling::sparse::{SparseCfg, DEFAULT_RECENT_PAGES};
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn engine(fmt: Option<KvFmt>, max_ctx: usize, streams: usize, sparse: SparseCfg) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx,
        streams,
        full_fmt: fmt,
        swa_fmt: fmt,
        sparse,
        page_budget: Some(PageBudget::from_env()),
        ..Default::default()
    })
}

/// `(KL(p||q), argmax p, argmax q, max |logit diff|)` over the softcapped distributions.
fn kld(p: &[f32], q: &[f32], softcap: f32) -> (f64, usize, usize, f32) {
    let cap = |x: f32| if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x };
    let (mut mp, mut mq, mut ap, mut aq) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0usize, 0usize);
    for (i, (&a, &b)) in p.iter().zip(q).enumerate() {
        let (ca, cb) = (cap(a), cap(b));
        if ca > mp { mp = ca; ap = i; }
        if cb > mq { mq = cb; aq = i; }
    }
    let (mut sp, mut sq) = (0.0f64, 0.0f64);
    for (&a, &b) in p.iter().zip(q) {
        sp += ((cap(a) - mp) as f64).exp();
        sq += ((cap(b) - mq) as f64).exp();
    }
    let (lp, lq) = (mp as f64 + sp.ln(), mq as f64 + sq.ln());
    let mut kl = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&a, &b) in p.iter().zip(q) {
        let (la, lb) = (cap(a) as f64 - lp, cap(b) as f64 - lq);
        if la.exp() > 0.0 {
            kl += la.exp() * (la - lb);
        }
        max_abs = max_abs.max((a - b).abs());
    }
    (kl, ap, aq, max_abs)
}

/// Physical pages of the first `n_pages` logical pages of stream `seq`.
fn page_pids(eng: &Engine, seq: usize, n_pages: usize) -> Vec<u32> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    (0..n_pages).map(|lp| p.seqs[seq].full.entry(lp)).collect()
}

#[test]
#[ignore]
fn baked_ikv_descriptors_equal_gpu_page_summary() {
    // A cartridge's baked descriptors must equal what a fresh prefill of the same page bytes
    // computes (the pack bakes the GPU summarizer's own output, never a host re-encoding).
    for (fmt, tag) in [(None, "fp16"), (Some(KvFmt::Kivi64), "kivi64"), (Some(KvFmt::Kivi72), "kivi72")] {
        let eng = engine(fmt, 4096, 1, SparseCfg { top_k: 4, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
        let tk = Tokenizer::load(&eng.g);
        let mut doc = String::from("The heterogeneous ROCm paged inference engine keeps Platonic E8 page summaries for every sealed 32-token block. ");
        while doc.len() < 6000 { let ext = doc.clone(); doc.push_str(&ext); }
        let path = std::env::temp_dir().join(format!("inkling_e8_desc_{tag}_{}.ikv", std::process::id()));
        let hdr = pack_ikv(&eng, &tk, &doc, tag, PackOpts { bos_sink: 0, ..Default::default() }, &path).expect("pack pos0");
        assert!(hdr.has_descs(), "{tag}: pos-0 pack must bake descriptors");
        let cart = inkling::ikv::load_ikv(&path).expect("load");
        let baked = cart.descs.as_ref().expect("cartridge descriptors");

        // fresh prefill of exactly the stored token vector (twice: is the page store deterministic?)
        let toks = &cart.tokens;
        eprintln!("[e8_desc] {tag}: loop_kv={} writes={:?}", eng.loop_kv.describe(), eng.kv_writes);
        let manual = |logits: bool| -> (Vec<u32>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
            eng.reset_stream(0);
            eng.set_tokens_on(0, 0, toks);
            eng.reserve(toks.len() + 16, true);
            eng.ensure_batch(eng.chunk);
            let mut p = 0usize;
            while p < toks.len() {
                let t = (toks.len() - p).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill_on(0, &cb, p, t, logits && p + t == toks.len(), logits);
                cb.commit();
                cb.waitUntilCompleted();
                p += t;
            }
            eng.paged_finish_prefill_on(0);
            let pids = page_pids(&eng, 0, hdr.n_pages as usize);
            (pids.clone(), pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect(), eng.read_page_e8_descs(&pids))
        };
        let (_pids, fresh_pages, fresh) = manual(false);
        let page_bad: Vec<usize> = fresh_pages.iter().zip(&cart.pages).enumerate()
            .filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
        assert_eq!(fresh.len(), baked.len(), "{tag}: descriptor count");
        let desc_bad: Vec<usize> = fresh.iter().zip(baked).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
        let (pb, db) = (page_bad.len(), desc_bad.len());
        eprintln!("[e8_desc] {tag}: fresh prefill vs cartridge: {pb}/{} pages differ, descriptors {db}/{} differ", hdr.n_pages, hdr.n_pages);
        if pb > 0 {
            let page = page_bad[0];
            let nslot = fresh_pages[page].len() / eng.kind_page_bytes(1);
            let pb_bytes = eng.kind_page_bytes(1);
            let diffs: Vec<(usize, usize)> = fresh_pages[page].iter().zip(&cart.pages[page]).enumerate()
                .filter(|(_, (a, b))| a != b).map(|(i, _)| (i / pb_bytes, i % pb_bytes)).collect();
            eprintln!("[e8_desc] {tag}: first differing page {page} ({nslot} slots): {} bytes, slots {:?}, first {:?}", diffs.len(), diffs.iter().map(|x| x.0).collect::<std::collections::BTreeSet<_>>(), diffs.first());
        }
        let _ = std::fs::remove_file(&path);
        assert_eq!(pb, 0, "{tag}: the packed pages must equal a fresh prefill's (KV store reproducibility)");
        assert_eq!(db, 0, "{tag}: baked descriptors must equal a fresh prefill's");
    }
    println!("[e8_desc] baked .ikv descriptors byte-identical to a fresh prefill (fp16/kivi64/kivi72)");
}

/// Prefill the same prompt through the scheduler twice: once raw, once with the page-aligned
/// content span served from a mounted `.ikv` (baked pages + descriptors). Same token sequence,
/// same chunking, so any logit difference is mount loss. A raw-vs-raw repeat is the noise floor.
#[test]
#[ignore]
fn mounted_ikv_reproduces_raw_prefill_logits() {
    let sparse = SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 2, recent_pages: 2 };
    let eng = engine(Some(KvFmt::Kivi72), 4096, 2, sparse);
    let tk = Tokenizer::load(&eng.g);
    let src = std::fs::read_to_string("src/kivi.rs").expect("read src/kivi.rs");
    let doc: String = src.chars().take(2400).collect();
    let path = std::env::temp_dir().join(format!("inkling_e8_desc_mount_{}.ikv", std::process::id()));
    let hdr = pack_ikv(&eng, &tk, &doc, "e8-mount", PackOpts::default(), &path).expect("pack_ikv");
    assert!(hdr.has_descs(), "v5 pack must bake descriptors");
    let cart = inkling::ikv::load_ikv(&path).expect("load_ikv");
    assert_eq!(cart.descs.as_ref().expect("cartridge descriptors").len(), cart.pages.len());

    // Page-aligned private prefix (mount must not need stitch padding) + the cartridge + a long
    // trailing context so the cartridge sits outside the SWA window.
    let mut sys = tk.encode(
        "<|message_system|><|content_text|>You are a careful systems reviewer checking GPU quantization kernels and page layouts for correctness and edge cases.<|end_message|>",
        true,
    );
    sys.resize(64, eng.pad_token());
    let mut trail = String::from("\nEnd of excerpt. Additional context notes:\n");
    for i in 0..55 {
        trail.push_str(&format!("Note {i}: verify block packing alignment, per-channel key quantization, and scale storage in LS-KIVI-72.\n"));
    }
    trail.push_str("Question: What constant defines the byte size of one LS-KIVI-72 page? Answer in one short sentence.<|end_message|>");
    let mut prompt = sys.clone();
    prompt.extend_from_slice(&cart.tokens);
    let trail_toks = tk.encode(&trail, true);
    assert!(trail_toks.len() > 1056, "trail must exceed the SWA window, got {}", trail_toks.len());
    prompt.extend_from_slice(&trail_toks);

    let run = |mount: bool| -> (Vec<f32>, Vec<u32>, usize, usize) {
        let mut srv = PagedBatchEngine::new(&eng, 2)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true);
        if mount {
            srv.mount_ikv(&path).expect("mount_ikv");
        }
        srv.admit(ServeReq::greedy(prompt.clone(), 1, Some(tk.eos))).expect("admit");
        let out = srv.run().pop().expect("outcome");
        let st = srv.stats();
        (eng.logits().to_vec(), out.tokens, st.chunk_reused_tokens, st.padded_tokens)
    };

    let (ref_lg, ref_tok, _, _) = run(false);
    let (ref2_lg, ref2_tok, _, _) = run(false);
    let (mnt_lg, mnt_tok, reused, padded) = run(true);
    let (kl0, _, _, abs0) = kld(&ref_lg, &ref2_lg, eng.softcap);
    let (kl, ap, aq, max_abs) = kld(&ref_lg, &mnt_lg, eng.softcap);
    let top_diff = |a: &[f32], b: &[f32]| -> usize {
        let mut idx: Vec<usize> = (0..a.len()).collect();
        idx.sort_unstable_by(|&i, &j| a[j].partial_cmp(&a[i]).unwrap());
        idx[..10].iter().filter(|&&i| (a[i] - b[i]).abs() > 0.05).count()
    };
    eprintln!(
        "[e8_desc] raw repeat: argmax {ap} vs {aq}, max|dlogit|={abs0:.3e}, KLD={kl0:.3e} (noise floor)"
    );
    eprintln!(
        "[e8_desc] mount: reused={reused}/{} tok, padded={padded}, argmax {ap} vs {aq}, max|dlogit|={max_abs:.3e}, KLD={kl:.3e}, top-10 moved {}/10, tok {:?} vs {:?}",
        cart.tokens.len(), top_diff(&ref_lg, &mnt_lg), ref_tok, mnt_tok
    );
    assert_eq!(reused, cart.tokens.len(), "the mounted cartridge must serve the whole span");
    assert_eq!(padded, 0, "page-aligned prefix must not need stitch padding");
    assert_eq!(ref_tok, mnt_tok, "mounted prefill must sample the same first token");
    assert_eq!(ref_tok, ref2_tok, "raw prefill must be deterministic");
    let _ = std::fs::remove_file(&path);
    // The dense path itself is not bit-deterministic across repeats (split-K reductions), and page
    // selection is a discrete function of fp32 scores, so the acceptance criterion is the token
    // sequence plus a KLD far below the sparse approximation error.
    assert!(kl < 1e-4, "a mounted .ikv must reproduce the raw prefill's distribution (KLD {kl:.3e})");
    println!("[e8_desc] mounted .ikv prefill reproduces the raw prefill ({reused} tok mounted, KLD {kl:.2e})");
}

/// Sparse KLD against exact attention (a `top_k` above the page count disables pruning, and with it
/// the ProtoMem background fold). `sparse_prefill=false` keeps the prefill exact so decode-time page
/// selection is the only difference; `stein` re-enables the ProtoMem background fold. The last two
/// cells compare the fused per-row prefill fold against fold-off (`INK_SPARSE_PREFILL_FOLD=0`).
#[test]
#[ignore]
fn sparse_decode_kld_vs_exact_attention() {
    let doc: String = std::fs::read_to_string("src/kivi.rs").expect("read src/kivi.rs").chars().take(6000).collect();
    let steps = 24usize;
    // Teacher-forced: `teacher` supplies every step's input token, so a token divergence cannot turn
    // later KLD into a comparison of different prefixes.
    let run = |sparse: SparseCfg, stein: bool, sparse_prefill: bool, teacher: Option<&[u32]>, tag: &str| -> (Vec<Vec<f32>>, u32, Vec<u32>, usize) {
        if stein {
            std::env::remove_var("INK_SPARSE_STEIN");
            std::env::remove_var("INK_SPARSE_STEIN_OFF");
        } else {
            std::env::set_var("INK_SPARSE_STEIN_OFF", "1");
        }
        let eng = engine(Some(KvFmt::Kivi72), 4096, 1, sparse);
        let tk = Tokenizer::load(&eng.g);
        let mut toks = tk.encode(
            "<|message_system|><|content_text|>You are a careful systems reviewer.<|end_message|>\
             <|message_user|><|content_text|>",
            true,
        );
        toks.extend(tk.encode(&doc, false));
        toks.extend(tk.encode("\nQuestion: how are per-channel K quantizer scales stored? Answer in one sentence.<|end_message|>", true));
        toks.truncate(2400);
        eng.reset_stream(0);
        let mut s = inkling::session::Session::new(&eng, &tk);
        if sparse_prefill { std::env::remove_var("INK_SPARSE_PREFILL"); } else { std::env::set_var("INK_SPARSE_PREFILL", "0"); }
        let mut tok = s.prefill(&toks);
        let pre_tok = tok;
        std::env::remove_var("INK_SPARSE_PREFILL");
        let mut pos = toks.len();
        let mut lgs = Vec::with_capacity(steps);
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            if let Some(t) = teacher { tok = t[pos - toks.len()]; }
            eng.set_tokens(pos, &[tok]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            tok = eng.token_at(pos + 1);
            out.push(tok);
            pos += 1;
        }
        println!("[e8_desc] {tag}: {} prompt tok, {} pages, {steps} greedy decode steps", toks.len(), toks.len() / KV_BLK);
        (lgs, pre_tok, out, toks.len())
    };
    let exact = SparseCfg { top_k: 100_000, prefetch_k: 0, sink_pages: 2, recent_pages: 2 };
    let (dense_lg, dense_pre_tok, dense_tok, ntok) = run(exact, false, false, None, "exact");
    let mut teacher: Vec<u32> = Vec::with_capacity(steps);
    teacher.push(dense_pre_tok);
    teacher.extend_from_slice(&dense_tok[..steps - 1]);
    let cells = [(8, false, false, true), (16, false, false, true), (32, false, false, true),
                 (8, true, false, true), (8, false, true, true),
                 (8, true, true, true), (8, true, true, false)];
    for (k, stein, spf, fold_on) in cells {
        let tag = format!("sparse k={k}{}{}{}", if stein { "+stein" } else { "" }, if spf { "+sparse-prefill" } else { "" },
                          if spf && !fold_on { " fold-off" } else { "" });
        if fold_on { std::env::remove_var("INK_SPARSE_PREFILL_FOLD"); }
        else { std::env::set_var("INK_SPARSE_PREFILL_FOLD", "0"); }
        let (lg, _, tok, _) = run(SparseCfg { top_k: k, prefetch_k: 0, sink_pages: 2, recent_pages: 2 }, stein, spf, Some(&teacher), &tag);
        std::env::remove_var("INK_SPARSE_PREFILL_FOLD");
        let mut sum_kl = 0.0f64;
        let mut agree = 0usize;
        let mut per_step = Vec::with_capacity(lg.len());
        for (a, b) in dense_lg.iter().zip(&lg) {
            let (kl, ap, aq, _) = kld(a, b, 0.0);
            per_step.push(format!("{kl:.4}"));
            sum_kl += kl;
            agree += usize::from(ap == aq);
        }
        let tok_agree = dense_tok.iter().zip(&tok).filter(|(a, b)| a == b).count(); // free-running argmax
        eprintln!("[e8_desc] {tag} vs exact ({ntok} tok): mean KLD={:.6}, argmax {agree}/{steps}, tokens {tok_agree}/{steps} [{}]",
                  sum_kl / steps as f64, per_step.join(" "));
    }
}

/// Production `pos-0 .ikv` (`bos_sink=0`, trailing SWA+CS seam, baked tail padding) mounted as a
/// full-prompt prefix must generate exactly what a raw prefill of the same tokens generates.
#[test]
#[ignore]
fn pos0_ikv_mount_is_lossless() {
    let qualia = format!("{}/ref/mechinterp-weightspace/inkling-full-sauce.qualia", env!("CARGO_MANIFEST_DIR"));
    for (use_qualia, cd) in [(false, 0.0f32), (false, 0.35), (true, 0.0), (true, 0.35)] {
    let eng = engine(Some(KvFmt::Kivi72), 4096, 2, SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
    if use_qualia { eng.apply_qualia(&qualia); }
    eng.loop_cd.set(cd);
    let tk = Tokenizer::load(&eng.g);
    let doc_text = (0..18)
        .map(|i| format!("Section {i}: The heterogeneous ROCm paged inference engine combines LS-KIVI-72 paged KV, Platonic E8 sparse attention, loop-wise contrastive decoding, and NoPE cross-user chunk reuse without losing numerical stability.\n"))
        .collect::<String>();
    let path = std::env::temp_dir().join(format!("inkling_e8_desc_pos0_{}.ikv", std::process::id()));
    let hdr = pack_ikv(&eng, &tk, &doc_text, "pos0", PackOpts { bos_sink: 0, ..Default::default() }, &path).expect("pack pos0");
    let cart = inkling::ikv::load_ikv(&path).expect("load pos0");
    println!(
        "[e8_desc] pos0 cart: content={} tokens={} pages={} desc={} seam_pages={} bos={}",
        hdr.n_content_tokens, hdr.n_tokens, hdr.n_pages, hdr.desc_bytes, hdr.n_swa_pages, hdr.bos_stripped
    );
    let suffix = tk.encode("\nSummarize the engine architecture in one short sentence.", false);
    let mut p0 = cart.tokens.clone();
    p0.extend_from_slice(&suffix);
    println!("[e8_desc] pos0 prompt {} tok = cart {} + suffix {}", p0.len(), cart.tokens.len(), suffix.len());

    let run = |mount: bool| -> (Vec<u32>, usize, usize, usize) {
        let mut srv = PagedBatchEngine::new(&eng, 2).with_prefix_sharing(!mount).with_chunk_reuse(!mount);
        if mount { srv.mount_ikv(&path).expect("mount pos0"); }
        srv.admit(ServeReq::greedy(p0.clone(), 16, Some(tk.eos))).expect("admit");
        let out = srv.run().pop().expect("outcome");
        let st = srv.stats();
        (out.tokens, st.padded_tokens, st.chunk_reused_tokens, st.chunk_hits)
    };
    let (ref_tok, ..) = run(false);
    let (mnt_tok, padded, reused, hits) = run(true);
    println!("[e8_desc] pos0 qualia={use_qualia} loop_cd={cd}: padded={padded} reused={reused} hits={hits}");
    let dec = |t: &[u32]| -> String { String::from_utf8_lossy(&t.iter().flat_map(|&x| tk.decode_bytes(x)).collect::<Vec<u8>>()).to_string() };
    println!("[e8_desc] pos0 qualia={use_qualia} loop_cd={cd} ref{:?} {:?}\n[e8_desc] pos0 qualia={use_qualia} loop_cd={cd} mnt{:?} {:?}", ref_tok, dec(&ref_tok), mnt_tok, dec(&mnt_tok));
    let _ = std::fs::remove_file(&path);
    assert_eq!(mnt_tok, ref_tok, "pos-0 .ikv mount must generate the identical token sequence (qualia={use_qualia} loop_cd={cd})");
    }
}

/// Production prelude before the pos-0 `.ikv` check (streams=8, `.qualia`, an unaligned-BOS
/// `pack_ikv`, the CPU-offload round trip), to find which prior state changes the comparison.
#[test]
#[ignore]
fn pos0_ikv_after_production_prelude() {
    use inkling::engine::DEFAULT_LOOP_CD;
    use inkling::session::Session;
    use inkling::cpu_decode::{CpuDecoder, CpuModel};
    use std::sync::Arc;
    let qualia = format!("{}/ref/mechinterp-weightspace/inkling-full-sauce.qualia", env!("CARGO_MANIFEST_DIR"));
    let prelude = std::env::var("E8_PRELUDE").unwrap_or_default();
    let eng = engine(Some(KvFmt::Kivi72), 4096, 8, SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    eng.apply_qualia(&qualia);
    let tk = Tokenizer::load(&eng.g);
    let doc_text = (0..18)
        .map(|i| format!("Section {i}: The heterogeneous ROCm paged inference engine combines LS-KIVI-72 paged KV, Platonic E8 sparse attention, loop-wise contrastive decoding, and NoPE cross-user chunk reuse without losing numerical stability.\n"))
        .collect::<String>();

    if prelude.contains("cpu") {
        let think_prompt = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
            <|message_user|><|content_text|>Explain why 7 * 8 = 56 in one sentence.<|end_message|>\
            <|message_model|><|content_thinking|>Let me check 7 times 8.";
        let toks = tk.encode(think_prompt, true);
        let mut s = Session::new(&eng, &tk);
        let first = s.prefill(&toks);
        let mut feed = vec![first];
        let mut pos = toks.len();
        for _ in 0..2 {
            eng.set_tokens(pos, &[*feed.last().unwrap()]);
            eng.step(pos, true, true).waitUntilCompleted();
            feed.push(eng.token_at(pos + 1));
            pos += 1;
        }
        let cpu_model = Arc::new(CpuModel::from_engine(&eng).expect("CpuModel"));
        let mut cpu_dec = CpuDecoder::new(Arc::clone(&cpu_model), 6);
        let mut cpu_st = eng.demote_stream_to_cpu(0, feed[2]);
        for i in 2..6 {
            let _ = cpu_dec.step(&mut cpu_st, feed[i], eng.loop_cd.get(), eng.loop_cd_pass.get());
        }
        eng.promote_stream_to_gpu(0, &cpu_st);
        eng.reset_stream(0);
    }

    let path0 = std::env::temp_dir().join(format!("inkling_e8_prelude_pos0_{}.ikv", std::process::id()));
    if prelude.contains("pack") {
        let p32 = std::env::temp_dir().join(format!("inkling_e8_prelude_p32_{}.ikv", std::process::id()));
        let h = pack_ikv(&eng, &tk, &doc_text, "prod_doc", PackOpts { bos_sink: 8, ..Default::default() }, &p32).expect("pack bos=8");
        println!("[e8_desc] prelude pack: bos_stripped={} n_content={} n_tokens={} pages={}", h.bos_stripped, h.n_content_tokens, h.n_tokens, h.n_pages);
        let _ = std::fs::remove_file(&p32);
        eng.reset_stream(0);
    }
    let hdr = pack_ikv(&eng, &tk, &doc_text, "pos0", PackOpts { bos_sink: 0, ..Default::default() }, &path0).expect("pack pos0");
    let cart = inkling::ikv::load_ikv(&path0).expect("load pos0");
    let suffix = tk.encode("\nSummarize the engine architecture in one short sentence.", false);
    let mut p0 = cart.tokens.clone();
    p0.extend_from_slice(&suffix);
    println!("[e8_desc] prelude={prelude:?} pos0 cart content={} tokens={}", hdr.n_content_tokens, hdr.n_tokens);
    let run = |mount: bool| -> Vec<u32> {
        let mut srv = PagedBatchEngine::new(&eng, 2).with_prefix_sharing(!mount).with_chunk_reuse(!mount);
        if mount { srv.mount_ikv(&path0).expect("mount pos0"); }
        srv.admit(ServeReq::greedy(p0.clone(), 16, Some(tk.eos))).expect("admit");
        srv.run().pop().expect("outcome").tokens
    };
    let dec = |t: &[u32]| -> String { String::from_utf8_lossy(&t.iter().flat_map(|&x| tk.decode_bytes(x)).collect::<Vec<u8>>()).to_string() };
    let ref_tok = run(false);
    let ref2_tok = run(false);
    let mnt_tok = run(true);
    println!("[e8_desc] prelude={prelude:?} ref {:?} {:?}", ref_tok, dec(&ref_tok));
    println!("[e8_desc] prelude={prelude:?} ref2{:?} {:?}", ref2_tok, dec(&ref2_tok));
    println!("[e8_desc] prelude={prelude:?} mnt {:?} {:?}", mnt_tok, dec(&mnt_tok));
    if prelude.contains("nospf") {
        std::env::set_var("INK_SPARSE_PREFILL", "0");
        let r3 = run(false);
        let m3 = run(true);
        std::env::remove_var("INK_SPARSE_PREFILL");
        println!("[e8_desc] prelude={prelude:?} no-sparse-prefill ref {:?} {:?}", r3, dec(&r3));
        println!("[e8_desc] prelude={prelude:?} no-sparse-prefill mnt {:?} {:?}", m3, dec(&m3));
    }
    let _ = std::fs::remove_file(&path0);
    assert_eq!(mnt_tok, ref_tok, "pos-0 .ikv mount must generate the identical tokens (prelude={prelude:?})");
}

/// Sparse prefill must not depend on where the prompt is chunked: a span boundary that splits the
/// prompt (as a mount does) may not change the next-token distribution.
#[test]
#[ignore]
fn sparse_prefill_is_chunk_invariant() {
    let eng = engine(Some(KvFmt::Kivi72), 4096, 1, SparseCfg { top_k: 8, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
    let tk = Tokenizer::load(&eng.g);
    let doc_text = (0..18)
        .map(|i| format!("Section {i}: The heterogeneous ROCm paged inference engine combines LS-KIVI-72 paged KV, Platonic E8 sparse attention, loop-wise contrastive decoding, and NoPE cross-user chunk reuse without losing numerical stability.\n"))
        .collect::<String>();
    let mut toks = tk.encode(&doc_text, false);
    let suffix = tk.encode("\nSummarize the engine architecture in one short sentence.", false);
    toks.extend_from_slice(&suffix);
    let split = (toks.len() - suffix.len()) / KV_BLK * KV_BLK;

    // explicit chunk list; the split run inserts a chunk boundary at `split` (page aligned)
    let run = |spf: bool, split_at: Option<usize>| -> Vec<f32> {
        if spf { std::env::remove_var("INK_SPARSE_PREFILL"); } else { std::env::set_var("INK_SPARSE_PREFILL", "0"); }
        eng.reset_stream(0);
        eng.set_tokens_on(0, 0, &toks);
        eng.reserve(toks.len() + 16, true);
        eng.ensure_batch(eng.chunk);
        let ch = eng.chunk;
        let mut bounds = Vec::new();
        let mut p = 0usize;
        while p < toks.len() {
            bounds.push(p);
            let step = split_at.map_or(ch, |s| if p < s { ch.min(s - p) } else { ch });
            p += step;
        }
        for (i, &p0) in bounds.iter().enumerate() {
            let t = bounds.get(i + 1).copied().unwrap_or(toks.len()) - p0;
            let cb = eng.gpu.cmd();
            eng.encode_prefill_on(0, &cb, p0, t, i + 1 == bounds.len(), false);
            cb.commit();
            cb.waitUntilCompleted();
        }
        eng.paged_finish_prefill_on(0);
        let lg = eng.logits().to_vec();
        std::env::remove_var("INK_SPARSE_PREFILL");
        lg
    };
    for spf in [false, true] {
        let a = run(spf, None);
        let b = run(spf, Some(split));
        let (kl, ap, aq, abs) = kld(&a, &b, eng.softcap);
        println!(
            "[e8_desc] sparse_prefill={spf} chunk-invariance at {split}/{}: argmax {ap} vs {aq}, max|dlogit|={abs:.3e}, KLD={kl:.3e}",
            toks.len()
        );
        assert!(kl < 1e-3, "segmentation changed the distribution (sparse_prefill={spf}): KLD {kl:.3e}");
        assert_eq!(ap, aq, "segmentation changed the argmax (sparse_prefill={spf})");
    }
}

/// Real-code sparse KLD: dense reference vs sparse, teacher-forced, on the Mezzano OS Lisp sources
/// (`INK_LISP_DIR`, default `target/mi/mezzano_lisp`) at `INK_KLD_CTX` tokens (default 32768).
/// Needle recall and diffuse-context KLD are different measurements: a z-scored page max can find a
/// spike page while the renormalized softmax over the bulk is still wrong.
#[test]
#[ignore]
fn mezzano_real_code_sparse_kld() {
    let dir = std::env::var("INK_LISP_DIR").unwrap_or_else(|_| "target/mi/mezzano_lisp".into());
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {dir}: {e} (copy Mezzano *.lisp files there or set INK_LISP_DIR)"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "lisp"))
        .collect();
    files.sort();
    let mut text = String::new();
    for p in &files {
        if let Ok(s) = std::fs::read_to_string(p) {
            text.push_str(&s);
            text.push('\n');
        }
        if text.len() > 500_000 { break; }
    }
    let ctx: usize = std::env::var("INK_KLD_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
    let steps = 8usize;
    println!("[e8_desc] mezzano: {} files, {} chars, ctx={ctx}, steps={steps}", files.len(), text.len());

    let run = |sparse: SparseCfg, stein: bool, spf: bool, teacher: Option<&[u32]>, tag: &str| -> (Vec<f32>, u32, Vec<Vec<f32>>, Vec<u32>) {
        if stein {
            std::env::remove_var("INK_SPARSE_STEIN_OFF");
            std::env::remove_var("INK_SPARSE_STEIN");
        } else {
            std::env::set_var("INK_SPARSE_STEIN_OFF", "1");
        }
        let eng = engine(Some(KvFmt::Kivi72), ctx, 1, sparse);
        let tk = Tokenizer::load(&eng.g);
        let mut toks = tk.encode(&text, false);
        toks.truncate(ctx - steps - 160);
        // `INK_KLD_PROMPT=N` pins the prompt length independently of the engine's `max_ctx`.
        if let Some(p) = std::env::var("INK_KLD_PROMPT").ok().and_then(|v| v.parse::<usize>().ok()) {
            toks.truncate(p);
        }
        // A comprehension question forces the far field to matter; plain code continuation mostly
        // attends the dense recent window and would report ~0 KLD for any k.
        toks.extend(tk.encode(
            "\n<|message_user|><|content_text|>Using the Mezzano source above, explain in one sentence what the scheduler does and name one function it uses.<|end_message|><|message_model|><|content_text|>",
            true,
        ));
        let prompt = toks.len();
        eng.reset_stream(0);
        let mut s = inkling::session::Session::new(&eng, &tk);
        if spf { std::env::remove_var("INK_SPARSE_PREFILL"); } else { std::env::set_var("INK_SPARSE_PREFILL", "0"); }
        let mut tok = s.prefill(&toks);
        let pre_tok = tok;   // the prefill's own sample: the dense run's is the step-0 teacher
        let pre = eng.logits().to_vec();   // logits at the end of the prompt: isolates the prefill
        std::env::remove_var("INK_SPARSE_PREFILL");
        if std::env::var_os("INK_KLD_DUMP_SEL").is_some() {
            // The prefill list slots hold the *last* chunk's lists (last full layer to execute).
            for sb in [0usize, 1, 15, 21] {
                let slot = eng.debug_prefill_list_slot(sb);
                eprintln!("[sel] {tag} sb={sb} slot={slot}: {:?}", eng.debug_page_set_list(slot, 70));
            }
        }
        let mut pos = prompt;
        let mut lgs = Vec::with_capacity(steps);
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            // `teacher[i]` is the input at step `i`: the dense run's prefill argmax for step 0, then its
            // own sampled tokens. Every run then decodes the same positions, so the KLD measures
            // attention, not a diverged context.
            if let Some(t) = teacher { tok = t[pos - prompt]; }
            eng.set_tokens(pos, &[tok]);
            eng.step(pos, true, true).waitUntilCompleted();
            lgs.push(eng.logits().to_vec());
            tok = eng.token_at(pos + 1);
            out.push(tok);
            pos += 1;
        }
        println!("[e8_desc] mezzano {tag}: {prompt} prompt tok, {} pages, {steps} decode steps", prompt / KV_BLK);
        (pre, pre_tok, lgs, out)
    };
    let exact = SparseCfg { top_k: 10_000_000, prefetch_k: 0, sink_pages: 2, recent_pages: DEFAULT_RECENT_PAGES };
    let (dense_pre, dense_pre_tok, dense_lg, dense_tok) = run(exact, false, false, None, "dense");
    let mut teacher: Vec<u32> = Vec::with_capacity(steps);
    teacher.push(dense_pre_tok);
    teacher.extend_from_slice(&dense_tok[..steps - 1]);
    let report = |pre: &[f32], lg: &[Vec<f32>], tok: &[u32], tag: &str| {
        let (mut sum_kl, mut agree) = (0.0f64, 0usize);
        let mut per_step = Vec::with_capacity(lg.len());
        for (a, b) in dense_lg.iter().zip(lg) {
            let (kl, ap, aq, _) = kld(a, b, 0.0);
            per_step.push(format!("{kl:.4}"));
            sum_kl += kl;
            agree += usize::from(ap == aq);
        }
        let (pre_kl, _, _, _) = kld(&dense_pre, pre, 0.0);
        if std::env::var_os("INK_KLD_DEBUG").is_some() {
            let l1 = |v: &[f32]| v.iter().map(|x| x.abs() as f64).sum::<f64>();
            eprintln!("[kld-dbg] {tag}: dense_l1={:.6e} pre_l1={:.6e} dense[0..3]={:?} pre[0..3]={:?}",
                      l1(&dense_pre), l1(pre), &dense_pre[..3], &pre[..3]);
        }
        let tok_agree = dense_tok.iter().zip(tok).filter(|(a, b)| a == b).count();
        eprintln!("[e8_desc] mezzano {tag} vs dense: mean KLD={:.6} (prefill {:.6}), argmax {agree}/{steps}, tokens {tok_agree}/{steps}, steps [{}]",
                  sum_kl / steps as f64, pre_kl, per_step.join(" "));
    };
    // `INK_KLD_RECENTS=2,8,16,32` sweeps the sparse window's dense trailing `recent_pages`; 32 pages
    // is `EXT`, the end of the model's relative-bias horizon (near tokens must be dense there).
    let recents: Vec<usize> = std::env::var("INK_KLD_RECENTS").ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    if !recents.is_empty() {
        let dense_prefill = std::env::var("INK_KLD_DENSE_PREFILL").ok().as_deref() == Some("1");
        let no_stein = std::env::var("INK_KLD_NO_STEIN").ok().as_deref() == Some("1");
        let topk: usize = std::env::var("INK_KLD_TOPK").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        for recent in recents {
            let tag = format!("k={topk}{}{} recent={recent}",
                              if no_stein { "" } else { "+stein" },
                              if dense_prefill { "+dense-prefill" } else { "+sparse-prefill" });
            let (pre, _, lg, tok) = run(SparseCfg { top_k: topk, prefetch_k: 0, sink_pages: 2, recent_pages: recent },
                                     !no_stein, !dense_prefill, Some(&teacher), &tag);
            report(&pre, &lg, &tok, &tag);
        }
        return;
    }
    for (k, stein, spf) in [(1, false, false), (8, false, false), (32, false, false), (32, true, false), (32, true, true), (128, true, true), (256, true, true)] {
        let tag = format!("k={k}{}{}", if stein { "+stein" } else { "" }, if spf { "+sparse-prefill" } else { "" });
        let (pre, _, lg, tok) = run(SparseCfg { top_k: k, prefetch_k: 0, sink_pages: 2, recent_pages: DEFAULT_RECENT_PAGES }, stein, spf, Some(&teacher), &tag);
        report(&pre, &lg, &tok, &tag);
    }
}

/// Sparse prefill must be byte-reproducible: two identical prefills of the same prompt must write
/// the same K/V pages (a `.ikv` cartridge is a snapshot of them). Dense already is; sparse selects
/// pages, so its selector must be a pure function of the chunk's own descriptors, and the per-slot
/// summaries must cover the chunk's complete pages before selection reads them.
#[test]
#[ignore]
fn sparse_prefill_is_reproducible() {
    let tk_eng = engine(Some(KvFmt::Kivi72), 4096, 1, SparseCfg { top_k: 4, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
    let tk = Tokenizer::load(&tk_eng.g);
    let src = std::fs::read_to_string("src/kivi.rs").expect("read src/kivi.rs");
    let mut toks = tk.encode(&src, false);
    toks.truncate(3800);
    drop(tk_eng);
    for (top_k, tag) in [(4usize, "pruning"), (120, "identity list")] {
        let eng = engine(Some(KvFmt::Kivi72), 4096, 1, SparseCfg { top_k, prefetch_k: 0, sink_pages: 2, recent_pages: 2 });
        let run = || -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
            eng.reset_stream(0);
            eng.set_tokens_on(0, 0, &toks);
            eng.reserve(toks.len() + 16, true);
            eng.ensure_batch(eng.chunk);
            let mut p = 0usize;
            while p < toks.len() {
                let t = (toks.len() - p).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill_on(0, &cb, p, t, false, false);
                cb.commit();
                cb.waitUntilCompleted();
                p += t;
            }
            eng.paged_finish_prefill_on(0);
            let n = toks.len() / KV_BLK;
            let pids = page_pids(&eng, 0, n);
            (pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect(), eng.read_page_e8_descs(&pids))
        };
        let (a, da) = run();
        let (b, db) = run();
        let pages = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        let descs = da.iter().zip(&db).filter(|(x, y)| x != y).count();
        eprintln!("[e8_desc] sparse prefill reproducibility ({tag}, top_k={top_k}): {pages}/{} pages, {descs}/{} descriptors differ",
                  toks.len() / KV_BLK, toks.len() / KV_BLK);
        assert_eq!(pages, 0, "{tag}: two identical sparse prefills wrote different K/V pages");
        assert_eq!(descs, 0, "{tag}: two identical sparse prefills wrote different descriptors");
    }
}
