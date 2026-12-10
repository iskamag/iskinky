//! Single-load end-to-end GPU test for the full production serving stack:
//!   `batched (-b 4) + --kivi72 + --sparse-topk 8 + --qualia (thinking-gated + ternary + v2 all levers) +
//!    --dspark (multi-turn + B=4 swarm) + DualSAM stochastic (temp>0) + --cpu-offload (demote/promote) +
//!    unified NoPE .ikv chunk-reuse + --loop-cd 0.35 + hard ThinkingBudget + INK_CPU_MOE host-tiered MoE`
//!
//! Run:
//!   ./tools/inkdev.sh test serve_e2e -- production_stack

use std::path::Path;
use std::sync::{Arc, Mutex};

use inkling::cpu_decode::{CpuDecoder, CpuModel};
use inkling::engine::{BatchSample, Engine, LoadOpts, DEFAULT_LOOP_CD, KV_DISK};
use inkling::ikv::{pack_ikv, PackOpts};
use inkling::paged::PageBudget;
use inkling::serve::{PagedBatchEngine, ServeReq, ThinkingBudget};
use inkling::session::Session;
use inkling::sparse::SparseCfg;
use inkling::tokenizer::Tokenizer;

static GPU: Mutex<()> = Mutex::new(());

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

/// Defaults to the `.qualia` of *this* checkout (not the one at `/w/erisinky`), so a worktree
/// build reads its own `ref/` and two checkouts do not share a cartridge file.
fn qualia_path() -> String {
    std::env::var("INK_QUALIA")
        .unwrap_or_else(|_| format!("{}/ref/mechinterp-weightspace/inkling-full-sauce.qualia", env!("CARGO_MANIFEST_DIR")))
}

fn dspark_path() -> String {
    std::env::var("INK_DSPARK")
        .unwrap_or_else(|_| "/models/dspark-Inkling-2-Mini-Q8_0.gguf".into())
}

fn kld(p: &[f32], q: &[f32], softcap: f32) -> (f64, usize, usize) {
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
    for (&a, &b) in p.iter().zip(q) {
        let (la, lb) = (cap(a) as f64 - lp, cap(b) as f64 - lq);
        let pa = la.exp();
        if pa > 0.0 { kl += pa * (la - lb); }
    }
    (kl, ap, aq)
}

#[test]
#[ignore]
fn production_stack_unified_e2e() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");

    let qpath = qualia_path();
    let dpath = dspark_path();
    assert!(Path::new(&qpath).exists(), "missing .qualia cartridge at {qpath}");
    assert!(Path::new(&dpath).exists(), "missing DSpark GGUF at {dpath}");

    let max_ctx = 4096usize;
    let extra_reserve_bytes = inkling::dspark::dspark_vram_reserve(max_ctx, 8);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            // Exercise GPU-native multi-stream Platonic E8+Stein sparse full-attention live across B=1, B=4, B=8,
            // and DSpark/DualSAM verify. Production `top_k = 32`: the pruning threshold is
            // 2 + 32 + 2 = 36 pages = 1152 tok, so `ikv_query` (~2200 tok) prunes while short
            // prompts stay dense (they are below the threshold by design).
            sparse: SparseCfg { top_k: 32, prefetch_k: 0, sink_pages: 2, recent_pages: 2 },
            streams: 8,
            page_budget: Some(PageBudget::from_env()),
            extra_reserve_bytes,
            ..Default::default()
        },
    );
    assert_eq!(eng.loop_cd.get(), DEFAULT_LOOP_CD);
    assert!(eng.sparse_on(), "sparse-paged full-attention must be enabled in production_stack");

    // 1. `.qualia` application must NOT change `model_fingerprint()` (so `.ikv` / disk caches stay reusable),
    //    while `qualia_fingerprint()` records the diagnostic FNV-1a hash of the applied cartridge.
    let fp_base = eng.model_fingerprint();
    assert_eq!(eng.qualia_fingerprint(), 0);
    eng.apply_qualia(&qpath);
    let fp_qualia = eng.model_fingerprint();
    assert_eq!(fp_base, fp_qualia, "model_fingerprint must stay invariant to .qualia");
    assert_ne!(eng.qualia_fingerprint(), 0, "qualia_fingerprint must record applied cartridge");

    let tk = Tokenizer::load(&eng.g);

    // 2. GPU <-> CPU offload parity WITH thinking-gated + ternary `.qualia` active
    {
        let think_prompt = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
            <|message_user|><|content_text|>Explain why 7 * 8 = 56 in one sentence.<|end_message|>\
            <|message_model|><|content_thinking|>Let me check 7 times 8.";
        let toks = tk.encode(think_prompt, true);
        let (n_gpu1, n_cpu, n_gpu2) = (2usize, 4usize, 3usize);
        let total = n_gpu1 + n_cpu + n_gpu2;

        // Pure-GPU reference
        let (feed, ref_lgs) = {
            let mut s = Session::new(&eng, &tk);
            let first = s.prefill(&toks);
            let mut feed = vec![first];
            let mut lgs = Vec::with_capacity(total);
            let mut pos = toks.len();
            for _ in 0..total {
                eng.set_tokens(pos, &[*feed.last().unwrap()]);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                feed.push(eng.token_at(pos + 1));
                pos += 1;
            }
            (feed, lgs)
        };

        // GPU -> demote -> CPU (COW .qualia + thinking-gated bias) -> promote -> GPU
        let cpu_model = Arc::new(CpuModel::from_engine(&eng).expect("AVX2 CpuModel with .qualia"));
        let mut cpu_dec = CpuDecoder::new(Arc::clone(&cpu_model), 6);
        let mut s = Session::new(&eng, &tk);
        let _ = s.prefill(&toks);
        let mut pos = toks.len();
        for i in 0..n_gpu1 {
            eng.set_tokens(pos, &[feed[i]]);
            eng.step(pos, true, true).waitUntilCompleted();
            pos += 1;
        }
        let mut cpu_st = eng.demote_stream_to_cpu(0, feed[n_gpu1]);
        assert!(cpu_st.in_think, "demoted stream inside <|content_thinking|> must preserve in_think=true");
        let mut sum_kl_cpu = 0.0f64;
        for i in n_gpu1..n_gpu1 + n_cpu {
            let (_am, lg) = cpu_dec.step(&mut cpu_st, feed[i], eng.loop_cd.get(), eng.loop_cd_pass.get());
            let (kl, _, _) = kld(&ref_lgs[i], lg, eng.softcap);
            sum_kl_cpu += kl;
            pos += 1;
        }
        eng.promote_stream_to_gpu(0, &cpu_st);
        let mut sum_kl_gpu2 = 0.0f64;
        for i in n_gpu1 + n_cpu..total {
            eng.set_tokens(pos, &[feed[i]]);
            eng.step(pos, true, true).waitUntilCompleted();
            let (kl, _, _) = kld(&ref_lgs[i], eng.logits(), eng.softcap);
            sum_kl_gpu2 += kl;
            pos += 1;
        }
        let mean_cpu = sum_kl_cpu / n_cpu as f64;
        let mean_gpu2 = sum_kl_gpu2 / n_gpu2 as f64;
        eprintln!("[prod_stack] .qualia+kivi72+loopcd CPU-offload parity: CPU KLD={mean_cpu:.6}, post-promote GPU KLD={mean_gpu2:.6}");
        assert!(mean_cpu < 0.02, "CPU+qualia KLD too high: {mean_cpu}");
        assert!(mean_gpu2 < 0.02, "post-promote GPU+qualia KLD too high: {mean_gpu2}");
        eng.reset_stream(0);
    }

    // 3. Pack an `.ikv` cartridge under `--kivi72 --qualia`, attach DSpark, and exercise the full
    //    `PagedBatchEngine` stack: DSpark multi-turn + thinking budget + .ikv chunk reuse + B=4 swarm + CPU offload.
    let ikv_path = std::env::temp_dir().join(format!("inkling_prod_stack_{}.ikv", std::process::id()));
    let doc_text = (0..18)
        .map(|i| format!("Section {i}: The heterogeneous ROCm paged inference engine combines LS-KIVI-72 paged KV, Platonic E8 sparse attention, loop-wise contrastive decoding, and NoPE cross-user chunk reuse without losing numerical stability.\n"))
        .collect::<String>();
    let hdr = pack_ikv(&eng, &tk, &doc_text, "prod_doc", PackOpts { bos_sink: 8, ..Default::default() }, &ikv_path)
        .expect("pack_ikv under kivi72+qualia");
    assert_eq!(hdr.model_fp, fp_base, ".ikv header must carry model geometry fingerprint (invariant to .qualia)");
    assert!(hdr.has_seam(), "v2 .ikv under kivi72+qualia must carry trailing SWA+CS seam");

    // Also pack a sub-1024-tok pos-0 `.ikv` (`bos_sink=0`) with SWA+CS seam under `--kivi72 --loop-cd --qualia`
    // and verify 100% bit-exact zero-replay prefix reload!
    let ikv0_path = std::env::temp_dir().join(format!("inkling_prod_pos0_{}.ikv", std::process::id()));
    let hdr0 = pack_ikv(&eng, &tk, &doc_text, "prod_doc_pos0", PackOpts { bos_sink: 0, ..Default::default() }, &ikv0_path)
        .expect("pack_ikv bos_sink=0 under kivi72+qualia");
    assert_eq!(hdr0.bos_stripped, 0);
    assert!(hdr0.has_seam());
    {
        let cart0 = inkling::ikv::load_ikv(&ikv0_path).expect("load pos0 .ikv");
        let suffix = tk.encode("\nSummarize the engine architecture in one short sentence.", false);
        let mut p0 = Vec::with_capacity(cart0.tokens.len() + suffix.len());
        p0.extend_from_slice(&cart0.tokens);
        p0.extend_from_slice(&suffix);

        let ref_out = {
            let mut s0 = PagedBatchEngine::new(&eng, 2).with_prefix_sharing(false).with_chunk_reuse(false);
            s0.admit(ServeReq::greedy(p0.clone(), 16, Some(tk.eos))).unwrap();
            s0.run().pop().unwrap()
        };
        let seam_out = {
            let mut s1 = PagedBatchEngine::new(&eng, 2).with_prefix_sharing(true).with_chunk_reuse(true);
            s1.mount_ikv(&ikv0_path).expect("mount pos0 .ikv under kivi72+qualia");
            s1.admit(ServeReq::greedy(p0, 16, Some(tk.eos))).unwrap();
            let o = s1.run().pop().unwrap();
            let st = s1.stats();
            assert_eq!(st.prefix_hits, 1, "pos-0 .ikv must hit prefix cache");
            assert_eq!(o.cached_tokens, cart0.tokens.len());
            o
        };
        assert_eq!(seam_out.tokens, ref_out.tokens, "pos-0 .ikv SWA+CS seam must be 100% bit-exact under kivi72+loopcd+qualia");
        eprintln!(
            "[prod_stack] pos-0 .ikv SWA+CS seam BIT-EXACT ({} tok reused, {} swa seam pages, 0 replay)",
            cart0.tokens.len(), hdr0.n_swa_pages
        );
    }
    let _ = std::fs::remove_file(&ikv0_path);

    eng.attach_dspark(&dpath, 5);

    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };

    let tok_think_open = tk.encode("<|content_thinking|>", true)[0];
    let tok_end = tk.encode("<|end_message|>", true)[0];
    let force_close = tk.encode("<|end_message|><|message_model|><|content_text|>", true);

    {
        let mut srv = PagedBatchEngine::new(&eng, 8)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_cpu_offload(true, 256);
        srv.mount_ikv(&ikv_path).expect("mount .ikv with .qualia active (no span_inject or qualia_fp gate)");

        // 3a. Turn 1: DSpark + hard ThinkingBudget (8 thinking tokens) + multi-turn prefix capture
        let t1_prompt = tk.encode(
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Write a short Rust function `fn add(a: i32, b: i32) -> i32`.<|end_message|>",
            true,
        );
        let tb = ThinkingBudget {
            max_tokens: 8,
            think_start_tok: tok_think_open,
            end_msg_tok: tok_end,
            force_close_toks: force_close.clone(),
        };
        let id1 = srv.admit_with_thinking_budget(
            ServeReq {
                prompt: t1_prompt.clone(),
                max_new: 40,
                sample: BatchSample::greedy(),
                seed: 7,
                eos: Some(tk.eos),
                contexts: Vec::new(),
                },
            Some(tb),
        ).expect("admit turn 1");
        let out1 = srv.run();
        assert_eq!(out1.len(), 1);
        assert_eq!(out1[0].id, id1);
        assert!(!out1[0].tokens.is_empty());
        let st1 = srv.stats();
        eprintln!(
            "[prod_stack] Turn 1 (DSpark+qualia+kivi72+budget): gen={} tok, verify_rounds={}, draft_acc={}/{}",
            out1[0].tokens.len(), st1.spec.verify_rounds, st1.spec.draft_accepted, st1.spec.draft_proposed,
        );
        assert!(st1.spec.verify_rounds > 0, "Turn 1 must exercise DSpark verify rounds");

        // 3b. Turn 2: multi-turn continuation (prefix hit + DSpark re-attach!)
        let mut t2_prompt = t1_prompt.clone();
        t2_prompt.extend_from_slice(&out1[0].tokens);
        t2_prompt.extend_from_slice(&tk.encode("<|message_user|><|content_text|>Now write `fn mul(a: i32, b: i32) -> i32`.<|end_message|>", true));
        let id2 = srv.admit(ServeReq {
            prompt: t2_prompt,
            max_new: 28,
            sample: BatchSample::greedy(),
            seed: 11,
            eos: Some(tk.eos),
                contexts: Vec::new(),
                }).expect("admit turn 2");
        let out2 = srv.run();
        assert_eq!(out2.len(), 1);
        assert_eq!(out2[0].id, id2);
        let st2 = srv.stats();
        eprintln!(
            "[prod_stack] Turn 2 (multi-turn re-attach): cached_prefix={}, prefix_hits={}, gen={}",
            out2[0].cached_tokens, st2.prefix_hits, out2[0].tokens.len(),
        );
        assert!(st2.prefix_hits >= 1, "Turn 2 must hit prefix cache");

        // 3c. Swarm burst (B=4): active stream gets demoted to CPU during a long prefill while
        //     another stream hits the mounted `.ikv` cartridge!
        let short_p = tk.encode(
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Count from 1 to 20 separated by commas.<|end_message|>",
            true,
        );
        let _id_dec = srv.admit(ServeReq {
            prompt: short_p,
            max_new: 24,
            sample: BatchSample::greedy(),
            seed: 19,
            eos: Some(tk.eos),
                contexts: Vec::new(),
                }).expect("admit decode stream");
        // Advance until the first stream finishes prefill and enters Decoding.
        for _ in 0..8 {
            let ev = srv.step();
            if ev.did_decode { break; }
        }
        // Now admit 3 concurrent swarm requests: one hitting the `.ikv` cartridge (with >1024-token
        // trailing context so the `.ikv` span sits outside the SWA window!) + two long prefills!
        let cart_loaded = inkling::ikv::load_ikv(&ikv_path).expect("load_ikv");
        let mut ikv_query = tk.encode(
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Document excerpt:\n",
            true,
        );
        ikv_query.extend_from_slice(&cart_loaded.tokens);
        let trail = (0..60)
            .map(|i| format!("Follow-up note {i}: verify page alignment, Hadamard sign flips, and chunk reuse across agents.\n"))
            .collect::<String>();
        ikv_query.extend_from_slice(&tk.encode(&format!("\n{trail}Summarize in 5 words.<|end_message|>"), true));
        let long_a = tk.encode(
            &format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
                 <|message_user|><|content_text|>{}What is 2+2?<|end_message|>",
                "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. ".repeat(40)
            ),
            true,
        );
        let long_b = tk.encode(
            &format!(
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
                 <|message_user|><|content_text|>{}What is 3+3?<|end_message|>",
                "One two three four five six seven eight nine ten eleven twelve. ".repeat(15)
            ),
            true,
        );
        for (idx, p) in [ikv_query, long_a, long_b].into_iter().enumerate() {
            srv.admit(ServeReq {
                prompt: p,
                max_new: 16,
                sample: BatchSample::greedy(),
                seed: 30 + idx as u64,
                eos: Some(tk.eos),
                contexts: Vec::new(),
                }).expect("admit swarm req");
        }
        let rounds_before_swarm = srv.stats().spec.verify_rounds;
        let acc_before_swarm = srv.stats().spec.draft_accepted;
        let swarm_out = srv.run();
        assert_eq!(swarm_out.len(), 4, "all 4 swarm requests must complete");
        let st = srv.stats();
        let swarm_rounds = st.spec.verify_rounds - rounds_before_swarm;
        let swarm_acc = st.spec.draft_accepted - acc_before_swarm;
        eprintln!(
            "[prod_stack] Swarm B=4 done: peak_B={}, swarm_verify_rounds={}, swarm_acc={}, chunk_hits={}, chunk_reused={}, cpu_demote={}, cpu_promote={}, cpu_tok={}",
            st.peak_batch, swarm_rounds, swarm_acc, st.chunk_hits, st.chunk_reused_tokens, st.cpu_demotions, st.cpu_promotions, st.cpu_decode_tokens,
        );
        assert!(st.chunk_hits >= 1, "mounted .ikv must trigger chunk_reuse hit");
        assert!(st.cpu_demotions >= 1, "long swarm prefill must trigger --cpu-offload demotion");
        assert!(swarm_rounds >= 1, "Swarm B=4 must run multi-stream speculative verification");
        assert!(swarm_acc >= 1, "Swarm B=4 multi-stream DSpark/SAM must accept draft tokens");

        // 3d. Shared-prefix B=2 swarm with DSpark active-slot fork + lossless greedy parity!
        let sys_prefix = "<|message_system|><|content_text|>Thinking effort level: 0.2. Always answer concisely in Rust.<|end_message|>";
        let p_a = tk.encode(&format!("{sys_prefix}<|message_user|><|content_text|>Write `fn sq(x: i32) -> i32`.<|end_message|>"), true);
        let p_b = tk.encode(&format!("{sys_prefix}<|message_user|><|content_text|>Write `fn cube(x: i32) -> i32`.<|end_message|>"), true);
        let r_before = srv.stats().spec.verify_rounds;
        let a_before = srv.stats().spec.draft_accepted;
        let id_a = srv.admit(ServeReq { prompt: p_a.clone(), max_new: 20, sample: BatchSample::greedy(), seed: 41, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
        let id_b = srv.admit(ServeReq { prompt: p_b.clone(), max_new: 20, sample: BatchSample::greedy(), seed: 42, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
        let pair_out = srv.run();
        let st_pair = srv.stats();
        let pair_rounds = st_pair.spec.verify_rounds - r_before;
        let pair_acc = st_pair.spec.draft_accepted - a_before;
        eprintln!("[prod_stack] Shared-prefix B=2 DSpark: verify_rounds={}, draft_acc={}", pair_rounds, pair_acc);
        assert!(pair_rounds >= 2 && pair_acc >= 2, "Shared-prefix B=2 swarm must run multi-stream DSpark");
        let tok_a = pair_out.iter().find(|o| o.id == id_a).unwrap().tokens.clone();
        let tok_b = pair_out.iter().find(|o| o.id == id_b).unwrap().tokens.clone();

        // 3d2. Stochastic DualSAM + DSpark (temp=0.7) across B=2 echo streams!
        let echo_src = "pub struct RingBuf<T> { buf: Vec<T>, head: usize, tail: usize, mask: usize }\n\
                        impl<T: Default + Copy> RingBuf<T> { pub fn new(cap: usize) -> Self { Self { buf: vec![T::default(); cap], head: 0, tail: 0, mask: cap - 1 } } }";
        let echo_p = tk.encode(
            &format!("<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>\
                      <|message_user|><|content_text|>Repeat this exact Rust snippet verbatim:\n{echo_src}<|end_message|>"),
            true,
        );
        let samp = BatchSample { temp: 0.7, top_p: 0.95, top_k: 40 };
        let r_sam0 = srv.stats().spec.verify_rounds;
        let _s1 = srv.admit(ServeReq { prompt: echo_p.clone(), max_new: 24, sample: samp, seed: 101, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
        let _s2 = srv.admit(ServeReq { prompt: echo_p, max_new: 24, sample: samp, seed: 202, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
        let sam_out = srv.run();
        assert_eq!(sam_out.len(), 2);
        let sam_rounds = srv.stats().spec.verify_rounds - r_sam0;
        eprintln!("[prod_stack] Stochastic B=2 DualSAM+DSpark+sparse: verify_rounds={sam_rounds}, gens=[{}, {}]",
            sam_out[0].tokens.len(), sam_out[1].tokens.len());
        assert!(sam_rounds >= 1, "Stochastic B=2 echo must run speculative verify rounds");

        // 3d3. B=8 swarm burst (kivi72 + sparse + loopcd + qualia + DSpark sync retention through B=8->1 drain!)
        let b8_prompts = [
            "List 3 prime numbers.",
            "Name 3 noble gases.",
            "Write `fn id(x: i32) -> i32` in Rust.",
            "Define entropy in one sentence.",
            "What is the capital of Japan?",
            "Name 3 sorting algorithms.",
            "What is 7 * 8?",
            "Give one benefit of Rust ownership.",
        ];
        for (idx, q) in b8_prompts.iter().enumerate() {
            let p = tk.encode(
                &format!("<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>\
                          <|message_user|><|content_text|>{q}<|end_message|>"),
                true,
            );
            srv.admit(ServeReq {
                prompt: p,
                max_new: 10 + (idx % 3) * 4,
                sample: BatchSample::greedy(),
                seed: 300 + idx as u64,
                eos: Some(tk.eos),
                contexts: Vec::new(),
                }).expect("admit B=8 swarm req");
        }
        let b8_out = srv.run();
        assert_eq!(b8_out.len(), 8, "all 8 B=8 swarm requests must complete");
        assert_eq!(srv.stats().peak_batch, 8, "B=8 swarm burst must reach peak_batch=8");
        eprintln!("[prod_stack] B=8 swarm burst done: peak_B={}, total_gen={}",
            srv.stats().peak_batch, b8_out.iter().map(|o| o.tokens.len()).sum::<usize>());
        drop(srv);

        // Verify 100% greedy token-for-token parity against single-stream non-speculative greedy decode!
        for (label, prompt, got) in [("pair_a", &p_a, &tok_a), ("pair_b", &p_b, &tok_b)] {
            let mut sess = inkling::session::Session::new(&eng, &tk);
            let first = sess.prefill(prompt);
            let mut ref_toks = Vec::new();
            let mut smp = inkling::sampler::Sampler::new(0.0, 0, 1.0, eng.softcap, 0);
            sess.generate(first, 20, &mut smp, |t| { ref_toks.push(t); true });
            eng.reset_stream(0);
            assert_eq!(got.as_slice(), ref_toks.as_slice(), "multi-stream DSpark {label} must be 100% lossless greedy");
        }
    }

    let _ = std::fs::remove_file(&ikv_path);

    // 3e. Exercise ALL new QUALIA02 v2 levers (GAIN, PB, RouterLogit, CtrlLatent, AttnGatePre,
    //     MixIn, RouteSoft/CtrlProbe/ResProbe gates, CTRLSCALE, LowRank, LogitBias) and verify
    //     GPU <-> CpuDecoder parity + zero page leaks!
    {
        use inkling::qualia::*;
        let v2_path = std::env::temp_dir().join(format!("inkling_v2_levers_{}.q2", std::process::id()));
        let qv2 = QualiaFile {
            ternary: vec![
                TernaryEdit { layer: 12, target: TernaryTarget::CtrlGain, expert: 3, index: 5, op: TernaryOp::Flip },
            ],
            gains: vec![
                GainEdit { layer: 10, target: TernaryTarget::AttnK, expert: 0, index: 3, scale_f16: inkling::kvrec::f32_to_f16_bits(0.75) },
            ],
            biases: vec![
                BiasEdit { layer: 15, pass_mask: 0x04, target: BiasTarget::RouterLogit, flags: 0, gate_id: NO_GATE, scale: 1.0, data: vec![-0.05; 128] },
                BiasEdit { layer: 12, pass_mask: 0x04, target: BiasTarget::CtrlLatent, flags: 3 << BIAS_CTRL_SHIFT, gate_id: NO_GATE, scale: 1.0, data: vec![0.1; 64] },
                BiasEdit { layer: 9, pass_mask: 0x04, target: BiasTarget::AttnGatePre, flags: 0, gate_id: NO_GATE, scale: 1.0, data: vec![-0.2; 24] },
                BiasEdit { layer: 14, pass_mask: 0x02, target: BiasTarget::MixIn, flags: 0, gate_id: NO_GATE, scale: 0.02, data: vec![0.1; QUALIA_E] },
                BiasEdit { layer: 15, pass_mask: 0x04, target: BiasTarget::PostFfn, flags: 0, gate_id: 0, scale: 0.15, data: vec![0.05; QUALIA_E] },
                BiasEdit { layer: 12, pass_mask: 0x04, target: BiasTarget::PostAttn, flags: 0, gate_id: 1, scale: 0.1, data: vec![-0.05; QUALIA_E] },
                BiasEdit { layer: 14, pass_mask: 0x02, target: BiasTarget::PostFfn, flags: BIAS_FLAG_NO_CD_TAIL, gate_id: 2, scale: 0.1, data: vec![0.04; QUALIA_E] },
            ],
            pbs: vec![
                PbEdit { kind: PbKind::ExpBias, layer: 14, op: PbOp::Add, idx: 7, value: -0.05 },
                PbEdit { kind: PbKind::FfnPostConv, layer: 14, op: PbOp::Scale, idx: 3, value: 0.95 },
            ],
            gates: vec![
                Gate { kind: GateKind::RouteSoft, combine: GateCombine::And, exec: 39, flags: 0, params: GateParams::RouteSoft(vec![(87, 0.0, 4.0), (12, 0.2, 4.0)]) },
                Gate { kind: GateKind::CtrlProbe, combine: GateCombine::And, exec: 36, flags: 0, params: GateParams::Probe { w: vec![0.05; 64], theta: 0.0, gamma: 2.0 } },
                Gate { kind: GateKind::ResProbe, combine: GateCombine::And, exec: 26, flags: 0, params: GateParams::Probe { w: vec![0.01; QUALIA_E], theta: 0.0, gamma: 1.0 } },
            ],
            ctrlscales: vec![CtrlScale { layer: 12, ctrl: 3, pass_mask: 0x04, kappa: 0.85 }],
            lowranks: vec![LowRank { layer: 14, pass_mask: 0x04, target: BiasTarget::PostFfn, gate_id: NO_GATE, r: 2, a: vec![0.002; 2 * QUALIA_E], b: vec![0.002; 2 * QUALIA_E] }],
            logits: vec![LogitBias { tok: 100, delta: 0.5 }, LogitBias { tok: 101, delta: -0.5 }],
            meta: r#"{"name":"e2e-v2-all-levers"}"#.into(),
        };
        qv2.save(&v2_path).expect("save v2 levers cartridge");
        eng.apply_qualia(v2_path.to_str().unwrap());
        let _ = std::fs::remove_file(&v2_path);

        let p_v2 = tk.encode(
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Say hello.<|end_message|>",
            true,
        );
        // 1) Collect 4 GPU reference steps with all QUALIA02 v2 levers active
        let (feed_v2, ref_v2) = {
            eng.reset_stream(0);
            let mut s = Session::new(&eng, &tk);
            let mut tok = s.prefill(&p_v2);
            let mut pos = p_v2.len();
            let mut feed = vec![tok];
            let mut lgs = Vec::new();
            for _ in 0..4 {
                eng.set_tokens_on(0, pos, &[tok]);
                eng.step(pos, true, true).waitUntilCompleted();
                lgs.push(eng.logits().to_vec());
                tok = eng.token_at_on(0, pos + 1);
                feed.push(tok);
                pos += 1;
            }
            eng.reset_stream(0);
            (feed, lgs)
        };
        // 2) Prefill -> demote to CPU -> run 4 CPU steps -> compare KLD
        let mut s = Session::new(&eng, &tk);
        let _ = s.prefill(&p_v2);
        let mut cpu_st = eng.demote_stream_to_cpu(0, feed_v2[0]);
        let cpu_m = Arc::new(CpuModel::from_engine(&eng).expect("CpuModel with all QUALIA02 v2 levers"));
        let mut cpu_dec = CpuDecoder::new(cpu_m, 6);
        let mut sum_kld = 0.0f64;
        for i in 0..4 {
            let (_c_tok, c_log) = cpu_dec.step(&mut cpu_st, feed_v2[i], eng.loop_cd.get(), eng.loop_cd_pass.get());
            let (kl, _, _) = kld(&ref_v2[i], c_log, eng.softcap);
            sum_kld += kl;
        }
        let mean_v2_kld = sum_kld / 4.0;
        eprintln!("[prod_stack] QUALIA02 all-levers GPU<->CPU parity: mean KLD={mean_v2_kld:.6}");
        assert!(mean_v2_kld < 0.02, "QUALIA02 all-levers CPU KLD too high: {mean_v2_kld}");
        eng.reset_stream(0);
    }

    // 4. Zero page leaks after PagedBatchEngine drop!
    let (end_swa, end_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };
    assert_eq!(end_swa, init_swa, "SWA page leak: {end_swa} != {init_swa}");
    assert_eq!(end_full, init_full, "Full page leak: {end_full} != {init_full}");
}

/// Verify host-tiered `INK_CPU_MOE` expert offload composes cleanly with `B=2` batched decode,
/// Zero-Shadow Dual-Row Loop-CD Tail, `--kivi72`, `--sparse-topk`, `--qualia`, and DSpark verify!
#[test]
#[ignore]
fn production_cpu_moe_swarm_e2e() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    std::env::set_var("INK_PAGED_KV", "1");
    std::env::set_var("INK_CPU_MOE", "2");
    let max_ctx = 2048usize;
    let extra_reserve_bytes = inkling::dspark::dspark_vram_reserve(max_ctx, 2);
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx,
            full_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            swa_fmt: Some(inkling::kivi::KvFmt::Kivi72),
            sparse: SparseCfg { top_k: 4, prefetch_k: 0, sink_pages: 2, recent_pages: 2 },
            streams: 2,
            page_budget: Some(PageBudget::from_env()),
            extra_reserve_bytes,
            ..Default::default()
        },
    );
    std::env::remove_var("INK_CPU_MOE");
    eng.apply_qualia(&qualia_path());
    eng.attach_dspark(&dspark_path(), 3);
    let tk = Tokenizer::load(&eng.g);

    // 1. Plain B=2 batched decode (exercises `layer_batch` + `moe_cpu_batch` + Dual-Row Loop-CD Tail)
    let p0 = tk.encode("<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|><|message_user|><|content_text|>What is 6*7?<|end_message|>", true);
    let p1 = tk.encode("<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|><|message_user|><|content_text|>What is 8*9?<|end_message|>", true);
    let mut s0 = Session::with_stream(&eng, &tk, 0);
    let mut s1 = Session::with_stream(&eng, &tk, 1);
    let t0 = s0.prefill(&p0);
    let t1 = s1.prefill(&p1);
    eng.set_tokens_on(0, p0.len(), &[t0]);
    eng.set_tokens_on(1, p1.len(), &[t1]);
    eng.step_batch_seqs(&[(0, p0.len()), (1, p1.len())], true, None).waitUntilCompleted();
    let lg0 = eng.batch_logits(0);
    let lg1 = eng.batch_logits(1);
    assert!(lg0.iter().all(|v| v.is_finite()), "cpu_moe B=2 stream 0 logits must be finite");
    assert!(lg1.iter().all(|v| v.is_finite()), "cpu_moe B=2 stream 1 logits must be finite");
    eng.reset_stream(0);
    eng.reset_stream(1);

    // 2. Full B=2 PagedBatchEngine with DSpark + sparse + qualia + loop-cd + host-tiered cpu_moe!
    let mut srv = PagedBatchEngine::new(&eng, 2)
        .with_prefix_sharing(true)
        .with_chunk_reuse(true);
    let id0 = srv.admit(ServeReq { prompt: p0, max_new: 16, sample: BatchSample::greedy(), seed: 1, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
    let id1 = srv.admit(ServeReq { prompt: p1, max_new: 16, sample: BatchSample::greedy(), seed: 2, eos: Some(tk.eos),
                contexts: Vec::new(),
                }).unwrap();
    let out = srv.run();
    assert_eq!(out.len(), 2);
    assert!(out.iter().any(|o| o.id == id0 && !o.tokens.is_empty()));
    assert!(out.iter().any(|o| o.id == id1 && !o.tokens.is_empty()));
    let st = srv.stats();
    eprintln!(
        "[prod_cpu_moe] INK_CPU_MOE=2 + kivi72 + sparse + qualia + loopcd + DSpark B=2 PASS: peak_B={}, verify_rounds={}, acc={}/{}",
        st.peak_batch, st.spec.verify_rounds, st.spec.draft_accepted, st.spec.draft_proposed
    );
    assert!(st.spec.verify_rounds >= 1, "cpu_moe B=2 swarm must run speculative verify rounds");
}
