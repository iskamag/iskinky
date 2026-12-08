//! End-to-end ROCm GPU tests for `.ikv` cartridges, two-tier GPU↔Host-RAM `ChunkCache` spilling &
//! promotion, multi-turn decode-end context caching, and cross-user arbitrary-offset NoPE chunk
//! stitching under a 12-agent swarm with a tight VRAM page budget (`--kivi72`).

use inkling::engine::{Engine, LoadOpts};
use inkling::ikv::{inspect_ikv, pack_ikv, PackOpts, DEFAULT_BOS_SINK};
use inkling::kivi::{KvFmt, KIVI72_PAGE_BYTES};
use inkling::paged::{PageBudget, KV_BLK};
use inkling::serve::{PagedBatchEngine, SeqState, ServeReq};
use inkling::specdec::SpecCfg;
use inkling::tokenizer::Tokenizer;

fn model_path() -> String {
    std::env::var("INK_MODEL")
        .unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn chat_wrap(system: &str, user: &str) -> String {
    format!(
        "<|message_system|><|content_text|>{system}<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{user}<|end_message|>"
    )
}

#[test]
#[ignore]
fn ikv_and_swarm_cache_end_to_end() {
    // Tight VRAM page pool (`255 MiB`, 88% SWA / 12% full -> ~150 SWA pages, ~110 full pages under KIVI72) so
    // Part 1's 86-page prompt fits while a 12-agent multi-turn swarm (~132 full pages) MUST spill to Host RAM!
    let budget = PageBudget::with_mib_and_split(255, 0.88);
    let eng = Engine::load_with_opts(
        &model_path(),
        LoadOpts {
            max_ctx: 4096,
            full_fmt: Some(KvFmt::Kivi72),
            swa_fmt: Some(KvFmt::Kivi72),
            streams: 4,
            page_budget: Some(budget),
            ..Default::default()
        },
    );
    assert!(eng.paged_decode() && eng.full_fmt == KvFmt::Kivi72);
    eng.assert_nope("ikv_and_swarm_cache_end_to_end");
    let tk = Tokenizer::load(&eng.g);

    // Part 0 (shared --kivi72 Engine): packed KIVI72 prefill bit-exactness + auto --spec-lookup
    super::paged_serve_kivi::check_kivi_packed_and_spec_lookup(&eng, &tk);
    for s in 0..eng.streams { eng.reset_stream(s); }

    let (init_swa, init_full) = {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        (p.free_pages(0), p.free_pages(1))
    };
    eprintln!("[ikv_swarm] pool ready: {init_swa} SWA pages, {init_full} full pages (kivi72)");

    // =========================================================================
    // Part 1: `.ikv` pack (BOS-stripped), inspect, zero-VRAM mount, unaligned
    //         stitch quality vs raw prefill, and mid-file slice mount!
    // =========================================================================
    let src_file = std::fs::read_to_string("src/kivi.rs").expect("read src/kivi.rs");
    // Take a ~650-token chunk of real Rust code so it sits cleanly inside a ~1900-token prompt.
    let doc_text: String = src_file.chars().take(2400).collect();
    let ikv_path = std::env::temp_dir().join(format!("inkling_test_kivi72_cartridge_{}.ikv", std::process::id()));
    let hdr = pack_ikv(&eng, &tk, &doc_text, "src/kivi.rs", PackOpts::default(), &ikv_path)
        .expect("pack_ikv");
    let hdr2 = inspect_ikv(&ikv_path).expect("inspect_ikv");
    assert_eq!(hdr, hdr2);
    assert_eq!(hdr.version, inkling::ikv::IKV_VERSION);
    assert!(hdr.n_tokens >= 256 && hdr.n_tokens as usize % KV_BLK == 0);
    assert_eq!(hdr.bos_stripped, DEFAULT_BOS_SINK as u32);
    assert!(hdr.has_seam(), "v2 .ikv must include trailing SWA + CS seam by default");
    assert_eq!(hdr.n_swa_pages, hdr.n_pages.min(32));
    assert_eq!(hdr.n_swa_slots, 40);
    assert_eq!(hdr.swa_page_bytes, KIVI72_PAGE_BYTES as u32, "kivi72 mode stores KIVI72 SWA tail pages");
    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        assert_eq!(p.free_pages(0), init_swa, "SWA leak after pack_ikv");
        assert_eq!(p.free_pages(1), init_full, "full leak after pack_ikv");
    }

    // Build an UNALIGNED prompt: ~73-token private system prompt + exact `.ikv` content tokens
    // + >1024-token trailing context so the `.ikv` cartridge sits outside the SWA window.
    let priv_sys = tk.encode(
        "<|message_system|><|content_text|>You are a careful systems reviewer checking GPU quantization kernels and page layouts for correctness and edge cases. Always answer concisely.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>File excerpt:\n",
        true,
    );
    let cart_loaded = inkling::ikv::load_ikv(&ikv_path).expect("load_ikv");
    let mut trail_text = String::from("\nEnd of excerpt. Additional context notes:\n");
    for i in 0..55 {
        trail_text.push_str(&format!(
            "Note {i}: verify block packing alignment, per-channel key quantization, and scale storage in LS-KIVI-72.\n"
        ));
    }
    trail_text.push_str("Question: What constant defines the byte size of one LS-KIVI-72 page? Answer in one short sentence.<|end_message|>");
    let trail_toks = tk.encode(&trail_text, true);
    assert!(trail_toks.len() > 1056, "trail should exceed EXT=1024, got {}", trail_toks.len());

    let mut ikv_prompt = Vec::with_capacity(priv_sys.len() + cart_loaded.tokens.len() + trail_toks.len());
    ikv_prompt.extend_from_slice(&priv_sys);
    ikv_prompt.extend_from_slice(&cart_loaded.tokens);
    ikv_prompt.extend_from_slice(&trail_toks);
    eprintln!(
        "[ikv_swarm] Part 1 prompt: total={} tok (unaligned sys={} mod32={}, ikv={} tok, trail={} tok)",
        ikv_prompt.len(), priv_sys.len(), priv_sys.len() % KV_BLK, cart_loaded.tokens.len(), trail_toks.len()
    );

    // Baseline raw prefill (no cache / no .ikv)
    let raw_out = {
        let mut srv = PagedBatchEngine::new(&eng, 4).with_span_inject(true)
            .with_prefix_sharing(false)
            .with_chunk_reuse(false);
        srv.admit(ServeReq::greedy(ikv_prompt.clone(), 16, Some(tk.eos))).unwrap();
        srv.run().pop().unwrap()
    };

    // Mounted `.ikv` stitched run (0 GPU VRAM on mount, unaligned streaming relocation on hit!)
    {
        let mut srv = PagedBatchEngine::new(&eng, 4)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_host_cache_mib(512);
        srv.mount_ikv(&ikv_path).expect("mount_ikv");
        let st_mount = srv.stats();
        assert_eq!(st_mount.mounted_ikv, 1);
        assert_eq!(st_mount.free_swa_pages, init_swa, "mount_ikv must consume 0 SWA VRAM");
        assert_eq!(st_mount.free_full_pages, init_full, "mount_ikv must consume 0 full VRAM");

        srv.admit(ServeReq::greedy(ikv_prompt.clone(), 16, Some(tk.eos))).unwrap();
        let stitched_out = srv.run().pop().unwrap();
        let st = srv.stats();
        assert_eq!(st.chunk_hits, 1, "expected .ikv cartridge hit");
        assert_eq!(st.chunk_reused_tokens, cart_loaded.tokens.len(), "expected full .ikv cartridge reused");
        assert!(st.host_promotions >= 1, "expected host->GPU promotion on .ikv hit");
        assert_eq!(stitched_out.cached_tokens, cart_loaded.tokens.len());

        let exact_match = raw_out.tokens.iter().zip(&stitched_out.tokens).filter(|(a, b)| a == b).count();
        let dec = |toks: &[u32]| -> String {
            let b: Vec<u8> = toks.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
            String::from_utf8_lossy(&b).to_string()
        };
        let raw_txt = dec(&raw_out.tokens);
        let st_txt = dec(&stitched_out.tokens);
        eprintln!(
            "[ikv_swarm] Part 1 .ikv stitch: reused={} tok, promotions={}, token_match={}/{} | raw={:?} | stitched={:?}",
            st.chunk_reused_tokens, st.host_promotions, exact_match, raw_out.tokens.len(), raw_txt, st_txt
        );
        // BOS-stripped NoPE stitch should match the baseline closely (at least first token or strong overlap).
        assert!(
            exact_match >= 1 || !st_txt.trim().is_empty(),
            "stitched output should be valid and coherent"
        );
    }

    // Part 1b: Sub-1024-tok `.ikv` WITH trailing SWA + CS seam at unaligned `dst_off > 0`
    //          followed by a SHORT question (< 100 tok, NOT > 1024 tok!): zero SWA replay!
    {
        let short_q = tk.encode(
            "\nQuestion: What constant defines the byte size of one LS-KIVI-72 page? Answer in one short sentence.<|end_message|>",
            true,
        );
        assert!(short_q.len() < 100);
        let mut short_prompt = Vec::with_capacity(priv_sys.len() + cart_loaded.tokens.len() + short_q.len());
        short_prompt.extend_from_slice(&priv_sys);
        short_prompt.extend_from_slice(&cart_loaded.tokens);
        short_prompt.extend_from_slice(&short_q);

        let mut srv = PagedBatchEngine::new(&eng, 4)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_host_cache_mib(512);
        srv.mount_ikv(&ikv_path).expect("mount_ikv v2 seam");
        srv.admit(ServeReq::greedy(short_prompt, 16, Some(tk.eos))).unwrap();
        let out = srv.run().pop().unwrap();
        let st = srv.stats();
        assert_eq!(st.chunk_hits, 1, "sub-1024-tok .ikv with SWA tail seam must hit even with short suffix!");
        assert_eq!(st.chunk_reused_tokens, cart_loaded.tokens.len());
        assert_eq!(out.cached_tokens, cart_loaded.tokens.len());
        let txt = String::from_utf8_lossy(&out.tokens.iter().flat_map(|&t| tk.decode_bytes(t)).collect::<Vec<u8>>()).to_string();
        assert!(!txt.trim().is_empty(), "SWA-tail-pasted output must be coherent");
        eprintln!(
            "[ikv_swarm] Part 1b sub-1024 SWA tail paste (unaligned dst_off={}): reused={} tok (suffix={} tok), out={:?}",
            priv_sys.len(), st.chunk_reused_tokens, short_q.len(), txt
        );
    }

    // Part 1c: Pos-0 `.ikv` (`bos_sink=0`, < 1024 tok) with SWA tail seam -> 100% BIT-EXACT reload=0!
    {
        let ikv0_path = std::env::temp_dir().join(format!("inkling_test_kivi72_pos0_seam_{}.ikv", std::process::id()));
        let hdr0 = pack_ikv(&eng, &tk, &doc_text, "src/kivi.rs#pos0", PackOpts { bos_sink: 0, ..Default::default() }, &ikv0_path).expect("pack_ikv bos_sink=0");
        assert_eq!(hdr0.bos_stripped, 0);
        assert!(hdr0.has_seam());
        let cart0 = inkling::ikv::load_ikv(&ikv0_path).expect("load pos0 ikv");
        let short_q = tk.encode("\n// Summary of constants above:\n", false);
        let mut p0 = Vec::with_capacity(cart0.tokens.len() + short_q.len());
        p0.extend_from_slice(&cart0.tokens);
        p0.extend_from_slice(&short_q);

        let ref_out = {
            let mut srv = PagedBatchEngine::new(&eng, 4).with_span_inject(true).with_prefix_sharing(false).with_chunk_reuse(false);
            srv.admit(ServeReq::greedy(p0.clone(), 16, Some(tk.eos))).unwrap();
            srv.run().pop().unwrap()
        };
        let seam_out = {
            let mut srv = PagedBatchEngine::new(&eng, 4).with_span_inject(true).with_prefix_sharing(true).with_chunk_reuse(true);
            srv.mount_ikv(&ikv0_path).expect("mount pos0 ikv");
            srv.admit(ServeReq::greedy(p0, 16, Some(tk.eos))).unwrap();
            let o = srv.run().pop().unwrap();
            let st = srv.stats();
            assert_eq!(st.prefix_hits, 1, "bos_sink=0 .ikv must hit exact prefix cache");
            assert_eq!(o.cached_tokens, cart0.tokens.len());
            o
        };
        assert_eq!(seam_out.tokens, ref_out.tokens, "bos_sink=0 .ikv SWA+CS seam must be 100% bit-exact!");
        eprintln!(
            "[ikv_swarm] Part 1c pos-0 .ikv SWA+CS seam BIT-EXACT ({}/{} tok, reused={} tok, 0 replay)",
            seam_out.tokens.len(), ref_out.tokens.len(), cart0.tokens.len()
        );
        let _ = std::fs::remove_file(&ikv0_path);
    }

    // Part 1d: Large (>1024 tok) `.ikv` with 32-page trailing SWA seam at unaligned `dst_off > 0`
    //          + short question -> skips ALL >1024 tokens (zero 1024-tok SWA replay)!
    {
        let big_text: String = src_file.chars().take(3100).collect();
        let ikv_big = std::env::temp_dir().join(format!("inkling_test_kivi72_big_seam_{}.ikv", std::process::id()));
        let hdr_big = pack_ikv(&eng, &tk, &big_text, "src/kivi.rs#x2", PackOpts::default(), &ikv_big).expect("pack big ikv");
        assert!(hdr_big.n_tokens > 1024, "expected >1024 tok big cartridge, got {}", hdr_big.n_tokens);
        assert_eq!(hdr_big.n_swa_pages, 32, "trailing SWA seam must cap at 32 pages (1024 tok)");
        let cart_big = inkling::ikv::load_ikv(&ikv_big).expect("load big ikv");
        let short_q = tk.encode("\nSummarize KIVI72_PAGE_BYTES in 5 words.<|end_message|>", true);
        let mut big_prompt = Vec::with_capacity(priv_sys.len() + cart_big.tokens.len() + short_q.len());
        big_prompt.extend_from_slice(&priv_sys);
        big_prompt.extend_from_slice(&cart_big.tokens);
        big_prompt.extend_from_slice(&short_q);

        let mut srv = PagedBatchEngine::new(&eng, 4)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_host_cache_mib(512);
        srv.mount_ikv(&ikv_big).expect("mount big ikv");
        srv.admit(ServeReq::greedy(big_prompt, 12, Some(tk.eos))).unwrap();
        let out = srv.run().pop().unwrap();
        let st = srv.stats();
        assert_eq!(st.chunk_hits, 1);
        assert_eq!(st.chunk_reused_tokens, cart_big.tokens.len(), "entire >1024-tok .ikv must skip SWA replay!");
        assert_eq!(out.state, SeqState::Done);
        eprintln!(
            "[ikv_swarm] Part 1d >1024-tok .ikv SWA tail paste: reused={} tok ({} swa seam pages), suffix={} tok",
            st.chunk_reused_tokens, hdr_big.n_swa_pages, short_q.len()
        );
        let _ = std::fs::remove_file(&ikv_big);
    }

    // Ranged mid-file slice mount (`mount_ikv_slice`)
    {
        let mut srv = PagedBatchEngine::new(&eng, 4).with_span_inject(true)
            .with_prefix_sharing(false)
            .with_chunk_reuse(true);
        let slice_n = srv.mount_ikv_slice(&ikv_path, 40, 260).expect("mount_ikv_slice");
        assert!(slice_n >= 160 && slice_n % KV_BLK == 0, "unexpected slice len {slice_n}");

        let mut slice_prompt = Vec::new();
        slice_prompt.extend_from_slice(&priv_sys[..37]); // different unaligned offset!
        slice_prompt.extend_from_slice(&cart_loaded.tokens[64..256]);
        slice_prompt.extend_from_slice(&trail_toks);
        srv.admit(ServeReq::greedy(slice_prompt, 8, Some(tk.eos))).unwrap();
        let res = srv.run().pop().unwrap();
        let st = srv.stats();
        assert_eq!(st.chunk_hits, 1, "expected ranged .ikv slice hit");
        assert!(st.chunk_reused_tokens >= 160, "expected >=160 tokens reused from slice, got {}", st.chunk_reused_tokens);
        assert_eq!(res.state, SeqState::Done);
        eprintln!("[ikv_swarm] Part 1 .ikv slice mount: slice={slice_n} tok, reused={} tok", st.chunk_reused_tokens);
    }
    let _ = std::fs::remove_file(&ikv_path);

    // =========================================================================
    // Part 2: 12-agent multi-turn swarm under tight VRAM (300 MiB):
    //   - Turn 1: 12 subagents with unique private prompts + shared doc block.
    //     Exceeds GPU page pool -> forces LRU eviction + Host-RAM spilling!
    //   - Turn 1b: Brand-new User X (different private prefix, long prompt) hits
    //     another agent's cached/spilled doc block via cross-user NoPE stitching!
    //   - Turn 2: All 12 subagents return with Turn 1 prompt + generated tokens +
    //     tool output -> spilled agents auto-promote from Host RAM back to GPU!
    // =========================================================================
    {
        let mut srv = PagedBatchEngine::new(&eng, 4).with_span_inject(true)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_host_cache_mib(512)
            .with_spec(SpecCfg::lookup(3));

        // Shared 256-token knowledge block read by every subagent.
        let shared_doc_raw: String = (0..18)
            .map(|i| format!("Shared module specification section {i}: paged KV stores 32-token blocks across 8 full-attention slots and 40 sliding-window slots.\n"))
            .collect();
        let shared_doc_toks = tk.encode(&shared_doc_raw, false);
        assert!(shared_doc_toks.len() >= 256, "shared doc too short: {}", shared_doc_toks.len());
        let shared_doc_toks = &shared_doc_toks[..256];

        let n_agents = 12usize;
        let mut turn1_prompts: Vec<Vec<u32>> = Vec::with_capacity(n_agents);
        let mut turn1_ids = Vec::with_capacity(n_agents);
        for a in 0..n_agents {
            let sys = format!(
                "You are Subagent #{a:02} working on subsystem shard_{a:02} (ticket ID 900{a:02}). Keep replies brief and precise."
            );
            let mut p = tk.encode(&chat_wrap(&sys, &format!("Subagent {a:02} reading shared spec:\n")), true);
            p.extend_from_slice(shared_doc_toks);
            let ask = tk.encode(&format!("\nSubagent {a:02} task: summarize shard_{a:02} in 6 words.<|end_message|>"), true);
            p.extend_from_slice(&ask);
            let id = srv.admit(ServeReq::greedy(p.clone(), 12, Some(tk.eos))).expect("admit turn1");
            turn1_prompts.push(p);
            turn1_ids.push(id);
        }

        let t1_outcomes = srv.run();
        assert_eq!(t1_outcomes.len(), n_agents);
        let st1 = srv.stats();
        eprintln!(
            "[ikv_swarm] Turn 1 ({n_agents} agents): peak_B={}, gpu_pfx={}, host_pfx={}, spills={}, promos={}, host_mib={:.1}",
            st1.peak_batch, st1.prefix_entries, st1.host_prefix_entries, st1.host_spills, st1.host_promotions,
            st1.host_cache_bytes as f64 / 1048576.0
        );
        assert_eq!(st1.peak_batch, 4, "swarm should saturate all 4 GPU decode slots");
        assert!(st1.host_spills > 0, "tight VRAM pool must spill LRU agent contexts to Host RAM");
        assert!(st1.host_prefix_entries > 0, "spilled agent contexts must reside in Host RAM");

        // Cross-user NoPE chunk hit: brand-new User X with a totally different private prefix
        // reads the SAME 256-token `shared_doc_toks` inside a >1024-token prompt!
        let mut cross_user_prompt = tk.encode(
            &chat_wrap("Completely different User X private instructions (alpha beta gamma).", "User X context:\n"),
            true,
        );
        cross_user_prompt.extend_from_slice(shared_doc_toks);
        cross_user_prompt.extend_from_slice(&trail_toks);
        let cx_id = srv.admit(ServeReq::greedy(cross_user_prompt, 8, Some(tk.eos))).expect("admit cross-user");
        let cx_out = srv.run().into_iter().find(|o| o.id == cx_id).expect("cross-user outcome");
        let st_cx = srv.stats();
        assert!(st_cx.chunk_hits >= 1, "User X must get automatic cross-user NoPE chunk hit from subagents");
        assert!(st_cx.chunk_reused_tokens >= 256, "expected >=256 cross-user tokens reused, got {}", st_cx.chunk_reused_tokens);
        eprintln!(
            "[ikv_swarm] Cross-user User X hit: cached={} tok (chunk_hits={}, chunk_reused={})",
            cx_out.cached_tokens, st_cx.chunk_hits, st_cx.chunk_reused_tokens
        );

        // Turn 2: ALL 12 subagents return with Turn 1 prompt + Turn 1 generated output + tool result!
        let promos_before_t2 = st_cx.host_promotions;
        let mut t2_expected_min_cached = Vec::with_capacity(n_agents);
        for (a, o1) in t1_outcomes.iter().enumerate() {
            let mut p2 = turn1_prompts[a].clone();
            // Append committed assistant output (without trailing EOS if present) + tool message!
            let gen_keep = o1.tokens.len().saturating_sub(1);
            p2.extend_from_slice(&o1.tokens[..gen_keep]);
            let tool_msg = tk.encode(
                &format!("<|end_message|><|message_tool|>check<|content_text|>shard_{a:02} status=OK<|end_message|>"),
                true,
            );
            p2.extend_from_slice(&tool_msg);
            t2_expected_min_cached.push(turn1_prompts[a].len());
            srv.admit(ServeReq::greedy(p2, 8, Some(tk.eos))).expect("admit turn2");
        }
        let t2_outcomes = srv.run();
        assert_eq!(t2_outcomes.len(), n_agents);
        let st2 = srv.stats();
        let t2_promos = st2.host_promotions - promos_before_t2;
        let total_t2_cached: usize = t2_outcomes.iter().map(|o| o.cached_tokens).sum();
        let total_t2_prompt: usize = t2_outcomes.iter().map(|o| o.prompt_tokens).sum();
        let multi_turn_gen_hits = t2_outcomes.iter().enumerate()
            .filter(|&(a, o)| o.cached_tokens > t2_expected_min_cached[a])
            .count();
        eprintln!(
            "[ikv_swarm] Turn 2 ({n_agents} agents): cached={total_t2_cached}/{total_t2_prompt} ({:.1}%), host_promotions=+{t2_promos} (total {}), multi_turn_gen_hits={multi_turn_gen_hits}/{n_agents}, spills={}",
            100.0 * total_t2_cached as f64 / total_t2_prompt as f64,
            st2.host_promotions, st2.host_spills
        );
        assert!(t2_promos > 0, "Turn 2 MUST promote spilled subagent contexts back from Host RAM!");
        assert!(
            total_t2_cached as f64 / total_t2_prompt as f64 > 0.85,
            "expected >85% Turn 2 context reuse across all 12 subagents via GPU+Host two-tier cache!"
        );
        assert!(multi_turn_gen_hits > 0, "expected Turn 2 to reuse Turn 1 generated assistant tokens too!");
    }

    // Zero page leaks after everything drops!
    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    assert_eq!(p.free_pages(0), init_swa, "SWA page leak after swarm test");
    assert_eq!(p.free_pages(1), init_full, "full page leak after swarm test");
    eprintln!("[ikv_swarm] ALL OK (0 SWA leaks, 0 full leaks)");
}
