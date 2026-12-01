//! End-to-end GPU integration test for Vision (`inkling2v`) + Paging (`--kv4`) + Host-RAM Spill/Promotion
//! + SCR (`apply_scr_with_keys` / `k_kv4_reloc_rows`) + `--spec-loop` (`l2t`).
//!
//! Run: `flock /tmp/inkling-gpu.lock env INK_VRAM_RESERVE=536870912 INK_CHUNK=64 cargo test --release --test vision_scr_paged -- --ignored --nocapture`

use inkling::engine::{Engine, LoadOpts, KV_DISK};
use inkling::paged::PageBudget;
use inkling::sampler::Sampler;
use inkling::scr::{apply_scr_with_keys, ScrConfig, Span};
use inkling::serve::{PagedBatchEngine, ServeReq};
use inkling::session::Session;
use inkling::specdec::{SpecCfg, SpecLoopMode};
use inkling::tokenizer::Tokenizer;
use inkling::vision::{build_vision_cache_keys, EncodedImage, RgbImage, VisionEncoder};
use std::time::Instant;

fn model() -> String {
    std::env::var("INK_MODEL")
        .unwrap_or_else(|_| "/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf".into())
}

fn mmproj() -> String {
    std::env::var("INK_MMPROJ")
        .unwrap_or_else(|_| "/models/mmproj-Inkling-2-Mini-F16.gguf".into())
}

/// Image A (360x360 -> 81 merged vision tokens, spans 3 KV pages): bright red circle on solid blue background.
fn make_image_red_circle_on_blue(w: usize, h: usize) -> RgbImage {
    let mut rgb = vec![0u8; w * h * 3];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let r2 = (w.min(h) as f32 * 0.32).powi(2);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let off = (y * w + x) * 3;
            if dx * dx + dy * dy <= r2 {
                rgb[off] = 240;
                rgb[off + 1] = 25;
                rgb[off + 2] = 25;
            } else {
                rgb[off] = 20;
                rgb[off + 1] = 70;
                rgb[off + 2] = 235;
            }
        }
    }
    RgbImage { width: w, height: h, rgb }
}

/// Image B (IDENTICAL 360x360 dimensions -> 81 merged vision tokens): bright green horizontal stripes on black background.
fn make_image_green_stripes_on_black(w: usize, h: usize) -> RgbImage {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let stripe = (y / 30) % 2 == 0;
        for x in 0..w {
            let off = (y * w + x) * 3;
            if stripe {
                rgb[off] = 25;
                rgb[off + 1] = 235;
                rgb[off + 2] = 45;
            } else {
                rgb[off] = 10;
                rgb[off + 1] = 10;
                rgb[off + 2] = 10;
            }
        }
    }
    RgbImage { width: w, height: h, rgb }
}

/// Build `(real_tokens, embd_overrides, img_start_pos)` for an Inkling-2-Mini chat prompt with one embedded image.
fn build_chat_image_prompt(
    tk: &Tokenizer,
    sys_extra: &str,
    enc: &EncodedImage,
    question: &str,
) -> (Vec<u32>, Vec<(usize, Vec<f32>)>, usize) {
    let placeholder_tok = tk.encode("<|unused_200054|>", true).first().copied().unwrap_or(0);
    let prefix = format!(
        "<|message_system|><|content_text|>You are a concise visual assistant. {sys_extra}<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: none<|end_message|>\
         <|message_user|><|content_text|>"
    );
    let suffix = format!(
        "\n{question}<|end_message|><|message_model|><|content_thinking|><|end_message|><|content_text|>"
    );
    let mut toks = tk.encode(&prefix, true);
    let img_pos = toks.len();
    toks.resize(img_pos + enc.n_tokens, placeholder_tok);
    let mut overrides = Vec::with_capacity(enc.n_tokens);
    for i in 0..enc.n_tokens {
        overrides.push((
            img_pos + i,
            enc.embds[i * enc.proj_dim..(i + 1) * enc.proj_dim].to_vec(),
        ));
    }
    toks.extend(tk.encode(&suffix, true));
    (toks, overrides, img_pos)
}

fn decode_text(tk: &Tokenizer, toks: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &t in toks {
        if !tk.is_special(t) {
            bytes.extend_from_slice(&tk.decode_bytes(t));
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn greedy_from_first(eng: &Engine, tk: &Tokenizer, seq: usize, start_pos: usize, first: u32, max_new: usize) -> String {
    let mut out = vec![first];
    let mut cur = first;
    let mut pos = start_pos;
    for _ in 1..max_new {
        if cur == tk.eos {
            break;
        }
        eng.set_tokens_on(seq, pos, &[cur]);
        eng.step_on(seq, pos, true, true).waitUntilCompleted();
        pos += 1;
        cur = eng.token_at_on(seq, pos);
        out.push(cur);
    }
    decode_text(tk, &out)
}

#[test]
#[ignore]
fn vision_paging_host_spill_scr_and_spec_loop_e2e() {
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    // Force chunk size 64 so an 81-token (360x360) image crosses BOTH KV page (32) AND prefill chunk (64) boundaries!
    std::env::set_var("INK_CHUNK", "64");
    std::env::set_var("INK_PAGED_KV", "1");

    // 0. Load Host-RAM CPU VisionEncoder (`0 MiB` VRAM) and verify LRU cache hit speed + bit-exactness.
    let vis = VisionEncoder::load(&mmproj()).expect("load mmproj");
    let img_a_rgb = make_image_red_circle_on_blue(360, 360);
    let img_b_rgb = make_image_green_stripes_on_black(360, 360);

    let enc_a = vis.encode_cached(&img_a_rgb);
    assert_eq!(enc_a.n_tokens, 81, "360x360 must produce 9x9=81 merged vision tokens (3 pages, 2 chunks)");
    let t_lru = Instant::now();
    let enc_a_hit = vis.encode_cached(&img_a_rgb);
    let lru_ms = t_lru.elapsed().as_secs_f64() * 1e3;
    assert_eq!(enc_a.hash, enc_a_hit.hash);
    assert!(lru_ms < 25.0, "LRU vision cache hit should be instant, took {lru_ms:.2} ms");
    let enc_b = vis.encode_cached(&img_b_rgb);
    assert_eq!(enc_b.n_tokens, enc_a.n_tokens, "Image A and Image B must have identical token count");
    assert_ne!(enc_a.hash, enc_b.hash, "Image A and Image B must have distinct content hashes");
    eprintln!(
        "[vision-test 0] LRU cache hit in {lru_ms:.3} ms | enc_a={} tok (hash={:#x}) | enc_b={} tok (hash={:#x})",
        enc_a.n_tokens, enc_a.hash, enc_b.n_tokens, enc_b.hash
    );

    // Tight 128 MiB GPU page budget (min 88 MiB = 35 SWA + 2 full pages; leaves ~15 spare SWA pages)
    // so 4 filler prompts genuinely trigger Host-RAM spill + promotion in Test 2!
    let budget = PageBudget { total_mib: Some(128), swa_split: Some(0.82) };
    let eng = Engine::load_with_opts(
        &model(),
        LoadOpts {
            max_ctx: 2048,
            kv8: true,
            kv4: true,
            streams: 2,
            page_budget: Some(budget),
            ..Default::default()
        },
    );
    let tk = Tokenizer::load(&eng.g);

    // -------------------------------------------------------------------------
    // TEST 1: Multi-page cross-chunk (`INK_CHUNK=64`, 81 vision tokens) prefill under --kv4
    // -------------------------------------------------------------------------
    let sys_pad = "Always name the exact colors and shapes you see in one short sentence.";
    let (p_a1, ov_a1, img_pos_a1) = build_chat_image_prompt(&tk, sys_pad, &enc_a, "What shape and colors are in this image?");
    {
        let mut sess = Session::with_stream(&eng, &tk, 0);
        eng.set_embd_overrides(0, &ov_a1);
        let first = sess.prefill(&p_a1);
        let mut smp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut gen = Vec::new();
        sess.generate(first, 32, &mut smp, |t| { gen.push(t); true });
        let txt = decode_text(&tk, &gen);
        let lo = txt.to_ascii_lowercase();
        eprintln!("[vision-test 1] cross-chunk (81 tok / chunk=64) Image A -> {txt:?}");
        assert!(
            lo.contains("red") && (lo.contains("circle") || lo.contains("dot") || lo.contains("disc")) && lo.contains("blue"),
            "Test 1 failed: expected red circle on blue background, got: {txt:?}"
        );
        eng.reset_stream(0);
    }

    // -------------------------------------------------------------------------
    // TEST 2: PagedBatchEngine multi-turn vision prefix cache + Host-RAM spill/promotion + anti-collision
    // -------------------------------------------------------------------------
    {
        let mut sched = PagedBatchEngine::new(&eng, 2)
            .with_prefix_sharing(true)
            .with_chunk_reuse(true)
            .with_host_cache_mib(512);
        let free0 = eng.paged.borrow().as_ref().unwrap().free_pages(1);

        // Turn 1: Image A (populates ChunkCache with content-addressed vision keys)
        let id1 = sched.admit_multimodal(ServeReq::greedy(p_a1.clone(), 24, Some(tk.eos)), None, ov_a1.clone()).unwrap();
        let o1 = sched.run();
        let txt1 = decode_text(&tk, &o1[0].tokens);
        eprintln!("[vision-test 2a] Turn 1 (Image A, cached={}) -> {txt1:?}", o1[0].cached_prefix_tokens);
        assert_eq!(o1[0].id, id1);
        assert!(txt1.to_ascii_lowercase().contains("red") && txt1.to_ascii_lowercase().contains("blue"), "Turn 1 bad answer: {txt1:?}");

        // Turn 2: Follow-up on SAME Image A -> MUST hit GPU ChunkCache THROUGH the 81 image tokens!
        let mut p_a2 = p_a1.clone();
        p_a2.extend_from_slice(&o1[0].tokens);
        p_a2.extend(tk.encode("<|end_message|><|message_user|><|content_text|>Confirm the background color in one word.<|end_message|><|message_model|><|content_thinking|><|end_message|><|content_text|>", true));
        let id2 = sched.admit_multimodal(ServeReq::greedy(p_a2.clone(), 16, Some(tk.eos)), None, ov_a1.clone()).unwrap();
        let o2 = sched.run();
        let txt2 = decode_text(&tk, &o2[0].tokens);
        eprintln!("[vision-test 2b] Turn 2 (Image A GPU cache hit, cached={}/{}) -> {txt2:?}", o2[0].cached_prefix_tokens, p_a1.len());
        assert_eq!(o2[0].id, id2);
        assert!(
            o2[0].cached_prefix_tokens >= p_a1.len(),
            "Turn 2 should cache-hit through Image A (got cached={}, expected >= {})",
            o2[0].cached_prefix_tokens, p_a1.len()
        );
        assert!(txt2.to_ascii_lowercase().contains("blue"), "Turn 2 lost Image A context: {txt2:?}");

        // Force real GPU -> Host-RAM spill by running filler prompts until SWA/Full pool evicts Image A to Host RAM!
        for k in 0..4usize {
            let filler = tk.encode(
                &format!(
                    "<|message_system|><|content_text|>Filler {k}: {}<|end_message|><|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>Say ok.<|end_message|><|message_model|><|content_thinking|><|end_message|><|content_text|>",
                    format!("token_pad_{k} ").repeat(180)
                ),
                true,
            );
            sched.admit(ServeReq::greedy(filler, 4, Some(tk.eos))).unwrap();
            let _ = sched.run();
        }
        let spills_before = sched.stats().host_spills;
        let promos_before = sched.stats().host_promotions;
        eprintln!("[vision-test 2c] after filler pressure: host_spills={spills_before} host_promotions={promos_before}");

        // Turn 3: Follow-up #2 on Image A -> promotes from Host RAM (if spilled) or hits GPU cache!
        let mut p_a3 = p_a1.clone();
        p_a3.extend_from_slice(&o1[0].tokens);
        p_a3.extend(tk.encode("<|end_message|><|message_user|><|content_text|>Confirm the foreground shape and color in two words.<|end_message|><|message_model|><|content_thinking|><|end_message|><|content_text|>", true));
        sched.admit_multimodal(ServeReq::greedy(p_a3, 16, Some(tk.eos)), None, ov_a1.clone()).unwrap();
        let o3 = sched.run();
        let txt3 = decode_text(&tk, &o3[0].tokens);
        let promos_after = sched.stats().host_promotions;
        eprintln!(
            "[vision-test 2c] Turn 3 (Image A post-pressure, cached={}, host_promos {}->{}) -> {txt3:?}",
            o3[0].cached_prefix_tokens, promos_before, promos_after
        );
        assert!(
            o3[0].cached_prefix_tokens >= p_a1.len() && promos_after > promos_before,
            "Turn 3 should promote Image A prefix from Host RAM (got cached={}, promos {}->{})",
            o3[0].cached_prefix_tokens, promos_before, promos_after
        );
        assert!(
            txt3.to_ascii_lowercase().contains("red") || txt3.to_ascii_lowercase().contains("circle"),
            "Turn 3 lost Image A after spill/promotion: {txt3:?}"
        );

        // Turn 4 (ANTI-COLLISION): Image B with IDENTICAL 360x360 pixel dimensions & IDENTICAL prompt template!
        let (p_b1, ov_b1, img_pos_b1) = build_chat_image_prompt(&tk, sys_pad, &enc_b, "What shape and colors are in this image?");
        assert_eq!(p_a1, p_b1, "Raw placeholder token vectors of Image A and Image B MUST be identical to test anti-collision!");
        assert_eq!(img_pos_a1, img_pos_b1);
        sched.admit_multimodal(ServeReq::greedy(p_b1.clone(), 28, Some(tk.eos)), None, ov_b1.clone()).unwrap();
        let o4 = sched.run();
        let txt4 = decode_text(&tk, &o4[0].tokens);
        let lo4 = txt4.to_ascii_lowercase();
        eprintln!(
            "[vision-test 2d] Turn 4 ANTI-COLLISION (Image B same-dim, cached={}/img_end={}) -> {txt4:?}",
            o4[0].cached_prefix_tokens,
            img_pos_b1 + enc_b.n_tokens
        );
        assert!(
            o4[0].cached_prefix_tokens < img_pos_b1 + enc_b.n_tokens,
            "FALSE CACHE COLLISION! Image B matched across Image A's vision tokens (cached={})",
            o4[0].cached_prefix_tokens
        );
        assert!(
            lo4.contains("green") && !lo4.contains("red") && !lo4.contains("blue"),
            "Turn 4 anti-collision failed! Model hallucinated Image A instead of green stripes: {txt4:?}"
        );

        drop(sched);
        let free1 = eng.paged.borrow().as_ref().unwrap().free_pages(1);
        assert_eq!(free0, free1, "GPU full-page leak in PagedBatchEngine vision cache ({free0} vs {free1})");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Vision + SCR (`apply_scr_with_keys`) under `--kv4`
    //   3a: Unaligned prefix edit (+13 tok shift) -> relocates Image A via `k_kv4_reloc_rows` + SWA seam replay
    //   3b: Same-size Image A -> Image B swap under SCR -> MUST NOT reuse Image A's KV pages!
    // -------------------------------------------------------------------------
    {
        let sys_long = format!(
            "Always name the exact colors and shapes you see in one short sentence. {}",
            "Context note alpha beta gamma delta. ".repeat(6)
        );
        let (p_old, ov_old, _) = build_chat_image_prompt(&tk, &sys_long, &enc_a, "What shape and colors are in this image?");
        let keys_old = build_vision_cache_keys(&p_old, &ov_old);

        let mut sess = Session::with_stream(&eng, &tk, 0);
        eng.set_embd_overrides(0, &ov_old);
        let _ = sess.prefill(&p_old);

        // 3a. Shift Image A by an unaligned insertion (+13 tokens in system prompt -> forces k_kv4_reloc_rows!)
        let sys_shifted = format!(
            "Extra shifted prefix words one two three four five six seven eight nine. {sys_long}"
        );
        let (p_shift, ov_shift, img_pos_shift) = build_chat_image_prompt(&tk, &sys_shifted, &enc_a, "What shape and colors are in this image?");
        let keys_shift = build_vision_cache_keys(&p_shift, &ov_shift);
        let shift_delta = p_shift.len() as isize - p_old.len() as isize;
        assert_ne!(shift_delta % 32, 0, "shift must be non-32-aligned to exercise k_kv4_reloc_rows");

        let scr_cfg = ScrConfig::default();
        let st_shift = apply_scr_with_keys(&eng, 0, &keys_old, &keys_shift, &p_shift, &ov_shift, scr_cfg);
        let txt_shift = greedy_from_first(&eng, &tk, 0, p_shift.len(), st_shift.first_token, 28);
        let lo_shift = txt_shift.to_ascii_lowercase();
        eprintln!(
            "[vision-test 3a] SCR unaligned shift ({shift_delta:+} tok): reused={} row_copied={} gpu_reloc={} -> {txt_shift:?}",
            st_shift.plan.reused_tokens, st_shift.reloc.row_copied_tokens, st_shift.used_gpu_row_reloc
        );
        assert!(st_shift.plan.reused_tokens >= 60, "SCR should relocate Image A's KV pages (reused={})", st_shift.plan.reused_tokens);
        assert!(st_shift.reloc.row_copied_tokens > 0, "unaligned shift must exercise row relocation");
        assert!(
            lo_shift.contains("red") && (lo_shift.contains("circle") || lo_shift.contains("dot") || lo_shift.contains("disc")) && lo_shift.contains("blue"),
            "SCR unaligned shift corrupted Image A KV/embeddings: {txt_shift:?}"
        );

        // 3b. Swap Image A -> Image B (IDENTICAL 360x360 dimensions at the exact same offset `img_pos_shift`!)
        let (p_swap, ov_swap, img_pos_swap) = build_chat_image_prompt(&tk, &sys_shifted, &enc_b, "What shape and colors are in this image?");
        assert_eq!(p_shift, p_swap, "raw placeholder tokens must match so only content-addressed keys detect the swap!");
        assert_eq!(img_pos_shift, img_pos_swap);
        let keys_swap = build_vision_cache_keys(&p_swap, &ov_swap);

        let st_swap = apply_scr_with_keys(&eng, 0, &keys_shift, &keys_swap, &p_swap, &ov_swap, scr_cfg);
        // Verify NONE of Image B's token positions [img_pos_swap .. img_pos_swap + 81) were marked Span::Reuse!
        let img_lo = img_pos_swap;
        let img_hi = img_pos_swap + enc_b.n_tokens;
        for sp in &st_swap.plan.spans {
            if let Span::Reuse { new_start, len, .. } = *sp {
                let s_hi = new_start + len;
                assert!(
                    s_hi <= img_lo || new_start >= img_hi,
                    "SCR FALSE REUSE across swapped Image B! span=[{new_start}..{s_hi}) overlaps image=[{img_lo}..{img_hi})"
                );
            }
        }
        let txt_swap = greedy_from_first(&eng, &tk, 0, p_swap.len(), st_swap.first_token, 28);
        let lo_swap = txt_swap.to_ascii_lowercase();
        eprintln!(
            "[vision-test 3b] SCR Image A -> Image B swap: reused={} computed={} -> {txt_swap:?}",
            st_swap.plan.reused_tokens, st_swap.plan.computed_tokens
        );
        assert!(
            lo_swap.contains("green") && !lo_swap.contains("red") && !lo_swap.contains("blue"),
            "SCR image swap failed! Model saw old Image A instead of green stripes: {txt_swap:?}"
        );
        eng.reset_stream(0);
    }

    // -------------------------------------------------------------------------
    // TEST 4: Vision + `--kv4` + Zero-VRAM `--spec-loop` (`l2t`)
    // -------------------------------------------------------------------------
    {
        let free_before = eng.paged.borrow().as_ref().unwrap().free_pages(1);
        let mut sess = Session::with_stream(&eng, &tk, 0);
        eng.set_embd_overrides(0, &ov_a1);
        let first = sess.prefill(&p_a1);
        let mut smp = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
        let mut gen = Vec::new();
        let cfg = SpecCfg::default().with_loop(SpecLoopMode::L2t, 3);
        sess.generate_spec(first, 28, &mut smp, cfg, |t| { gen.push(t); true });
        let txt = decode_text(&tk, &gen);
        let lo = txt.to_ascii_lowercase();
        eprintln!(
            "[vision-test 4] Vision + --kv4 + --spec-loop(l2t): rounds={} acc={}/{} -> {txt:?}",
            sess.spec_stats.verify_rounds, sess.spec_stats.draft_accepted, sess.spec_stats.draft_proposed
        );
        assert!(sess.spec_stats.verify_rounds > 0 && sess.spec_stats.draft_accepted > 0);
        assert!(
            lo.contains("red") && lo.contains("blue"),
            "Vision + --spec-loop(l2t) bad answer: {txt:?}"
        );
        eng.reset_stream(0);
        let free_after = eng.paged.borrow().as_ref().unwrap().free_pages(1);
        assert_eq!(free_before, free_after, "page leak in Vision + --spec-loop");
    }
}
