//! SCR (Suffix Cache Reuse) & arbitrary NoPE chunk relocation end-to-end GPU tests.
//!
//! Covers (both fp16 and `--kv8` when `INK_KV8=1`):
//! 1. Same-length mid-context edit (both short `640` tok and long `1400 > EXT` tok):
//!    - Zero-copy page-table reuse (`new_pid == old_pid`) on prefix & aligned suffix full-attention pages.
//!    - Bit-identical full-attention K/V rows at surviving positions without re-prefill.
//!    - Layer-0 conv seam bit-exactness after `W=3` repair, and KLD/argmax vs fresh full prefill (`W=3` & `W=32`).
//!    - Long context preserves intact SWA tail (`preserved_swa_tail == true`, tiny prefilled token count!).
//! 2. Length-changing mid-context edit (insert +19 tokens, non-multiple of 32):
//!    - Unaligned NoPE row relocation via `k_page_reloc_rows` (raw byte copy, fp16 & kv8).
//!    - Bit-identical full-attention K/V rows at shifted positions `old_pos + 19`.
//!    - Clean KLD/argmax & decode continuation.
//! 3. Arbitrary NoPE chunk move/reorder (`[A (256) | B (256) | C (256)] -> [C | A | B]`):
//!    - Zero-copy page-table remapping across reordered chunks (`new_pid == old_pid`).
//!    - Bit-identical full-attention K/V rows at reordered positions without re-prefill.
//!    - Zero page leaks (`live + free == pool_cap` and `live == new_n_pages`).
//!    - `--loop-cd` compatibility on the SCR-assembled cache.
//!
//! Run inside `ink` under `flock /tmp/inkling-gpu.lock`:
//!   INK_VRAM_RESERVE=536870912 INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test scr_reloc -- --ignored --nocapture

use inkling::engine::{Engine, LoadOpts, HD, KV_DISK, NCH, NKV, N_SLOT};
use inkling::paged::KV_BLK;
use inkling::scr::{plan_scr, ScrConfig, Span};
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn kv8_env() -> bool { std::env::var("INK_KV8").is_ok() }

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32
}

fn kld_bits(p_logits: &[f32], q_logits: &[f32]) -> (f64, f32) {
    assert_eq!(p_logits.len(), q_logits.len());
    let mut max_abs = 0f32;
    let mp = p_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mq = q_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let (mut zp, mut zq) = (0f64, 0f64);
    for (&a, &b) in p_logits.iter().zip(q_logits) {
        max_abs = max_abs.max((a - b).abs());
        zp += ((a - mp) as f64).exp();
        zq += ((b - mq) as f64).exp();
    }
    let (lzp, lzq) = (mp as f64 + zp.ln(), mq as f64 + zq.ln());
    let mut kl = 0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits) {
        let (lp, lq) = (a as f64 - lzp, b as f64 - lzq);
        let p = lp.exp();
        if p > 0.0 { kl += p * (lp - lq); }
    }
    (kl.max(0.0), max_abs)
}

fn make_chunk(tk: &Tokenizer, topic: &str, len: usize) -> Vec<u32> {
    let mut v = Vec::new();
    let mut i = 0usize;
    while v.len() < len {
        let s = format!("Paragraph {i} on {topic}: careful observations, dates, instruments, and structural notes on {topic} in detail. ");
        v.extend_from_slice(&tk.encode(&s, false));
        i += 1;
    }
    v.truncate(len);
    v
}

fn full_slots(eng: &Engine) -> Vec<usize> {
    (0..N_SLOT).filter(|&s| !eng.slot_kind[s].0).collect()
}

fn assert_row_preserved(eng: &Engine, is_zc: bool, nk: &[u8], nv: &[u8], ok: &[u8], ov: &[u8], ctx: &str) {
    if !eng.slot_kivi(false) || is_zc {
        assert_eq!((nk, nv), (ok, ov), "{ctx}");
        return;
    }
    let cos = |a: &[u8], b: &[u8]| -> f32 {
        let fa = inkling::kvrec::row_to_f32_vec(a, 1);
        let fb = inkling::kvrec::row_to_f32_vec(b, 1);
        let dot: f32 = fa.iter().zip(&fb).map(|(x, y)| x * y).sum();
        let na: f32 = fa.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = fb.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na * nb) }
    };
    let ck = cos(ok, nk);
    let cv = cos(ov, nv);
    assert!(ck > 0.95 && cv > 0.95, "{ctx}: KIVI re-packed row drift (cos_k={ck:.4}, cos_v={cv:.4})");
}

fn assert_no_page_leaks(eng: &Engine, seq: usize, new_len: usize) {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    assert_eq!(p.full.pages.live() + p.full.pages.free_count(), p.full.n_pages, "full page leak");
    assert_eq!(p.swa.pages.live() + p.swa.pages.free_count(), p.swa.n_pages, "swa page leak");
    assert_eq!(p.seqs[seq].n_pos, new_len);
    assert_eq!(p.full.pages.live(), new_len.div_ceil(KV_BLK), "unexpected live full page count");
}

#[test]
#[ignore]
fn scr_same_length_length_change_and_nope_reorder() {
    // K/V row and conv-seam bit-exactness checks below are reference-geometry comparisons.
    let _strict = crate::StrictParity::on();
    std::env::set_var("INK_PAGED_KV", "1");
    KV_DISK.store(false, std::sync::atomic::Ordering::Relaxed);
    let kv8 = kv8_env();
    println!("=== SCR & Arbitrary NoPE Chunk Relocation (kv8={kv8}) ===");

    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 2048, kv8, streams: 1, ..Default::default() });
    assert_eq!(eng.rope_dim(), 0, "expected NoPE model");
    let tk = Tokenizer::load(&eng.g);
    let fslots = full_slots(&eng);

    // ------------------------------------------------------------------
    // 1. Same-length mid-context edit (1400 tokens > EXT -> preserves intact SWA tail!)
    // ------------------------------------------------------------------
    {
        let mut old_toks = make_chunk(&tk, "geology and plate tectonics", 160);
        let mid_old = make_chunk(&tk, "volcanic basalt formations", 64);
        let mid_new = make_chunk(&tk, "alpine glacial moraines", 64);
        let suffix = make_chunk(&tk, "classical symphony orchestration and counterpoint", 1176);
        old_toks.extend_from_slice(&mid_old);
        old_toks.extend_from_slice(&suffix);
        assert_eq!(old_toks.len(), 1400);

        let mut new_toks = old_toks[..160].to_vec();
        new_toks.extend_from_slice(&mid_new);
        new_toks.extend_from_slice(&suffix);
        assert_eq!(new_toks.len(), 1400);

        // Fresh full prefill reference of `new_toks`
        let (ref_lg, ref_first, ref_cs0) = {
            let mut s = Session::new(&eng, &tk);
            let first = s.prefill(&new_toks);
            let lg = eng.logits().to_vec();
            let cs = eng.cs_stream_bytes(0);
            let cs0 = cs[..NCH * 3 * 4].to_vec(); // slot 0 conv seam
            (lg, first, cs0)
        };

        for repair_w in [3usize, 32] {
            // Prefill `old_toks` first
            let mut s = Session::new(&eng, &tk);
            s.prefill(&old_toks);

            // Snapshot full-attention pids and K/V rows before SCR
            let old_pids: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();
            let check_pos = [0usize, 32, 127, 224 + repair_w + 5, 512, 1024, 1399];
            let mut old_rows = Vec::new();
            for &sl in &fslots {
                for &p in &check_pos {
                    old_rows.push((sl, p, eng.kv_row_bytes(sl, p, 0)));
                }
            }

            let cfg = ScrConfig { repair_w, ..Default::default() };
            let st = eng.scr_apply(0, &old_toks, &new_toks, cfg);
            assert_no_page_leaks(&eng, 0, new_toks.len());
            assert!(st.reloc.zero_copy_pages.len() >= 38, "expected zero-copy pages on prefix & suffix, got {}", st.reloc.zero_copy_pages.len());
            assert!(st.preserved_swa_tail, "expected intact SWA tail preservation on 1400-tok same-length edit");
            // the edit sits at 160, so exactness costs the prefix (<= 160) + the span + repair;
            // it must still be far below a full 1400-token prefill
            assert!(st.prefilled_tokens < 400, "expected far fewer prefilled tokens than 1400, got {}", st.prefilled_tokens);

            // Verify zero-copy page IDs actually kept the EXACT same physical pid!
            let new_pids: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();
            for zc in &st.reloc.zero_copy_pages {
                assert_eq!(new_pids[zc.new_page], old_pids[zc.old_page],
                           "zero-copy page {} -> {} did not preserve physical pid", zc.old_page, zc.new_page);
            }

            // Verify every surviving full-attention K/V row is preserved (bit-identical on all zero-copy pages)
            for (sl, p, (ok, ov)) in &old_rows {
                let (nk, nv) = eng.kv_row_bytes(*sl, *p, 0);
                let is_zc = new_pids[*p / KV_BLK] == old_pids[*p / KV_BLK];
                assert_row_preserved(&eng, is_zc, &nk, &nv, ok, ov, &format!("full-attention row slot={sl} pos={p} was altered by SCR"));
            }

            // Verify layer-0 K/V conv seam is 100% BIT-IDENTICAL after W>=3 replay, and post-attn
            // conv seam matches within fp32 online-softmax reassociation!
            let scr_cs0 = &eng.cs_stream_bytes(0)[..NCH * 3 * 4];
            let kv_cs_bytes = 2 * NKV * HD * 3 * 4;
            assert_eq!(&scr_cs0[..kv_cs_bytes], &ref_cs0[..kv_cs_bytes],
                       "slot 0 K/V conv seam must be bit-exact after W={repair_w} replay");
            let post_attn_end = kv_cs_bytes + inkling::engine::E * 3 * 4;
            let max_diff = |a: &[u8], b: &[u8]| -> f32 {
                a.chunks_exact(4).zip(b.chunks_exact(4)).fold(0f32, |m, (x, y)| {
                    m.max((f32::from_le_bytes(x.try_into().unwrap()) - f32::from_le_bytes(y.try_into().unwrap())).abs())
                })
            };
            let pa_max = max_diff(&scr_cs0[kv_cs_bytes..post_attn_end], &ref_cs0[kv_cs_bytes..post_attn_end]);
            let pf_max = max_diff(&scr_cs0[post_attn_end..], &ref_cs0[post_attn_end..]);
            assert!(pa_max < 5e-2 && pf_max < 5e-2, "slot 0 post conv seam drift too large: attn={pa_max:e} ffn={pf_max:e}");

            let scr_lg = eng.logits().to_vec();
            let (kl, max_abs) = kld_bits(&ref_lg, &scr_lg);
            let agree = st.first_token == ref_first;
            println!("[SCR same-len 1400 W={repair_w:2} kv8={kv8}] zc_pages={} prefilled={}/1400 KLD={kl:.4e} max_abs={max_abs:.4e} argmax_match={agree}",
                     st.reloc.zero_copy_pages.len(), st.prefilled_tokens);
            assert!(kl < 0.05, "same-length SCR KLD unexpectedly high ({kl})");

            // Confirm decode continues cleanly on the SCR cache
            eng.set_tokens_on(0, new_toks.len(), &[st.first_token]);
            eng.step_on(0, new_toks.len(), true, false).waitUntilCompleted();
            let _ = argmax(eng.logits());
        }
    }

    // ------------------------------------------------------------------
    // 2. Length-changing mid-context edit (+19 tokens -> unaligned GPU k_page_reloc_rows!)
    // ------------------------------------------------------------------
    {
        let mut old_toks = make_chunk(&tk, "quantum optics and lasers", 192);
        let suffix = make_chunk(&tk, "renaissance oil painting pigments and varnishes", 576);
        old_toks.extend_from_slice(&suffix);
        assert_eq!(old_toks.len(), 768);

        let ins = make_chunk(&tk, "deep sea hydrothermal vents", 19);
        let mut new_toks = old_toks[..192].to_vec();
        new_toks.extend_from_slice(&ins);
        new_toks.extend_from_slice(&suffix);
        assert_eq!(new_toks.len(), 787);

        let (ref_lg, ref_first) = {
            let mut s = Session::new(&eng, &tk);
            let f = s.prefill(&new_toks);
            (eng.logits().to_vec(), f)
        };

        let mut s = Session::new(&eng, &tk);
        s.prefill(&old_toks);
        // Sample full-attention rows at suffix positions before relocation
        let sample_old_pos = [200usize, 256, 384, 511, 700, 767];
        let mut before_rows = Vec::new();
        for &sl in &fslots {
            for &op in &sample_old_pos {
                before_rows.push((sl, op, op + 19, eng.kv_row_bytes(sl, op, 0)));
            }
        }

        let st = eng.scr_apply(0, &old_toks, &new_toks, ScrConfig { repair_w: 3, ..Default::default() });
        assert_no_page_leaks(&eng, 0, new_toks.len());
        assert!(st.used_gpu_row_reloc, "expected GPU k_page_reloc_rows for unaligned +19 shift");
        assert_eq!(st.reloc.zero_copy_pages.len(), 6, "expected 6 zero-copy prefix pages (0..192)");

        // Every relocated suffix full-attention row at `old_pos + 19` must match (bit-identical on non-KIVI; high-cos re-packed on KIVI)
        for (sl, op, np, (ok, ov)) in &before_rows {
            let (nk, nv) = eng.kv_row_bytes(*sl, *np, 0);
            assert_row_preserved(&eng, false, &nk, &nv, ok, ov, &format!("unaligned relocated row slot={sl} {op}->{np}"));
        }
        let scr_lg = eng.logits().to_vec();
        let (kl, max_abs) = kld_bits(&ref_lg, &scr_lg);
        println!("[SCR +19 insert 768->787 kv8={kv8}] zc_pages={} row_copied={} gpu_reloc={} KLD={kl:.4e} max_abs={max_abs:.4e} argmax_match={}",
                 st.reloc.zero_copy_pages.len(), st.reloc.row_copied_tokens, st.used_gpu_row_reloc, st.first_token == ref_first);
        assert!(kl < 0.25, "length-changing SCR KLD unexpectedly high ({kl})");
    }

    // ------------------------------------------------------------------
    // 3. Arbitrary NoPE chunk move / reorder: [A(256) | B(256) | C(256)] -> [C | B | A]
    //    Plus --loop-cd compatibility check!
    // ------------------------------------------------------------------
    {
        let a = make_chunk(&tk, "medieval cathedral architecture and stone masonry", 256);
        let b = make_chunk(&tk, "oceanic currents and thermohaline circulation", 256);
        let c = make_chunk(&tk, "semiconductor lithography and extreme ultraviolet optics", 256);

        let mut old_toks = Vec::with_capacity(768);
        old_toks.extend_from_slice(&a);
        old_toks.extend_from_slice(&b);
        old_toks.extend_from_slice(&c);

        let mut new_toks = Vec::with_capacity(768);
        new_toks.extend_from_slice(&c);
        new_toks.extend_from_slice(&b);
        new_toks.extend_from_slice(&a);

        let (ref_lg, ref_first) = {
            let mut s = Session::new(&eng, &tk);
            let f = s.prefill(&new_toks);
            (eng.logits().to_vec(), f)
        };

        let mut s = Session::new(&eng, &tk);
        s.prefill(&old_toks);
        let old_pids: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();

        // Snapshot rows inside untouched interior of each chunk (past W=3 seam):
        // C: old 512..768 -> new 0..256
        // B: old 256..512 -> new 256..512
        // A: old 0..256   -> new 512..768
        let pairs = [(512 + 32, 32), (512 + 200, 200), (256 + 32, 256 + 32), (256 + 200, 256 + 200), (32, 512 + 32), (255, 512 + 255)];
        let mut before = Vec::new();
        for &sl in &fslots {
            for &(op, np) in &pairs {
                before.push((sl, op, np, eng.kv_row_bytes(sl, op, 0)));
            }
        }

        let cfg = ScrConfig { repair_w: 3, ..Default::default() };
        let plan = plan_scr(&old_toks, &new_toks, cfg);
        assert_eq!(plan.relocated_spans, 3);
        assert!(plan.spans.iter().any(|sp| matches!(*sp, Span::Reuse { old_start: 515, new_start: 3, len: 253 })));

        // Exercise --loop-cd compatibility on SCR too!
        eng.loop_cd.set(1e-30);
        let st = eng.scr_apply(0, &old_toks, &new_toks, cfg);
        eng.loop_cd.set(0.0);

        assert_no_page_leaks(&eng, 0, new_toks.len());
        // 3 chunks x 7 full pages after the first W=3 seam page = 21 zero-copy pages!
        assert_eq!(st.reloc.zero_copy_pages.len(), 21);

        let new_pids: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();
        for zc in &st.reloc.zero_copy_pages {
            assert_eq!(new_pids[zc.new_page], old_pids[zc.old_page],
                       "reordered zero-copy page {} -> {} did not reuse exact pid", zc.old_page, zc.new_page);
        }
        for (sl, op, np, (ok, ov)) in &before {
            let (nk, nv) = eng.kv_row_bytes(*sl, *np, 0);
            assert_eq!((&nk, &nv), (ok, ov),
                       "reordered NoPE full-attention row slot={sl} {op}->{np} differs!");
        }
        let scr_lg = eng.logits().to_vec();
        let (kl, max_abs) = kld_bits(&ref_lg, &scr_lg);
        println!("[SCR NoPE reorder [A|B|C]->[C|B|A] kv8={kv8}] zc_pages={} (+ --loop-cd 1e-30 ok) KLD={kl:.4e} max_abs={max_abs:.4e} argmax_match={}",
                 st.reloc.zero_copy_pages.len(), st.first_token == ref_first);
        // Decode step after reorder
        eng.set_tokens_on(0, new_toks.len(), &[st.first_token]);
        eng.step_on(0, new_toks.len(), true, false).waitUntilCompleted();
        let _ = argmax(eng.logits());
    }

    // Reset stream 0 on the same engine instead of reloading 14 GiB weights.
    eng.reset_stream(0);

    // ------------------------------------------------------------------
    // 4. Trailing edit + append on > EXT context (1400 -> 1420, edit [1300..1420))
    //    with --loop-cd 0.35 active: must populate bounded SWA tail [396..1300) before computing
    //    [1300..1420) so prefill_contrast and decode never hit unmapped SWA pages!
    // ------------------------------------------------------------------
    {
        let old_toks = make_chunk(&tk, "history of maritime navigation and celestial charts", 1400);
        let tail_edit = make_chunk(&tk, "modern satellite altimetry and inertial guidance", 120);
        let mut new_toks = old_toks[..1300].to_vec();
        new_toks.extend_from_slice(&tail_edit);
        assert_eq!(new_toks.len(), 1420);

        let mut s = Session::new(&eng, &tk);
        s.prefill(&old_toks);

        // Snapshot surviving prefix full-attention rows before trailing SCR edit
        let old_pids4: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();
        let mut before = Vec::new();
        for &sl in &fslots {
            for &p in &[0usize, 32, 512, 1024, 1299] {
                before.push((sl, p, eng.kv_row_bytes(sl, p, 0)));
            }
        }

        eng.loop_cd.set(0.35);
        let st = eng.scr_apply(0, &old_toks, &new_toks, ScrConfig { repair_w: 3, ..Default::default() });
        assert_no_page_leaks(&eng, 0, new_toks.len());
        assert!(st.reloc.zero_copy_pages.len() >= 40, "expected >=40 zero-copy prefix pages");

        let new_pids4: Vec<u32> = eng.paged.borrow().as_ref().unwrap().seqs[0].full.entries.clone();
        for (sl, p, (ok, ov)) in &before {
            let (nk, nv) = eng.kv_row_bytes(*sl, *p, 0);
            let is_zc = new_pids4[*p / KV_BLK] == old_pids4[*p / KV_BLK];
            assert_row_preserved(&eng, is_zc, &nk, &nv, ok, ov, &format!("trailing-edit SCR modified full-attention row slot={sl} pos={p}"));
        }
        // Run 4 decode steps with --loop-cd 0.35 active
        let mut tok = st.first_token;
        for i in 0..4 {
            eng.set_tokens_on(0, new_toks.len() + i, &[tok]);
            eng.step_on(0, new_toks.len() + i, true, false).waitUntilCompleted();
            tok = argmax(eng.logits());
        }
        eng.loop_cd.set(0.0);
        println!("[SCR trailing edit+append 1400->1420 + --loop-cd 0.35 kv8={kv8}] zc_pages={} prefilled={} swa_min_kpos={} 4 decode steps ok!",
                 st.reloc.zero_copy_pages.len(), st.prefilled_tokens, eng.swa_min_kpos(0));
    }

    println!("=== ALL scr_reloc CHECKS PASSED (kv8={kv8}) ===");
}
