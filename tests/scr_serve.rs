//! SCR in serving: a prompt that diverges *inside* a cached ancestor reuses the surviving suffix
//! instead of re-prefilling the whole prompt.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test scr_serve --paged

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::serve::{PagedBatchEngine, ServeReq};
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

/// one full-attention K/V row of `seq` at `pos`, as raw bytes
fn row_bytes(eng: &Engine, seq: usize, slot: usize, pos: usize) -> Vec<u8> {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().expect("paged pool");
    let (swa, i) = eng.slot_kind[slot];
    assert!(!swa, "row_bytes is for full-attention slots");
    let pid = p.seqs[seq].full.entry(pos / inkling::paged::KV_BLK);
    assert_ne!(pid, u32::MAX, "stream {seq} has no page for {pos}");
    let mut v = Vec::new();
    for which in 0..2 {
        for g in 0..inkling::engine::NKV {
            let e = inkling::paged::row_elems(p.full.n_pages, pid, i, which, g, pos % inkling::paged::KV_BLK);
            v.extend(p.full.buf.read_range::<u8>(e * p.full.kvb, inkling::engine::HD * p.full.kvb));
        }
    }
    v
}

fn engine(streams: usize, ctx: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx, streams, page_budget: Some(PageBudget::from_env()), ..Default::default()
    })
}

#[test]
#[ignore]
fn edited_context_reuses_its_surviving_suffix() {
    let eng = engine(4, 2048);
    let tk = Tokenizer::load(&eng.g);
    let mut srv = PagedBatchEngine::new(&eng, 4).with_scr(Some(Default::default()));

    let head = tk.encode("You are a railway clerk. Answer from the timetable.", true);
    let para = "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
                stopping only at the salt marsh and the old ferry pier, where the guard hands the \
                mail to the ferryman, who signs for it in a book kept under the bench. ";
    let mut doc_a = tk.encode(&para.repeat(4), true);
    let mut doc_b = doc_a.clone();
    // same length, middle edited: relocation is zero-copy, only the edit is recomputed
    let mid = doc_b.len() / 2;
    for i in mid..(mid + 32).min(doc_b.len()) { doc_b[i] = 40_000 + i as u32; }
    let tail = tk.encode(" What time does the train reach the coast?", true);

    let mut p_a = head.clone(); p_a.append(&mut doc_a); p_a.extend_from_slice(&tail);
    let mut p_b = head.clone(); p_b.append(&mut doc_b); p_b.extend_from_slice(&tail);

    let id_a = srv.admit(ServeReq::greedy(p_a.clone(), 8, None)).expect("admit A");
    let out_a = srv.run().into_iter().find(|o| o.id == id_a).expect("A outcome");
    assert!(!out_a.tokens.is_empty());

    let before = srv.stats();
    let id_b = srv.admit(ServeReq::greedy(p_b.clone(), 8, None)).expect("admit B");
    let out_b = srv.run().into_iter().find(|o| o.id == id_b).expect("B outcome");
    let st = srv.stats();
    let cached = st.cached_tokens - before.cached_tokens;
    let replayed = st.scr_replayed_tokens - before.scr_replayed_tokens;
    println!("[scr_serve] edit: prompt {} tok, reused {cached}, replayed {replayed} (conv seam + window), edits {}",
             p_b.len(), st.scr_edits - before.scr_edits);
    assert!(cached >= 32, "the surviving suffix was not reused (cached {cached})");
    assert!(cached <= p_b.len(), "reused {} exceeds the prompt {}", cached, p_b.len());
    assert!(st.scr_edits > before.scr_edits, "the SCR edit path did not run");

    // baseline: the same prompt on an engine with no reuse at all (one model in VRAM at a time)
    drop(srv);
    drop(eng);
    let eng0 = engine(2, 2048);
    let mut plain = PagedBatchEngine::new(&eng0, 1)
        .with_prefix_sharing(false).with_chunk_reuse(false).with_scr(None);
    let id_p = plain.admit(ServeReq::greedy(p_b.clone(), 8, None)).expect("admit plain");
    let out_p = plain.run().into_iter().find(|o| o.id == id_p).expect("plain outcome");
    let agree = out_b.tokens.iter().zip(&out_p.tokens).take_while(|(a, b)| a == b).count();
    println!("[scr_serve] scr {:?} vs plain {:?} (first {agree}/{} tokens equal)",
             out_b.tokens, out_p.tokens, out_b.tokens.len());
    assert!(!out_b.tokens.is_empty());
}

/// How much repair does an edited context need before the answer survives? Sweeps the edit size
/// against `repair_w` and compares the continuation with a from-scratch run of the same prompt.
#[test]
#[ignore]
fn repair_width_sweep() {
    use inkling::scr::ScrConfig;
    let eng = engine(4, 2048);
    let tk = Tokenizer::load(&eng.g);
    let head = "You are a railway clerk. Answer from the timetable.";
    let para = "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
                stopping only at the salt marsh and the old ferry pier, where the guard hands the \
                mail to the ferryman, who signs for it in a book kept under the bench. ";
    let ask = " What time does the train reach the coast? Answer with a time.";

    // one salted pair per arm, so no arm can hit another arm's cache entry
    let pair = |arm: usize, edit: usize| -> (Vec<u32>, Vec<u32>) {
        let mut pa = tk.encode(&format!("Session {arm}. {head}"), true);
        let doc = tk.encode(&para.repeat(4), true);
        let mid = doc.len() / 2;
        let mut edited = doc.clone();
        for i in mid..(mid + edit).min(doc.len()) { edited[i] = 90_000 + (arm * 1000 + i) as u32; }
        let tail = tk.encode(ask, true);
        pa.extend_from_slice(&doc);
        pa.extend_from_slice(&tail);
        let mut pb = pa[..pa.len() - doc.len() - tail.len()].to_vec();
        pb.extend_from_slice(&edited);
        pb.extend_from_slice(&tail);
        (pa, pb)
    };

    let arms: Vec<(usize, usize, usize)> = [4usize, 32].iter()
        .flat_map(|&e| [3usize, 16, 32, 64].iter().map(move |&w| (e, w)))
        .enumerate()
        .map(|(i, (e, w))| (i, e, w))
        .collect();

    // baseline: the same prompts with no reuse at all
    let mut base: Vec<Vec<u32>> = Vec::new();
    {
        let mut plain = PagedBatchEngine::new(&eng, 1).with_prefix_sharing(false).with_chunk_reuse(false).with_scr(None);
        for &(i, edit, _) in &arms {
            let (_, pb) = pair(i, edit);
            let id = plain.admit(ServeReq::greedy(pb, 8, None)).expect("plain admit");
            base.push(plain.run().into_iter().find(|o| o.id == id).expect("plain outcome").tokens);
        }
    }

    println!("[scr_serve] edit   W  reused replayed  agree");
    for &(i, edit, w) in &arms {
        let (pa, pb) = pair(i, edit);
        let mut srv = PagedBatchEngine::new(&eng, 4).with_scr(Some(ScrConfig { repair_w: w, ..Default::default() }));
        let ia = srv.admit(ServeReq::greedy(pa, 8, None)).expect("ancestor admit");
        let _ = srv.run().into_iter().find(|o| o.id == ia).expect("ancestor outcome");
        let before = srv.stats();
        let ib = srv.admit(ServeReq::greedy(pb.clone(), 8, None)).expect("edit admit");
        let out = srv.run().into_iter().find(|o| o.id == ib).expect("edit outcome");
        let st = srv.stats();
        let reused = st.cached_tokens - before.cached_tokens;
        let replayed = st.scr_replayed_tokens - before.scr_replayed_tokens;
        let agree = out.tokens.iter().zip(&base[i]).take_while(|(a, b)| a == b).count();
        println!("[scr_serve] {edit:4} {w:4} {reused:6} {replayed:8}  {agree}/{}", out.tokens.len());
        assert!(reused >= 32, "arm {i}: nothing reused");
        // a 3-token repair only fixes the conv seam; the page-granular seam needs 2 pages
        if w >= 2 * inkling::paged::KV_BLK {
            assert_eq!(agree, out.tokens.len(), "arm {i} (edit {edit}, W {w}): continuation diverged");
        }
    }
}

/// The rows SCR *recomputes* for a mid-context edit, compared against a full prefill of the same
/// tokens. This is the check `scr_reloc` does not do: it only compares rows outside the edit.
#[test]
#[ignore]
fn mid_context_recompute_matches_a_full_prefill() {
    use inkling::scr::ScrConfig;
    let eng = engine(2, 2048);
    let tk = Tokenizer::load(&eng.g);
    // a long head puts the edit deep in the context: the 3-token warm-up cannot cover its window
    let head: Vec<u32> = (0..200).map(|i| 40_000 + i).collect();
    // raw ids so the two middles are the same length whatever the tokenizer does
    let old_mid: Vec<u32> = (0..64).map(|i| 20_000 + i).collect();
    let new_mid: Vec<u32> = (0..64).map(|i| 30_000 + i).collect();
    let mut suffix = Vec::new();
    let para = tk.encode("classical symphony orchestration and counterpoint in four movements ", true);
    while suffix.len() < 1600 { suffix.extend_from_slice(&para); }
    // same total length on both sides, whatever the tokenizers made of the middles
    assert_eq!(old_mid.len(), new_mid.len(), "pick middles of equal token length");
    let target = 1400usize;
    let tail_len = target - head.len() - old_mid.len();
    let mut old_toks = head.clone();
    old_toks.extend_from_slice(&old_mid);
    old_toks.extend_from_slice(&suffix[..tail_len]);
    let mut new_toks = head.clone();
    new_toks.extend_from_slice(&new_mid);
    new_toks.extend_from_slice(&suffix[..tail_len]);
    let edit_lo = head.len();
    let edit_hi = edit_lo + new_mid.len();
    assert_eq!(old_toks.len(), new_toks.len());
    assert!(edit_hi + inkling::engine::EXT < new_toks.len(), "the edit must sit outside the trailing window");
    println!("[scr_serve] mid edit: {} tok, edit [{edit_lo}..{edit_hi}), window {}, trailing window starts at {}",
             new_toks.len(), inkling::engine::EXT, new_toks.len() - inkling::engine::EXT);

    // reference: the same tokens, prefilled from scratch on another stream
    inkling::shared_kv::prefill_stream(&eng, 1, &new_toks, 0, 0);
    let ref_lg = eng.logits().to_vec();

    // SCR: prefill the old sequence, then apply the edit
    inkling::shared_kv::prefill_stream(&eng, 0, &old_toks, 0, 0);
    let st = eng.scr_apply(0, &old_toks, &new_toks, ScrConfig { repair_w: 2 * inkling::paged::KV_BLK, ..Default::default() });
    let scr_lg = eng.logits().to_vec();

    // compare every full-attention row inside the recomputed range against the reference stream
    let full_slots: Vec<usize> = (0..eng.slot_kind.len()).filter(|&s| !eng.slot_kind[s].0).collect();
    let mut differ = 0usize;
    let mut total = 0usize;
    let mut first_diff = None;
    for pos in edit_lo..edit_hi {
        for &slot in &full_slots {
            total += 1;
            if row_bytes(&eng, 0, slot, pos) != row_bytes(&eng, 1, slot, pos) {
                differ += 1;
                if first_diff.is_none() { first_diff = Some((slot, pos)); }
            }
        }
    }
    let max_abs = ref_lg.iter().zip(&scr_lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("[scr_serve] recomputed rows differing from a full prefill: {differ}/{total} (first at {first_diff:?}); end logits max |d| {max_abs:e}; prefilled {}/{}",
             st.prefilled_tokens, new_toks.len());
    assert!(st.prefilled_tokens < 400, "SCR recomputed the whole sequence ({} tok), not an edit", st.prefilled_tokens);
    assert!(differ == 0, "SCR's recomputed mid-context rows do not match a full prefill: {differ}/{total}");
}

/// An edit that changes the opening. The old lookup hashed the prompt's first 16 tokens, so the
/// ancestor was invisible even though everything after the head survives; the anchor-index lookup
/// finds the run at its offset and SCR relocates it.
#[test]
#[ignore]
fn head_different_edit_reuses_the_surviving_suffix() {
    let eng = engine(4, 2048);
    let tk = Tokenizer::load(&eng.g);
    let mut srv = PagedBatchEngine::new(&eng, 4).with_scr(Some(Default::default()));

    // same length, different content: the suffix keeps its positions, so relocation is zero-copy
    let head_a: Vec<u32> = (0..64).map(|i| 20_000 + i).collect();
    let head_b: Vec<u32> = (0..64).map(|i| 30_000 + i).collect();
    let para = "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
                stopping only at the salt marsh and the old ferry pier, where the guard hands the \
                mail to the ferryman, who signs for it in a book kept under the bench. ";
    let body = tk.encode(&para.repeat(24), true);
    let tail = tk.encode(" What time does the train reach the coast?", true);
    assert!(body.len() > inkling::engine::EXT, "the reused suffix must outgrow the sliding window");

    let mut p_a = head_a;
    p_a.extend_from_slice(&body);
    p_a.extend_from_slice(&tail);
    let mut p_b = head_b;
    p_b.extend_from_slice(&body);
    p_b.extend_from_slice(&tail);
    assert!(p_a.len() < 2040, "prompt {} does not fit the 2048-token context", p_a.len());

    let id_a = srv.admit(ServeReq::greedy(p_a, 8, None)).expect("admit A");
    assert!(!srv.run().into_iter().find(|o| o.id == id_a).expect("A outcome").tokens.is_empty());

    let before = srv.stats();
    let id_b = srv.admit(ServeReq::greedy(p_b.clone(), 8, None)).expect("admit B");
    let out_b = srv.run().into_iter().find(|o| o.id == id_b).expect("B outcome");
    let st = srv.stats();
    let cached = st.cached_tokens - before.cached_tokens;
    let replayed = st.scr_replayed_tokens - before.scr_replayed_tokens;
    println!("[scr_serve] head-different edit: prompt {} tok, reused {cached}, replayed {replayed}",
             p_b.len());
    assert!(st.scr_edits > before.scr_edits, "the head-different edit did not take the SCR path");
    assert!(cached >= 32, "the surviving suffix was not reused (cached {cached})");
    assert!(cached <= p_b.len(), "reused {cached} exceeds the prompt {}", p_b.len());
    assert!(!out_b.tokens.is_empty());
}

/// The plan, not a common-prefix length, decides whether this is an edit: a prompt that extends a
/// cached entry is a prefix hit, not a relocation.
#[test]
#[ignore]
fn a_prefix_extension_is_not_an_scr_edit() {
    let eng = engine(4, 2048);
    let tk = Tokenizer::load(&eng.g);
    let mut srv = PagedBatchEngine::new(&eng, 4).with_scr(Some(Default::default()));

    let head = tk.encode("You are a railway clerk. Answer from the timetable.", true);
    let para = "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
                stopping only at the salt marsh and the old ferry pier.";
    let mut p_a = head.clone();
    p_a.extend(tk.encode(para, true));
    let mut p_b = p_a.clone();
    p_b.extend(tk.encode(" What time does the train reach the coast?", true));

    let id_a = srv.admit(ServeReq::greedy(p_a, 8, None)).expect("admit A");
    assert!(!srv.run().into_iter().find(|o| o.id == id_a).expect("A outcome").tokens.is_empty());

    let before = srv.stats();
    let id_b = srv.admit(ServeReq::greedy(p_b, 8, None)).expect("admit B");
    let out_b = srv.run().into_iter().find(|o| o.id == id_b).expect("B outcome");
    let st = srv.stats();
    println!("[scr_serve] extension: prefix_hits +{}, scr_edits +{}",
             st.prefix_hits - before.prefix_hits, st.scr_edits - before.scr_edits);
    assert_eq!(st.scr_edits, before.scr_edits, "an extension is not an edit");
    assert!(st.prefix_hits > before.prefix_hits, "the cached prefix was not attached");
    assert!(!out_b.tokens.is_empty());
}
