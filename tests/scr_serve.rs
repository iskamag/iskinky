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
    let cached = st.cached_prefix_tokens - before.cached_prefix_tokens;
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
        let reused = st.cached_prefix_tokens - before.cached_prefix_tokens;
        let replayed = st.scr_replayed_tokens - before.scr_replayed_tokens;
        let agree = out.tokens.iter().zip(&base[i]).take_while(|(a, b)| a == b).count();
        println!("[scr_serve] {edit:4} {w:4} {reused:6} {replayed:8}  {agree}/{}", out.tokens.len());
        assert!(reused >= 32, "arm {i}: nothing reused");
        // a 3-token repair only fixes the conv seam; an unaligned edit needs the wider window
        if w >= 16 {
            assert_eq!(agree, out.tokens.len(), "arm {i} (edit {edit}, W {w}): continuation diverged");
        }
    }
}
