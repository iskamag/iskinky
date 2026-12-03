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
