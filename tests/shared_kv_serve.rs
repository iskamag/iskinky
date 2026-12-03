//! Shared-K/V serving gate: publish a context through `PagedBatchEngine`, mount it on a later
//! request, and check the scheduler life cycle (prefix accounting, detach, release, clean errors).
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test shared_kv_serve --paged

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::serve::{CtxAttach, PagedBatchEngine, ServeReq};
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

#[test]
#[ignore]
fn publish_mount_release_through_the_scheduler() {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 1024, streams: 4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&eng.g);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();

    let mut srv = PagedBatchEngine::new(&eng, 4);
    srv.set_prefix_sharing(false);

    let passage = tk.encode(
        "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
         stopping only at the salt marsh and the old ferry pier.", true);
    let (id, notice) = srv.publish_context(&passage, "rail", "night train timetable", 0, "real")
        .expect("publish_context");
    assert!(notice.contains("rail"));
    assert_eq!(srv.peer_stats().live, 1);
    let ctx_tokens = srv.shared_list().into_iter().find(|c| c.id == id).expect("listed").tokens;

    // Unknown id is a clean admission error, not a hang or a panic.
    let bad = ServeReq { contexts: vec![CtxAttach::new(9999, 1)],
                         ..ServeReq::greedy(vec![1, 2, 3], 4, None) };
    assert!(srv.admit(bad).is_err());

    // A reader turn: the notification text, then its question. The scheduler maps the context
    // before the prompt, so the reader's own prefill starts after it.
    let mut prompt = tk.encode(&notice, true);
    prompt.extend(tk.encode("What time does the train reach the coast?", true));
    let own = prompt.len();
    let before = srv.stats();
    let req = ServeReq { contexts: vec![CtxAttach::new(id, 1)],
                         ..ServeReq::greedy(prompt.clone(), 8, None) };
    let rid = srv.admit(req).expect("admit request with a context");
    let outs = srv.run();
    let out = outs.iter().find(|o| o.id == rid).expect("outcome");
    assert!(!out.tokens.is_empty());
    assert_eq!(srv.peer_stats().attached_ctx, 0, "mounts must be detached when the turn ends");

    // Nothing of the context was recomputed: the whole context is prefix, the prompt is the only
    // prefill, and the context's tokens are accounted as cached.
    let st = srv.stats();
    let prefill = st.prompt_tokens - before.prompt_tokens;
    let cached = st.cached_prefix_tokens - before.cached_prefix_tokens;
    assert_eq!(cached, ctx_tokens, "mounted tokens must count as cached prefix");
    assert_eq!(prefill, ctx_tokens + own, "prefill must cover the context only through the mount");
    assert!(st.prefix_hits > before.prefix_hits);
    println!("[shared_kv_serve] turn: {ctx_tokens} mounted + {own} prefilled = {prefill} prompt tokens, cached {cached}");

    // Two contexts mount in order; the concatenation is their tokens, not a synthetic key.
    let (id2, notice2) = srv.publish_context(&passage, "twin", "second copy", 0, "real").expect("publish 2");
    let mut prompt2 = tk.encode(&notice2, true);
    prompt2.extend(tk.encode("And what about the ferry pier?", true));
    let req2 = ServeReq { contexts: vec![CtxAttach::new(id, 1), CtxAttach::new(id2, 1)],
                          ..ServeReq::greedy(prompt2, 8, None) };
    let rid2 = srv.admit(req2).expect("admit two contexts");
    let outs2 = srv.run();
    assert_eq!(outs2.iter().find(|o| o.id == rid2).map(|o| o.tokens.len()), Some(8));
    assert_eq!(srv.peer_stats().attached_ctx, 0);

    // Control: same text, no context. The feature is optional, not required.
    let cid = srv.admit(ServeReq::greedy(prompt.clone(), 8, None)).expect("control admit");
    assert_eq!(srv.run().iter().find(|o| o.id == cid).map(|o| o.tokens.len()), Some(8));

    // Release is clean once no turn is attached.
    srv.release_peer(id).expect("release context");
    srv.release_peer(id2).expect("release context 2");
    assert_eq!(srv.peer_stats().live, 0);
    println!("[shared_kv_serve] published 2 contexts, mounted 2 turns + a 2-context turn + control, stats clean");
    drop(srv);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "context pages leaked: {live0} -> {live}");
    println!("[shared_kv_serve] live full pages {live0} -> {live}");
}
