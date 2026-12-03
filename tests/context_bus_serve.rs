//! Peer-bus server API gate: publish a context through `PagedBatchEngine`, attach it to a later
//! request, and check the scheduler life cycle (detach, release, clean errors).
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test context_bus_serve --paged

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::serve::{PagedBatchEngine, PeerAttach, ServeReq};
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

#[test]
#[ignore]
fn publish_attach_release_through_the_scheduler() {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 1024, streams: 4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&eng.g);
    let pad = eng.g.kv.get("tokenizer.ggml.padding_token_id")
        .map(|v| match v { inkling::gguf::Value::U(u) => *u as u32, _ => 0 }).unwrap_or(0);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();

    let mut srv = PagedBatchEngine::new(&eng, 4);
    srv.set_prefix_sharing(false);

    let passage = tk.encode(
        "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, \
         stopping only at the salt marsh and the old ferry pier.", true);
    let (needle, notice) = srv.publish_context(&passage, "rail", "night train timetable", pad, 0, "real")
        .expect("publish_context");
    assert!(notice.contains("rail"));
    assert!(srv.peer_stats().live == 1);

    // Unknown needle is a clean admission error, not a hang.
    let bad = ServeReq { bus: Some(PeerAttach::new(9999, 1, 1)), ..ServeReq::greedy(vec![1, 2, 3], 4, None) };
    assert!(srv.admit(bad).is_err());

    // A reader turn: the notification text, then its question. The scheduler inserts the bus
    // pages before the notification.
    let mut prompt = tk.encode(&notice, true);
    prompt.extend(tk.encode("What time does the train reach the coast?", true));
    let req = ServeReq { bus: Some(PeerAttach::new(needle, 1, 7)), ..ServeReq::greedy(prompt.clone(), 8, None) };
    let id = srv.admit(req).expect("admit peer request");
    let outs = srv.run();
    let out = outs.iter().find(|o| o.id == id).expect("outcome");
    assert!(!out.tokens.is_empty());
    assert_eq!(srv.peer_stats().attached_entries, 0, "attachment must be detached when the turn ends");

    // Same prompt with a different needle is a different context; both run, neither aliases.
    let (needle2, _) = srv.publish_context(&passage, "twin", "same text, new needle", pad, 0, "real").expect("publish 2");
    let req2 = ServeReq { bus: Some(PeerAttach::new(needle2, 1, 7)), ..ServeReq::greedy(prompt.clone(), 8, None) };
    let id2 = srv.admit(req2).expect("admit second peer request");
    let outs2 = srv.run();
    assert_eq!(outs2.iter().find(|o| o.id == id2).map(|o| o.tokens.len()), Some(8));
    assert_eq!(srv.peer_stats().attached_entries, 0);

    // Control: same text, no bus. It must still complete (the bus is optional, not required).
    let ctrl = ServeReq::greedy(prompt.clone(), 8, None);
    let cid = srv.admit(ctrl).expect("control admit");
    assert_eq!(srv.run().iter().find(|o| o.id == cid).map(|o| o.tokens.len()), Some(8));

    // Release is clean once no turn is attached; release-while-attached would be an error.
    srv.release_peer(needle).expect("release needle");
    srv.release_peer(needle2).expect("release needle 2");
    assert_eq!(srv.peer_stats().live, 0);
    println!("[context_bus_serve] published 2 needles, attached/detached 2 turns, control ran, stats clean");
    drop(srv);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "peer pages leaked: {live0} -> {live}");
    println!("[context_bus_serve] live full pages {live0} -> {live}");
}
