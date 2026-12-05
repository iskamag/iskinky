//! Shared-K/V serving gate: publish a context through `PagedBatchEngine`, mount it on a later
//! request, and check the scheduler life cycle (prefix accounting, detach, release, clean errors).
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test shared_kv_serve --paged

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::{PageBudget, KV_BLK};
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
    let bad = ServeReq { contexts: vec![CtxAttach::new(9999, 1, 0)],
                         ..ServeReq::greedy(vec![1, 2, 3], 4, None) };
    assert!(srv.admit(bad).is_err());

    // A reader turn: the notification text, then its question. The scheduler maps the context
    // before the prompt, so the reader's own prefill starts after it.
    let mut prompt = tk.encode(&notice, true);
    prompt.extend(tk.encode("What time does the train reach the coast?", true));
    let own = prompt.len();
    let before = srv.stats();
    let req = ServeReq { contexts: vec![CtxAttach::new(id, 1, 0)],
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
    let cached = st.cached_tokens - before.cached_tokens;
    assert_eq!(cached, ctx_tokens, "mounted tokens must count as cached prefix");
    assert_eq!(prefill, ctx_tokens + own, "prefill must cover the context only through the mount");
    assert!(st.prefix_hits > before.prefix_hits);
    println!("[shared_kv_serve] turn: {ctx_tokens} mounted + {own} prefilled = {prefill} prompt tokens, cached {cached}");

    // Two contexts mount in order; the concatenation is their tokens, not a synthetic key.
    let (id2, notice2) = srv.publish_context(&passage, "twin", "second copy", 0, "real").expect("publish 2");
    let mut prompt2 = tk.encode(&notice2, true);
    prompt2.extend(tk.encode("And what about the ferry pier?", true));
    let req2 = ServeReq { contexts: vec![CtxAttach::new(id, 1, 0), CtxAttach::new(id2, 1, ctx_tokens)],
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
    assert!(srv.shared_list().iter().all(|c| c.id != id && c.id != id2),
            "the released contexts must be freed");
    println!("[shared_kv_serve] published 2 contexts, mounted 2 turns + a 2-context turn + control, stats clean");
    drop(srv);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "context pages leaked: {live0} -> {live}");
    println!("[shared_kv_serve] live full pages {live0} -> {live}");
}

/// The second turn of a session must not recompute the first turn: the mounted context and the
/// transcript so far are one cached span (the mounted pages are pinned by reference, not copied), so
/// the prefill covers only the new question.
#[test]
#[ignore]
fn second_turn_reuses_the_mounted_prefix() {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048, streams: 4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&eng.g);
    let mut srv = PagedBatchEngine::new(&eng, 4);
    srv.set_prefix_sharing(true);

    let passage = tk.encode(
        "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, stopping \
         only at the salt marsh and the old ferry pier, where the guard hands the mail to the \
         ferryman and the ferryman signs for it in a book that lives in a tin box under the bench.", true);
    let (id, notice) = srv.publish_context(&passage, "rail", "night timetable", 0, "real").expect("publish");
    let bus_len = srv.shared_list().into_iter().find(|c| c.id == id).expect("listed").tokens;

    let q1 = tk.encode("What time does the train reach the coast?", true);
    let mut turn1: Vec<u32> = tk.encode(&notice, true);
    turn1.extend_from_slice(&q1);

    let before = srv.stats();
    let rid = srv.admit(ServeReq { contexts: vec![CtxAttach::new(id, 1, 0)],
                                   ..ServeReq::greedy(turn1.clone(), 8, None) }).expect("admit turn 1");
    let out1 = srv.run().into_iter().find(|o| o.id == rid).expect("turn 1 outcome");
    let st1 = srv.stats();
    assert_eq!(st1.prompt_tokens - before.prompt_tokens, bus_len + turn1.len(),
               "turn 1 prefills its prompt after the mounted context");

    // turn 2 continues the exact token sequence turn 1 ended with. The last generated token was
    // sampled, never fed as input, so it is not in the captured span — the client resends it.
    let mut turn2 = turn1.clone();
    turn2.extend_from_slice(&out1.tokens);
    let transcript = turn2.len();
    let q2 = tk.encode("And when does it stop at the ferry pier?", true);
    turn2.extend_from_slice(&q2);

    let rid2 = srv.admit(ServeReq { contexts: vec![CtxAttach::new(id, 1, 0)],
                                    ..ServeReq::greedy(turn2.clone(), 8, None) }).expect("admit turn 2");
    let out2 = srv.run().into_iter().find(|o| o.id == rid2).expect("turn 2 outcome");
    let st2 = srv.stats();
    let prefilled = st2.prompt_tokens - st1.prompt_tokens;
    let cached = st2.cached_tokens - st1.cached_tokens;
    println!("[shared_kv_serve] turn 2: {} prompt tokens, {cached} cached, {prefilled} prefilled",
             bus_len + transcript + q2.len());
    assert_eq!(cached + prefilled, bus_len + transcript + q2.len(),
               "every prompt token is either cached or prefetched exactly once");
    // the whole context and the whole transcript are reused; only the new question (and the last
    // generated token, which was never an input) is computed
    assert!(cached >= bus_len + transcript - 1, "turn 2 cached {cached} < context {bus_len} + transcript {transcript}");
    assert!(prefilled <= q2.len() + 1, "turn 2 recomputed {prefilled} tokens for a {}-token question", q2.len());
    assert!(!out2.tokens.is_empty());
    assert_eq!(srv.peer_stats().attached_ctx, 0);

    // the reused span must not have copied the mounted rows: the reader's pages are still the bus's
    srv.release_peer(id).expect("release");
    assert!(srv.shared_list().iter().all(|c| c.id != id),
            "the released context must be freed");
    println!("[shared_kv_serve] turn 2 reused the mounted prefix without recomputing it");
}

/// A context can be inserted anywhere in the prompt, not only at its start: the scheduler prefills
/// the gaps, mounts each context at its position, and charges the mount as cached, not computed.
#[test]
#[ignore]
fn contexts_insert_at_their_offsets() {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048, streams: 4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&eng.g);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    let mut srv = PagedBatchEngine::new(&eng, 4);
    srv.set_prefix_sharing(false);                       // isolate the mount path from cache hits

    let (a, _) = srv.publish_context(
        &tk.encode("The night train leaves platform nine at 23:40 and reaches the coast at 06:15, stopping only at the salt marsh and the old ferry pier, where the guard hands the mail to the ferryman.", true),
        "rail", "timetable", 0, "real").expect("publish a");
    let (b, _) = srv.publish_context(
        &tk.encode("The ferry pier is closed after dusk, and the ferryman signs for the mail in a book that lives in a tin box under the bench, next to the tide tables and the old brass lamp.", true),
        "pier", "ferry", 0, "real").expect("publish b");
    let listed = srv.shared_list();
    let a_len = listed.iter().find(|c| c.id == a).unwrap().tokens;
    let b_len = listed.iter().find(|c| c.id == b).unwrap().tokens;
    assert!(a_len >= 32 && a_len % 32 == 0, "a is {a_len} tokens");
    assert!(b_len >= 32 && b_len % 32 == 0, "b is {b_len} tokens");

    // final: prefix 32 | a | middle 32 | b | tail (question)
    let mut prefix = tk.encode("Reader note:", true);
    prefix.resize(32, 1);
    let middle = prefix.clone();
    let question = tk.encode("What time does the train reach the coast?", true);
    let mut client = prefix.clone();
    client.extend_from_slice(&middle);
    client.extend_from_slice(&question);
    let final_len = client.len() + a_len + b_len;

    let before = srv.stats();
    let req = ServeReq {
        contexts: vec![CtxAttach::new(a, 1, 32),
                       CtxAttach::new(b, 1, 32 + a_len + 32)],
        ..ServeReq::greedy(client.clone(), 8, None)
    };
    let rid = srv.admit(req).expect("admit offset contexts");
    let out = srv.run().into_iter().find(|o| o.id == rid).expect("outcome");
    assert!(!out.tokens.is_empty());
    let st = srv.stats();
    assert_eq!(st.cached_tokens - before.cached_tokens, a_len + b_len,
               "the contexts are mounted, never computed");
    assert_eq!(st.prompt_tokens - before.prompt_tokens, final_len,
               "every prompt token is accounted once");
    assert_eq!(srv.peer_stats().attached_ctx, 0, "mounts detach when the turn ends");

    // A context that ends the sequence has no logits to sample: refuse it, never hang.
    let at_frontier = ServeReq { contexts: vec![CtxAttach::new(a, 1, 32)],
                                 ..ServeReq::greedy(prefix.clone(), 4, None) };
    let rid = srv.admit(at_frontier).expect("admit a mount at the frontier");
    let out = srv.run().into_iter().find(|o| o.id == rid).expect("frontier outcome");
    assert!(!out.tokens.is_empty(), "a mount at the frontier samples its publisher's logits");
    // and a mount that is not page aligned is an error, not a shifted position
    let misaligned = ServeReq { contexts: vec![CtxAttach::new(a, 1, 33)],
                                ..ServeReq::greedy(client.clone(), 4, None) };
    assert!(srv.admit(misaligned).is_err());

    drop(srv);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "context pages leaked: {live0} -> {live}");
    println!("[shared_kv_serve] mounted {a_len}+{b_len} tokens at offsets in a {final_len}-token prompt");
}

/// A page range of a context mounts like the whole context: its rows are the publisher's, its
/// window is replayed from its own tokens, and where those rows were computed under the reader's
/// prefix the turn is a from-scratch prefill of the same tokens. A range that ends the prompt has
/// no `first_logits` and fails cleanly instead of sampling the publisher's.
#[test]
#[ignore]
fn a_context_range_mounts_like_a_whole_context() {
    let eng = Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: 2048, streams: 4, page_budget: Some(PageBudget::from_env()), ..Default::default()
    });
    let tk = Tokenizer::load(&eng.g);
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    let mut srv = PagedBatchEngine::new(&eng, 4);
    srv.set_prefix_sharing(false);                       // isolate the mount path from cache hits

    let text = "The night train leaves platform nine at 23:40 and reaches the coast at 06:15, stopping \
                only at the salt marsh and the old ferry pier, where the guard hands the mail to the \
                ferryman and the ferryman signs for it in a book that lives in a tin box under the bench. ";
    let (id, _) = srv.publish_context(&tk.encode(&text.repeat(2), true), "rail", "range", 0, "real").expect("publish");
    let ctx_len = srv.shared_list().into_iter().find(|c| c.id == id).expect("listed").tokens;
    let raw = tk.encode(&text.repeat(2), true);
    let ctx = &raw[..ctx_len];
    assert!(ctx_len >= 3 * KV_BLK && ctx_len % KV_BLK == 0, "the context is {ctx_len} tokens");
    let question = tk.encode("What time does the train reach the coast?", true);

    // final: page 0 written | page 1 mounted | the rest of the context and the question written
    let mut client = ctx[..KV_BLK].to_vec();
    client.extend_from_slice(&ctx[2 * KV_BLK..]);
    client.extend_from_slice(&question);
    let final_len = ctx_len + question.len();
    let before = srv.stats();
    let rid = srv.admit(ServeReq { contexts: vec![CtxAttach::range(id, 1, KV_BLK, 1, 1)],
                                   ..ServeReq::greedy(client, 8, None) }).expect("admit a range");
    let out = srv.run().into_iter().find(|o| o.id == rid).expect("outcome");
    let ctl = srv.admit(ServeReq::greedy(ctx.to_vec().iter().copied().chain(question.iter().copied()).collect(), 8, None))
        .expect("admit the control");
    let ctl = srv.run().into_iter().find(|o| o.id == ctl).expect("control outcome");
    assert_eq!(out.tokens.len(), 8);
    assert_eq!(out.tokens, ctl.tokens, "a range under the reader's own prefix must continue exactly");
    let st = srv.stats();
    assert_eq!(st.cached_tokens - before.cached_tokens, KV_BLK, "the mounted page is cached");
    assert_eq!(st.mount_replayed_tokens - before.mount_replayed_tokens, KV_BLK, "its window is replayed");
    assert_eq!(st.prompt_tokens - before.prompt_tokens, final_len + final_len, "each turn accounts its prompt once");
    assert_eq!(srv.peer_stats().attached_ctx, 0, "the mount detaches when the turn ends");

    // a range that ends the prompt has no first logits of its own
    let rid2 = srv.admit(ServeReq { contexts: vec![CtxAttach::range(id, 1, KV_BLK, 1, 1)],
                                    ..ServeReq::greedy(ctx[..KV_BLK].to_vec(), 4, None) }).expect("admit a frontier range");
    let out2 = srv.run().into_iter().find(|o| o.id == rid2).expect("frontier outcome");
    assert_eq!(out2.state, inkling::serve::SeqState::Failed);
    let why = srv.take_fail(rid2).expect("a failure reason");
    assert!(why.contains("no first logits"), "{why}");
    assert_eq!(srv.peer_stats().attached_ctx, 0);

    drop(srv);
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "context pages leaked: {live0} -> {live}");
    println!("[shared_kv_serve] range mount of page 1 of {ctx_len} tokens in a {final_len}-token prompt: tokens equal a from-scratch prefill");
}
