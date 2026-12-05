//! KV-native API conformance: the placement algebra (`kv_native`) driven against a real paged
//! engine. These pin what "one store" means — a placement is charged for its gaps and served by
//! mounting spans and computing gaps, with a written range between two shares being an ordinary
//! page-table walk (the CPU-side invariants are in `tests/kv_native_stress.rs`).
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test kv_native --paged

use inkling::engine::{BatchSample, Engine, LoadOpts};
use inkling::kv_native::{KvNative, Lane, Placement};
use inkling::paged::{PageBudget, KV_BLK};
use inkling::serve::PagedBatchEngine;
use inkling::shared_kv;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn engine(streams: usize, ctx: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx, streams, page_budget: Some(PageBudget::from_env()), ..Default::default()
    })
}

fn passage(tk: &Tokenizer) -> Vec<u32> {
    let text = "The harbour master logs every arrival: the ferry at six, the trawler fleet at \
                seven, and the mail boat whenever the weather allows. He writes the tide twice, \
                once at dawn and once at dusk, because the office in the capital reads the second \
                figure. ";
    let raw = tk.encode(&text.repeat(8), true);
    let n = (raw.len() / KV_BLK) * KV_BLK;
    assert!(n >= 128, "fixture must span several pages, got {n} tokens");
    raw[..n].to_vec()
}

#[test]
#[ignore]
fn kv_demand_charges_the_gap_not_the_prompt() {
    let eng = engine(2, 4096);
    let tk = Tokenizer::load(&eng.g);
    let ctx = passage(&tk);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &ctx, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 2);
    let id = srv.kv_publish(0, 0, &ctx, Lane::Real, true, None).expect("publish the context");

    // mount 2K and compute 32 tokens: one full page, not the whole prompt's footprint.
    let mut p = Placement::new();
    p.map(&srv, id, 0, 0, 1).expect("mount the published context");
    p.append(&ctx[..KV_BLK]).expect("a written gap");
    let d = srv.kv_demand(&p).expect("demand");
    assert_eq!(d.full, 1, "the 32-token gap is one page, not the mounted prefix");
    assert!(d.swa <= 2, "the mount's window supplies the window; got {} SWA pages", d.swa);

    // …while a fresh prompt of the same length pays its whole footprint.
    let mut fresh = Placement::new();
    fresh.append(&ctx).expect("a written prompt");
    let df = srv.kv_demand(&fresh).expect("demand fresh");
    assert_eq!(df.full, ctx.len() / KV_BLK);
    assert!(df.full > d.full + 1);
    println!("[kv_native] demand: mounted+32 -> {d:?}, fresh -> {df:?}");
}

#[test]
#[ignore]
fn kv_lookup_prefix_sees_a_published_context() {
    let eng = engine(2, 4096);
    let tk = Tokenizer::load(&eng.g);
    let ctx = passage(&tk);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &ctx, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 2);
    let id = srv.kv_publish(0, 0, &ctx, Lane::Real, true, None).expect("publish the context");

    // FORCING: publish lives in SharedKv, lookup in ChunkCache. One store must answer both.
    let hit = srv.kv_lookup_prefix(&ctx);
    assert_eq!(hit.map(|(id, len)| (id, len)), Some((id, ctx.len())),
        "a published span must be findable by its token prefix in the same store");
}

#[test]
#[ignore]
fn kv_serve_runs_a_context_plus_prompt() {
    let eng = engine(2, 4096);
    let tk = Tokenizer::load(&eng.g);
    let ctx = passage(&tk);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &ctx, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 2);
    let id = srv.kv_publish(0, 0, &ctx, Lane::Real, true, None).expect("publish the context");

    let mut p = Placement::new();
    p.map(&srv, id, 0, 0, 1).expect("mount the published context");
    p.append(&tk.encode("The tide at dawn was", true)).expect("a written prompt");
    let req = srv.kv_serve(&p, 4, 7, BatchSample::greedy()).expect("serve the placement");
    let out = srv.run();
    let a = out.into_iter().find(|o| o.id == req).expect("placement result");
    assert_eq!(a.state, inkling::serve::SeqState::Done, "placement run: {:?}", a.state);
    assert!(!a.tokens.is_empty(), "the placement produced no tokens");
    assert!(a.cached_tokens >= ctx.len(), "the mounted context was not credited as cached");
    println!("[kv_native] serve: {} tok, {} cached, {:?}", a.tokens.len(), a.cached_tokens, a.tokens);
}

#[test]
#[ignore]
fn a_written_page_range_between_shares_is_served() {
    let eng = engine(3, 4096);
    let tk = Tokenizer::load(&eng.g);
    let a = passage(&tk);
    let b: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &a, 0, 0);
    eng.reset_stream(1);
    shared_kv::prefill_stream(&eng, 1, &b, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 3);
    let ia = srv.kv_publish(0, 0, &a, Lane::Real, false, None).expect("publish a");
    let ib = srv.kv_publish(1, 0, &b, Lane::Real, true, None).expect("publish b");

    // A page table: shared A | written 32 | shared B | written prompt. The middle is a written page
    // range between two shares, not a gap: the materializer must walk the table.
    let gap: Vec<u32> = (0..KV_BLK as u32).map(|i| 2000 + i).collect();
    let prompt = tk.encode("The next line is", true);
    let mut p = Placement::new();
    p.map(&srv, ia, 0, 0, 1).expect("mount a");
    p.append(&gap).expect("a written page between the shares");
    p.map(&srv, ib, 0, 0, 1).expect("mount b");
    p.append(&prompt).expect("a written prompt");
    let req = srv.kv_serve(&p, 4, 11, BatchSample::greedy()).expect("a written page range between shares must serve");
    let out = srv.run();
    let o = out.into_iter().find(|o| o.id == req).expect("placement result");
    assert_eq!(o.state, inkling::serve::SeqState::Done, "placement run: {:?}", o.state);
    assert!(!o.tokens.is_empty());
    assert_eq!(o.cached_tokens, a.len() + b.len(), "both shares credited as cached");
    println!("[kv_native] pages: {} tok, {} cached, {:?}", o.tokens.len(), o.cached_tokens, o.tokens);
}

/// A plan may end on a mount: the first token comes from the publisher's next-token logits.
#[test]
#[ignore]
fn kv_serve_samples_from_a_mount_at_the_frontier() {
    let eng = engine(2, 4096);
    let tk = Tokenizer::load(&eng.g);
    let ctx = passage(&tk);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &ctx, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 2);
    let fl = (eng.logits().to_vec(), eng.loop_cd.get().to_bits(), eng.loop_cd_pass.get());
    let id = srv.kv_publish(0, 0, &ctx, Lane::Real, true, Some(fl)).expect("publish with logits");

    let mut p = Placement::new();
    p.map(&srv, id, 0, 0, 1).expect("mount the published context");
    let req = srv.kv_serve(&p, 4, 7, BatchSample::greedy()).expect("a plan may end on a mount");
    let out = srv.run();
    let a = out.into_iter().find(|o| o.id == req).expect("placement result");
    assert_eq!(a.state, inkling::serve::SeqState::Done, "placement run: {:?}", a.state);
    assert!(!a.tokens.is_empty(), "the mount's logits produced no token");
    assert_eq!(a.cached_tokens, ctx.len(), "the mounted context is cached");
    println!("[kv_native] frontier mount: {} tok, {} cached", a.tokens.len(), a.cached_tokens);
}

/// A mount of a span's middle pages has no seam: the plan replays the range's tail and the written
/// run after it continues from that window. The plan is charged for the window it rebuilds, and a
/// plan that ends on such a range has no logits to sample, so it is refused, never hung.
#[test]
#[ignore]
fn a_mid_range_mount_is_served_in_a_plan() {
    let eng = engine(2, 4096);
    let tk = Tokenizer::load(&eng.g);
    let ctx = passage(&tk);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &ctx, 0, 0);
    let mut srv = PagedBatchEngine::new(&eng, 2);
    let id = srv.kv_publish(0, 0, &ctx, Lane::Real, true, None).expect("publish the context");
    let np = ctx.len() / KV_BLK;
    let prompt = tk.encode("The tide at dawn was", true);

    // pages 1..3 of the span at its own position, then a written prompt
    let mut p = Placement::new();
    p.map(&srv, id, 1, 2, 1).expect("a mid-range mount");
    p.append(&prompt).expect("a written prompt");
    let d = srv.kv_demand(&p).expect("demand");
    let mut tail = Placement::new();
    tail.map(&srv, id, (np - 2) as u32, 2, 1).expect("a range that reaches the tail");
    tail.append(&prompt).expect("a written prompt");
    let d_tail = srv.kv_demand(&tail).expect("demand of the tail range");
    assert_eq!(d.full, d_tail.full, "both plans write the prompt's pages only");
    assert_eq!(d_tail.swa, 1, "a range reaching the tail supplies its window: {d_tail:?}");
    assert_eq!(d.swa, 3, "a mid-range mount is charged for the window it replays: {d:?}");
    let before = srv.stats();
    let req = srv.kv_serve(&p, 4, 7, BatchSample::greedy()).expect("serve the mid-range placement");
    let out = srv.run();
    let a = out.into_iter().find(|o| o.id == req).expect("placement result");
    assert_eq!(a.state, inkling::serve::SeqState::Done, "placement run: {:?}", a.state);
    assert!(!a.tokens.is_empty());
    assert_eq!(a.cached_tokens, 2 * KV_BLK, "the mounted range is credited as cached");
    let st = srv.stats();
    assert_eq!(st.mount_replayed_tokens - before.mount_replayed_tokens, 2 * KV_BLK,
               "the range's tail is re-run, not computed as prompt");
    println!("[kv_native] mid-range mount: 2 of {np} pages, demand {d:?} (tail range {d_tail:?}), {} tok, {:?}",
             a.tokens.len(), a.tokens);

    // the same range after a written run: the replay continues the run's conv state
    let mut q = Placement::new();
    q.append(&ctx[..KV_BLK]).expect("a written run");
    q.map(&srv, id, 1, 2, 1).expect("a mid-range mount after a run");
    q.append(&prompt).expect("a written prompt");
    let req = srv.kv_serve(&q, 4, 7, BatchSample::greedy()).expect("serve the mid-range placement after a run");
    let out = srv.run();
    assert_eq!(out.into_iter().find(|o| o.id == req).map(|o| o.state), Some(inkling::serve::SeqState::Done));

    // a plan that ends on a range short of the span's tail has no first logits
    let mut e = Placement::new();
    e.map(&srv, id, 1, 2, 1).expect("a mid-range mount");
    assert!(srv.kv_serve(&e, 4, 7, BatchSample::greedy()).is_err(), "a plan ending on a mid-range mount must be refused");
    assert_eq!(srv.peer_stats().attached_ctx, 0, "the refused plan left no mount behind");
}
