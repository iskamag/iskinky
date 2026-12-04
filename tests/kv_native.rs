//! KV-native API conformance: the placement algebra (`kv_native`) driven against a real paged
//! engine. These pin what "one store" means and are expected to fail until the engine is brought up
//! to it.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test kv_native --paged
//!
//! `kv_demand` and `kv_serve` are the law: a placement is charged for its gaps and served by
//! mounting spans + computing gaps. Two tests are deliberately forcing functions:
//! - `kv_lookup_prefix_sees_a_published_context`: publish goes to `SharedKv`, lookup to
//!   `ChunkCache`; today they are two tables, so it returns None.
//! - `a_hole_placement_is_served_not_refused`: an interior span after an inline gap needs the
//!   placement materializer; today it is `Unsupported`.

use inkling::engine::{Engine, LoadOpts};
use inkling::kv_native::{KvNative, Lane, Part, Placement};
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
    let id = srv.kv_publish(0, &ctx, Lane::Real, true).expect("publish the context");

    // mount 2K and compute 32 tokens: one full page, not the whole prompt's footprint.
    let mut p = Placement::new();
    p.parts.push(Part::Span { id, gain: 1 });
    p.append(&ctx[..KV_BLK]);
    let d = srv.kv_demand(&p).expect("demand");
    assert_eq!(d.full, 1, "the 32-token gap is one page, not the mounted prefix");
    assert!(d.swa <= 2, "the mount's window supplies the window; got {} SWA pages", d.swa);

    // …while a fresh prompt of the same length pays its whole footprint.
    let mut fresh = Placement::new();
    fresh.append(&ctx);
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
    let id = srv.kv_publish(0, &ctx, Lane::Real, true).expect("publish the context");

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
    let id = srv.kv_publish(0, &ctx, Lane::Real, true).expect("publish the context");

    let mut p = Placement::new();
    p.parts.push(Part::Span { id, gain: 1 });
    p.append(&tk.encode("The tide at dawn was", true));
    let req = srv.kv_serve(&p, 4, 7).expect("serve the placement");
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
    let ia = srv.kv_publish(0, &a, Lane::Real, false).expect("publish a");
    let ib = srv.kv_publish(1, &b, Lane::Real, true).expect("publish b");

    // A page table: shared A | written 32 | shared B | written prompt. The middle is not a "hole",
    // it is a written page range between two shares; the materializer must walk the table.
    let gap: Vec<u32> = (0..KV_BLK as u32).map(|i| 2000 + i).collect();
    let prompt = tk.encode("The next line is", true);
    let mut p = Placement::new();
    p.parts.push(Part::Span { id: ia, gain: 1 });
    p.append(&gap);
    p.parts.push(Part::Span { id: ib, gain: 1 });
    p.append(&prompt);
    let req = srv.kv_serve(&p, 4, 11).expect("a written page range between shares must serve");
    let out = srv.run();
    let o = out.into_iter().find(|o| o.id == req).expect("placement result");
    assert_eq!(o.state, inkling::serve::SeqState::Done, "placement run: {:?}", o.state);
    assert!(!o.tokens.is_empty());
    assert_eq!(o.cached_tokens, a.len() + b.len(), "both shares credited as cached");
    println!("[kv_native] pages: {} tok, {} cached, {:?}", o.tokens.len(), o.cached_tokens, o.tokens);
}
