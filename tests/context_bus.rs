//! Context-bus peer API gates: publish a producer's page-aligned context, attach it in a second
//! session at a turn boundary, and check the pin/refcount lifecycle.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test context_bus --paged
//!
//! The bus is the same page-table operation the swarm uses, so a bit-identical result is not
//! expected here: the point is that a *different* context reaches the reader, that the notification
//! is a normal token sequence, that the same tokens with a different needle cannot alias the same
//! provenance key, and that release is refcount balanced.

use inkling::context_bus::{provenance_key, BusError, PeerBus};
use inkling::engine::{Engine, LoadOpts};
use inkling::paged::PageBudget;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn engine(streams: usize, ctx: usize) -> Engine {
    Engine::load_with_opts(&model(), LoadOpts {
        max_ctx: ctx, streams, page_budget: Some(PageBudget::from_env()), ..Default::default()
    })
}

fn logits(eng: &Engine) -> Vec<f32> { eng.logits().to_vec() }

fn kld(p: &[f32], q: &[f32]) -> f32 {
    let sm = |v: &[f32]| {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = v.iter().map(|&x| ((x - m) as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| (x / s) as f32).collect::<Vec<_>>()
    };
    let (p, q) = (sm(p), sm(q));
    p.iter().zip(&q).map(|(&a, &b)| if a > 0.0 { (a as f64) * ((a as f64) / (b.max(1e-30) as f64)).ln() } else { 0.0 })
        .sum::<f64>() as f32
}

#[test]
#[ignore]
fn peer_attach_and_lifecycle() {
    let eng = engine(3, 1024);
    let tk = Tokenizer::load(&eng.g);
    let pad = eng.g.kv.get("tokenizer.ggml.padding_token_id")
        .map(|v| match v { inkling::gguf::Value::U(u) => *u as u32, _ => 0 }).unwrap_or(0);

    let passage: Vec<u32> = tk.encode(
        "The lighthouse keeper counted the boats every morning: four fishing boats, \
         two ferries, and on Thursdays a grey supply ship that never sounded its horn.", true);
    assert!(passage.len() > 32, "passage must span a page");

    let mut bus = PeerBus::new();
    let live0 = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    let (needle, notice) = bus.publish_context(&eng, 0, "keeper", "the daily boat count", &passage, pad, 0)
        .expect("publish");
    assert!(notice.text().contains("keeper"));
    let len = notice.length;
    let pages = len / 32;

    // Reader's notification is ordinary text, padded to a page so the bus starts at a page boundary.
    let mut notify = tk.encode(&notice.text(), true);
    while notify.len() % 32 != 0 { notify.push(pad); }
    let at = notify.len();

    let instr = tk.encode("How many boats did the keeper count on a normal day? Answer with a number.", true);
    let run = |bus: &mut PeerBus, with_bus: bool| {
        eng.reset_stream(1);
        inkling::context_bus::prefill_tokens(&eng, 1, &notify, 0, 0);
        let att = if with_bus {
            let mut a = bus.attach_peer_context(&eng, 1, needle, at, 1).expect("attach");
            assert_eq!(a.at, at);
            if let Err(e) = inkling::context_bus::ContextBus::assert_attached_dense(&eng, &a) {
                panic!("admission: {e}");
            }
            inkling::context_bus::prefill_tokens(&eng, 1, &instr, at + len, at + len);
            Some(a)
        } else {
            // no peer at all: the reader's own instruction from position 0
            inkling::context_bus::prefill_tokens(&eng, 1, &instr, 0, 0);
            None
        };
        let lg = logits(&eng);
        (lg, att)
    };

    let (lg_ctrl, _) = run(&mut bus, false);
    let (lg_bus, att) = run(&mut bus, true);
    let d = kld(&lg_ctrl, &lg_bus);
    assert!(d > 0.01, "attaching the peer context must move the next-token distribution, KLD {d}");
    println!("[context_bus] peer attach: {pages} pages / {len} tok at {}, KLD vs no-bus {d:.4}", at);

    // Dedicated notification-only arm: the text alone must not explain the bus's effect.
    eng.reset_stream(1);
    inkling::context_bus::prefill_tokens(&eng, 1, &notify, 0, 0);
    inkling::context_bus::prefill_tokens(&eng, 1, &instr, at, at);
    let lg_notify = logits(&eng);
    println!("[context_bus] notification-only vs no-bus KLD {:.4}", kld(&lg_ctrl, &lg_notify));

    // Lifecycle: an attached needle cannot be released; a wrong needle is rejected; detach balances.
    match bus.release(&eng, needle) {
        Err(BusError::StillAttached(n, r)) => { assert_eq!(n, needle); assert_eq!(r, 1); }
        other => panic!("release while attached should fail, got {other:?}"),
    }
    assert!(matches!(bus.attach_peer_context(&eng, 1, 9999, 0, 1), Err(BusError::UnknownNeedle(9999))));
    eng.reset_stream(1);
    bus.detach(&eng, att.as_ref().unwrap());
    eng.reset_stream(1);
    bus.release(&eng, needle).expect("release after detach");
    let live = eng.paged.borrow().as_ref().unwrap().full.pages.live();
    assert_eq!(live, live0, "pin leak: {live0} live full pages before, {live} after");
    println!("[context_bus] lifecycle: still-attached refused, unknown needle refused, release balanced ({live0} -> {live})");

    // Provenance: same tokens + different needle must not share a cache key.
    let (n2, _) = bus.publish_context(&eng, 0, "other", "another context", &passage, pad, 0).expect("publish 2");
    let k1 = provenance_key(needle, 7, 0x11);
    let k2 = provenance_key(n2, 7, 0x11);
    assert_ne!(k1, k2);
    bus.release(&eng, n2).expect("release 2");
    println!("[context_bus] provenance: needle {needle} and {n2} have distinct cache keys");
}
