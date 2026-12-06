//! Shared-K/V context gates: publish a producer's page-aligned K/V, mount it in a second session at
//! a turn boundary, and check the pin/refcount/TTL lifecycle.
//!
//!   INK_PAGED_KV=1 ./tools/inkdev.sh test shared_kv --paged
//!
//! These are the properties the protocol promises:
//! - a mounted context moves the reader's distribution (it is content, not a marker);
//! - mounting shares the publisher's pages and never recomputes them (page identity, no copies);
//! - the context carries its own tokens, so a reader keys on what it actually reads;
//! - the sliding-window tail follows the aperture, and a `Zero`/`Header` control owns zero rows of
//!   its own (it cannot leak the real content through the window);
//! - release/expire are refcount balanced and a refused release does not poison the context.

use inkling::engine::{Engine, LoadOpts};
use inkling::paged::{PageBudget, KV_BLK};
use inkling::shared_kv::{self, Aperture, KvError, Publish, SharedKv};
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

fn live_pages(eng: &Engine) -> (usize, usize) {
    let pg = eng.paged.borrow();
    let p = pg.as_ref().unwrap();
    (p.full.pages.live(), p.swa.pages.live())
}

#[test]
#[ignore]
fn mount_and_lifecycle() {
    let eng = engine(3, 2048);
    let tk = Tokenizer::load(&eng.g);
    let pad = eng.pad_token();

    let raw = tk.encode(
        "The lighthouse keeper counted the boats every morning: four fishing boats, two ferries, \
         and on Thursdays a grey supply ship that never sounded its horn. He logged the weather, \
         the tide and the number of crates on the pier, and he wrote the same three lines in the \
         same order every day, because the harbour office in the capital read them in that order.", true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    let passage = &raw[..aligned];
    assert!(passage.len() >= 2 * KV_BLK, "passage must span two pages");

    // producer: the rows the context is made of
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, passage, 0, 0);
    let (live0, _) = live_pages(&eng);

    let mut kv = SharedKv::new();
    let id = kv.publish(&eng, 0, passage, 0, aligned, "keeper", "the daily boat count", 0, Publish::Share, true)
        .expect("publish");
    let ctx = kv.get(id).unwrap().clone();
    assert_eq!(ctx.tokens, passage, "the context carries the tokens its rows were computed from");
    assert_eq!(ctx.pages(), aligned / KV_BLK);
    assert!(ctx.notice().contains("keeper"));
    assert!(!ctx.cs().is_empty(), "a published context carries its conv seam");

    // reader: its own notification text, then the context, then its instruction
    let mut notify = tk.encode(&ctx.notice(), true);
    while notify.len() % KV_BLK != 0 { notify.push(pad); }
    let at = notify.len();
    let instr = tk.encode("How many boats did the keeper count on a normal day? Answer with a number.", true);

    // `(logits, mount, full pages before the mount, full pages after it)`
    let run = |kv: &mut SharedKv, reader: usize, aperture: Aperture, with_ctx: bool|
        -> (Vec<f32>, Option<shared_kv::Mount>, (usize, usize)) {
        eng.reset_stream(reader);
        shared_kv::prefill_stream(&eng, reader, &notify, 0, 0);
        let live_before = live_pages(&eng).0;
        let m = if with_ctx {
            let m = kv.attach(&eng, reader, id, at, 1, aperture).expect("attach");
            assert_eq!(m.at, at);
            shared_kv::assert_mounted_dense(&eng, &m).unwrap_or_else(|e| panic!("admission: {e}"));
            Some(m)
        } else { None };
        let live_after = live_pages(&eng).0;
        let start = if with_ctx { at + aligned } else { at };
        shared_kv::prefill_stream(&eng, reader, &instr, start, 0);
        let lg = logits(&eng);
        let pos = start + instr.len() - 1;
        // a far mount leaves the context's window rows to the reader: the 40 sliding-window layers
        // read only what the stream wrote, so the window is dense from the instruction on
        let min_kpos = if aperture == Aperture::Far { start } else { 0 };
        shared_kv::assert_dense(&eng, reader, pos, min_kpos).unwrap_or_else(|e| panic!("density: {e}"));
        (lg, m, (live_before, live_after))
    };

    let (lg_ctrl, _, _) = run(&mut kv, 1, Aperture::Near, false);
    let (lg_near, m, live) = run(&mut kv, 1, Aperture::Near, true);
    assert_eq!(live.0, live.1, "mounting allocated full pages: {} -> {}", live.0, live.1);
    let d_near = kld(&lg_ctrl, &lg_near);
    assert!(d_near > 0.01, "mounting the context must move the next-token distribution, KLD {d_near}");

    // sharing, not recomputing: the reader's pages ARE the publisher's pages
    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        for (k, &pid) in ctx.full().iter().enumerate() {
            let mapped = p.seqs[1].full.entries[p.seqs[1].full.index_of(at / KV_BLK + k)];
            assert_eq!(mapped, pid, "reader page {k} is not the publisher's page");
        }
    }

    // the near aperture maps the context's own window; the far one maps full pages only
    let (lg_far, far_m, far_live) = run(&mut kv, 2, Aperture::Far, true);
    let far_m = far_m.unwrap();
    assert_eq!(far_live.0, far_live.1, "far mount allocated full pages");
    assert_eq!(far_m.refs.iter().filter(|r| r.0 == 0).count(), 0,
               "far aperture must not map sliding-window pages");
    kv.detach(&eng, &far_m);
    let near_swa = m.as_ref().unwrap().refs.iter().filter(|r| r.0 == 0).count();
    assert!(near_swa > 0 && near_swa <= 32, "near mount must expose {near_swa} window pages");
    println!("[shared_kv] mount: {} tok / {} pages at p0={at}, {near_swa} window pages, KLD vs no-mount near {d_near:.4} far {:.4}",
             ctx.tokens.len(), ctx.pages(), kld(&lg_ctrl, &lg_far));

    // lifecycle: release drops the publisher's lease and leaves the live mounts alone
    kv.release(&eng, id).expect("releasing a mounted context succeeds");
    assert_eq!(kv.live(), 1, "a mounted context survives its lease");
    assert!(matches!(kv.release(&eng, id), Err(KvError::AlreadyReleased(n)) if n == id));
    assert!(matches!(kv.attach(&eng, 1, 9999, 0, 1, Aperture::Near), Err(KvError::UnknownCtx(9999))));
    assert_eq!(kv.live(), 1, "a released context is still mountable");
    kv.detach(&eng, m.as_ref().unwrap());
    // the last detach frees it, lease or no lease
    assert_eq!(kv.live(), 0, "the last detach must free the context");
    eng.reset_stream(1);
    eng.reset_stream(2);
    let live = live_pages(&eng).0;
    assert_eq!(live, live0, "pin leak: {live0} live full pages before, {live} after");
    println!("[shared_kv] lifecycle: lease dropped with a live mount, unknown id refused, last detach frees ({live0} -> {live})");
}

#[test]
#[ignore]
fn zero_control_owns_zero_rows() {
    let eng = engine(2, 1024);
    let tk = Tokenizer::load(&eng.g);
    let raw = tk.encode(
        "The harbour master logs every arrival: the ferry at six, the trawler fleet at seven, \
         and the mail boat whenever the weather allows. He notes the tide, the wind and the state \
         of the outer buoy, and he files the sheet with the customs office before the last ferry \
         leaves, because a missing sheet costs the harbour a fine and an argument.", true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    let passage = &raw[..aligned];
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, passage, 0, 0);

    let mut kv = SharedKv::new();
    let real = kv.publish(&eng, 0, passage, 0, aligned, "harbour", "", 0, Publish::Share, true).expect("publish real");
    let zero = kv.publish(&eng, 0, passage, 0, aligned, "harbour", "", 0, Publish::Zero, true).expect("publish zero");
    let (r, z) = (kv.get(real).unwrap().clone(), kv.get(zero).unwrap().clone());

    assert_eq!(z.tokens, r.tokens, "a control keeps the same token vector and page layout");
    assert_eq!(z.pages(), r.pages());
    assert!(z.cs().iter().all(|&b| b == 0), "the content-free arm has a zero conv seam");
    assert_eq!(z.swa().len(), r.swa().len(), "the content-free arm still owns a window");
    for &(_, zpid) in z.swa() {
        assert!(!r.swa().iter().any(|&(_, rpid)| rpid == zpid), "zero arm shares a real window page");
    }
    for &zpid in z.full() {
        assert!(!r.full().contains(&zpid), "zero arm shares a real full page");
    }
    println!("[shared_kv] zero control: {} pages, {} window pages, all private", z.pages(), z.swa().len());

    kv.release(&eng, zero).expect("release zero");
    kv.release(&eng, real).expect("release real");
}

#[test]
#[ignore]
fn ttl_frees_only_unattached() {
    let eng = engine(2, 1024);
    let tk = Tokenizer::load(&eng.g);
    let raw = tk.encode(
        "Two pumps ran all night and by morning the lower field was dry again. The water had come \
         up through the old drain, under the hedge and across the lane, and it had taken the seed \
         with it, so the men walked the boundary at first light and marked every place the drain \
         had given way, one stake at each break.", true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    let passage = &raw[..aligned];
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, passage, 0, 0);

    let mut kv = SharedKv::new();
    // A `Copy` owns private pages, so it is a distinct span even with the same tokens.
    let a = kv.publish(&eng, 0, passage, 0, aligned, "pump", "", 1, Publish::Share, false).expect("publish a");
    let b = kv.publish(&eng, 0, passage, 0, aligned, "pump", "", 1, Publish::Copy, false).expect("publish b");
    assert_ne!(a, b, "a private copy is a different span (different pids)");
    let m = kv.attach(&eng, 1, b, 0, 1, Aperture::Far).expect("attach b");

    let now = u64::MAX;
    let freed = kv.expire(&eng, now);
    assert_eq!(freed, vec![a], "only the unattached context may expire");
    assert!(kv.get(a).is_none() && kv.get(b).is_some());
    kv.detach(&eng, &m);
    assert_eq!(kv.expire(&eng, now), vec![b], "the detached context expires next tick");
    assert_eq!(kv.live(), 0);
    println!("[shared_kv] ttl: unattached expired, attached spared, then freed after detach");
}

/// A span's rows are a function of the *whole* prefix, not of its own tokens (NoPE removes the
/// position, not the history). So mounting a span at a mid-prompt offset is an injection, not a
/// recompute: this measures how far it moves the next-token distribution.
#[test]
#[ignore]
fn mid_prompt_mount_is_an_injection_not_a_recompute() {
    let eng = engine(3, 1024);
    let chat: Vec<u32> = (0..64).map(|i| 1000 + i).collect();      // 2 pages of "conversation"
    let doc: Vec<u32> = (0..96).map(|i| 20_000 + i).collect();     // 3 pages of "document"
    let tail: Vec<u32> = (0..48).map(|i| 30_000 + i).collect();
    let at = chat.len();

    // producer: the document on its own, so its rows are computed with no chat prefix
    eng.reset_stream(2);
    shared_kv::prefill_stream(&eng, 2, &doc, 0, 0);
    let mut kv = SharedKv::new();
    let id = kv.publish(&eng, 2, &doc, 0, doc.len(), "doc", "", 0, Publish::Share, false).expect("publish");

    // baseline: every token computed in place, in order
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &chat, 0, 0);
    shared_kv::prefill_stream(&eng, 0, &doc, at, 0);
    shared_kv::prefill_stream(&eng, 0, &tail, at + doc.len(), 0);
    let l_ref = logits(&eng);

    // injected: the document's rows mounted where the prompt wants them
    eng.reset_stream(1);
    shared_kv::prefill_stream(&eng, 1, &chat, 0, 0);
    let m = kv.attach(&eng, 1, id, at, 1, Aperture::Near).expect("attach");
    shared_kv::prefill_stream(&eng, 1, &tail, at + doc.len(), 0);
    let l_inj = logits(&eng);
    shared_kv::assert_dense(&eng, 1, at + doc.len() + tail.len() - 1, 0).expect("density");

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let max_abs = l_ref.iter().zip(&l_inj).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let d = kld(&l_ref, &l_inj);
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    println!("[shared_kv] mid-prompt mount of {} tokens: bitwise equal {}, max |dlogit| {:.4}, KLD {:.4}, argmax {} vs {}",
             doc.len(), bits(&l_ref) == bits(&l_inj), max_abs, d, argmax(&l_ref), argmax(&l_inj));
    kv.detach(&eng, &m);
    kv.release(&eng, id).expect("release");
    assert_eq!(kv.live(), 0);
}

/// A mount that stops short of its span's tail has no seam: the store replays the range's last
/// tokens with the full-attention writes skipped, so the reader continues with the window and conv
/// state those tokens produce. Where the mounted rows were computed under the reader's own prefix,
/// the continuation is a from-scratch prefill bit for bit; a range longer than the window is the
/// bounded replay (its floor rises), a `Far` mount carries no window, and a control has no rows
/// to replay.
#[test]
#[ignore]
fn a_mid_range_mount_replays_its_window() {
    let eng = engine(3, 4096);
    let tk = Tokenizer::load(&eng.g);
    let text = "The lighthouse keeper counted the boats every morning: four fishing boats, two \
                ferries, and on Thursdays a grey supply ship that never sounded its horn. He logged \
                the weather, the tide and the number of crates on the pier, and he wrote the same \
                three lines in the same order every day, because the harbour office in the capital \
                read them in that order. ";
    let mut raw = Vec::new();
    while raw.len() < 36 * KV_BLK { raw.extend(tk.encode(text, true)); }
    let passage = &raw[..(raw.len() / KV_BLK) * KV_BLK];
    assert!(passage.len() >= 36 * KV_BLK, "fixture must outlast a window: {} tokens", passage.len());
    let chat: Vec<u32> = (0..64).map(|i| 1000 + i).collect();
    let instr = tk.encode("How many boats did the keeper count on a normal day? Answer with a number.", true);
    let base_pages = live_pages(&eng);

    // producer: the passage behind the chat, so pages 2.. of the span were computed under the
    // reader's own prefix
    let mut src = chat.clone();
    src.extend_from_slice(passage);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &src, 0, 0);
    let mut kv = SharedKv::new();
    let id = kv.publish(&eng, 0, &src, 0, src.len(), "keeper", "the daily boat count", 0, Publish::Share, true)
        .expect("publish");

    // reference: every token computed in place
    eng.reset_stream(2);
    shared_kv::prefill_stream(&eng, 2, &chat, 0, 0);
    shared_kv::prefill_stream(&eng, 2, &passage[..2 * KV_BLK], chat.len(), 0);
    shared_kv::prefill_stream(&eng, 2, &instr, chat.len() + 2 * KV_BLK, 0);
    let l_ref = logits(&eng);

    // reader: the chat, then pages 2..4 of the span (not its tail), then the instruction
    eng.reset_stream(1);
    shared_kv::prefill_stream(&eng, 1, &chat, 0, 0);
    let live_before = live_pages(&eng);
    let m = kv.attach_range(&eng, 1, id, 2, 2, chat.len(), 1, Aperture::Near).expect("mid-range attach");
    assert!(!m.tail && !m.seam, "a mid-range mount carries no seam");
    assert_eq!(m.replay, 2 * KV_BLK, "the whole range is replayed when it fits a window");
    let live_after = live_pages(&eng);
    assert_eq!(live_after.0, live_before.0, "the replay writes sliding-window pages only");
    let replay_swa = live_after.1 - live_before.1;
    assert!(replay_swa > 0 && replay_swa <= 2, "a 64-token replay writes its own pages, got {replay_swa}");
    shared_kv::prefill_stream(&eng, 1, &instr, chat.len() + 2 * KV_BLK, 0);
    let l_mid = logits(&eng);
    shared_kv::assert_dense(&eng, 1, chat.len() + 2 * KV_BLK + instr.len() - 1, 0).expect("density");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&l_ref), bits(&l_mid), "a mid-range mount under the same prefix must continue exactly");
    assert_eq!(eng.swa_min_kpos(1), 0, "a replay that covers its range leaves the floor alone");
    kv.detach(&eng, &m);

    // a range longer than a window: the replay is bounded, the floor rises to its start, and the
    // continuation is the bounded replay (close to, not equal to, a from-scratch prefill)
    eng.reset_stream(1);
    let m = kv.attach_range(&eng, 1, id, 0, 33, 0, 1, Aperture::Near).expect("long mid-range attach");
    assert_eq!(m.replay, inkling::engine::EXT);
    assert_eq!(eng.swa_min_kpos(1), 33 * KV_BLK - inkling::engine::EXT);
    shared_kv::prefill_stream(&eng, 1, &instr, 33 * KV_BLK, eng.swa_min_kpos(1));
    let l_long = logits(&eng);
    eng.reset_stream(2);
    shared_kv::prefill_stream(&eng, 2, &src[..33 * KV_BLK], 0, 0);
    shared_kv::prefill_stream(&eng, 2, &instr, 33 * KV_BLK, 0);
    let d = kld(&logits(&eng), &l_long);
    println!("[shared_kv] mid-range mount: 64 tok under the same prefix bit-exact; 1056 tok bounded replay KLD {d:.4}, replayed {} SWA pages for 64 tok", replay_swa);
    // a sanity bound, not a precision claim: without the window the instruction attends nothing
    assert!(d < 0.05, "a bounded replay must stay close to a from-scratch prefill, KLD {d}");
    kv.detach(&eng, &m);

    // the far aperture carries no window and replays nothing; a control has no rows to replay
    let far = kv.attach_range(&eng, 1, id, 2, 2, 0, 1, Aperture::Far).expect("far mid-range attach");
    assert_eq!((far.tail, far.replay), (false, 0));
    assert_eq!(far.refs.iter().filter(|r| r.0 == 0).count(), 0, "a far mount maps no sliding-window page");
    kv.detach(&eng, &far);
    let zero = kv.publish(&eng, 0, &src, 0, src.len(), "keeper", "", 0, Publish::Zero, true).expect("publish zero");
    assert!(matches!(kv.attach_range(&eng, 1, zero, 2, 2, 0, 1, Aperture::Near), Err(KvError::MidRangeControl(z)) if z == zero));
    kv.release(&eng, zero).expect("release zero");

    // the range twice over: the replay covers the second copy, and the stream's tokens are the
    // range's (the span's, from `from_page`), where a later think state or decode reads them
    eng.reset_stream(1);
    let twice = kv.attach_range(&eng, 1, id, 2, 2, 0, 2, Aperture::Near).expect("gain-2 mid-range attach");
    assert_eq!(twice.replay, 4 * KV_BLK);
    assert_eq!((eng.token_at_on(1, 0), eng.token_at_on(1, 2 * KV_BLK)), (src[2 * KV_BLK], src[2 * KV_BLK]));
    assert_eq!(eng.token_at_on(1, KV_BLK), src[3 * KV_BLK], "the second page of the range, not of the span");
    shared_kv::prefill_stream(&eng, 1, &instr, 4 * KV_BLK, 0);
    shared_kv::assert_dense(&eng, 1, 4 * KV_BLK + instr.len() - 1, 0).expect("density after a gain-2 mount");
    kv.detach(&eng, &twice);

    kv.release(&eng, id).expect("release");
    eng.reset_stream(0);
    eng.reset_stream(1);
    eng.reset_stream(2);
    assert_eq!(live_pages(&eng), base_pages, "a replayed mount leaked pages");
}

/// A context can be edited: replace a span, keep everything that survived, publish the result as a
/// new context, and the edited rows must match what a full prefill of the new tokens produces.
#[test]
#[ignore]
fn edit_a_context_and_keep_the_survivors() {
    use inkling::scr::ScrConfig;
    let eng = engine(3, 2048);
    let mut kv = SharedKv::new();
    let head: Vec<u32> = (0..200).map(|i| 40_000 + i).collect();
    let mid: Vec<u32> = (0..64).map(|i| 20_000 + i).collect();
    let new_mid: Vec<u32> = (0..64).map(|i| 30_000 + i).collect();
    let total = 1408usize;   // page aligned
    let suffix: Vec<u32> = (0..total - head.len() - mid.len()).map(|i| 50_000 + i as u32).collect();
    let mut old_tokens = head.clone();
    old_tokens.extend_from_slice(&mid);
    old_tokens.extend_from_slice(&suffix);
    let mut want = head.clone();
    want.extend_from_slice(&new_mid);
    want.extend_from_slice(&suffix);

    let base_pages = live_pages(&eng);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, &old_tokens, 0, 0);
    let a = kv.publish(&eng, 0, &old_tokens, 0, old_tokens.len(), "agent", "before", 0, Publish::Share, true)
        .expect("publish A");
    let live_after_publish = live_pages(&eng);

    let cfg = ScrConfig { repair_w: 2 * KV_BLK, swa_replay: usize::MAX, ..Default::default() };
    let b = kv.edit(&eng, 2, a, head.len(), mid.len(), &new_mid, "agent", "after", 0, cfg)
        .expect("edit A");
    let ctx = kv.get(b).unwrap().clone();
    assert_eq!(ctx.tokens, want, "the edited context holds the new token sequence");
    assert_eq!(ctx.tokens.len(), old_tokens.len());
    assert_eq!(ctx.tokens.len() % inkling::paged::KV_BLK, 0);
    {
        let after = kv.get(a).unwrap();
        assert_eq!(after.tokens, old_tokens, "the original context is untouched");
        assert_eq!(after.refcount(), 1, "the original keeps its own lease");
    }

    // the edited context's rows must equal a from-scratch prefill of the same tokens
    eng.reset_stream(1);
    shared_kv::prefill_stream(&eng, 1, &want, 0, 0);
    let m = kv.attach(&eng, 2, b, 0, 1, Aperture::Near).expect("attach B");
    let full_slots: Vec<usize> = (0..eng.slot_kind.len()).filter(|&s| !eng.slot_kind[s].0).collect();
    let row = |seq: usize, slot: usize, pos: usize| -> Vec<u8> {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        let (_, i) = eng.slot_kind[slot];
        let pid = p.seqs[seq].full.entry(pos / KV_BLK);
        let mut v = Vec::new();
        for which in 0..2 {
            for g in 0..inkling::engine::NKV {
                let el = inkling::paged::row_elems(p.full.n_pages, pid, i, which, g, pos % KV_BLK);
                v.extend(p.full.buf.read_range::<u8>(el * p.full.kvb, inkling::engine::HD * p.full.kvb));
            }
        }
        v
    };
    let mut differ = 0;
    let mut total = 0;
    for pos in head.len()..head.len() + mid.len() {
        for &slot in &full_slots {
            total += 1;
            if row(2, slot, pos) != row(1, slot, pos) { differ += 1; }
        }
    }
    println!("[shared_kv] edit: {} -> {} tok, reused {}/{}; recomputed rows differing {differ}/{total}; live pages {live_after_publish:?} -> {:?}",
             old_tokens.len(), ctx.tokens.len(), ctx.tokens.len() - (mid.len() + 2 * KV_BLK), ctx.tokens.len(), live_pages(&eng));
    assert_eq!(differ, 0, "edited rows do not match a full prefill");
    kv.detach(&eng, &m);
    kv.release(&eng, a).expect("release A");
    kv.release(&eng, b).expect("release B");
    eng.reset_stream(0);
    eng.reset_stream(1);
    eng.reset_stream(2);
    assert_eq!(live_pages(&eng), base_pages, "editing leaked pages");
}

/// Identity is the pages: publishing the same live range twice returns the same entry and adds no
/// pages; a private copy, a control, or a different stream's pages is a different entry.
#[test]
#[ignore]
fn publishing_the_same_content_interns_it() {
    let eng = engine(2, 1024);
    let tk = Tokenizer::load(&eng.g);
    let raw = tk.encode(
        &"The harbour master logs every arrival: the ferry at six, the trawler fleet at seven, and \
          the mail boat whenever the weather allows. ".repeat(2), true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    assert!(aligned >= KV_BLK, "text must span a page");
    let toks = &raw[..aligned];
    let base = live_pages(&eng);
    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, toks, 0, 0);

    let mut kv = SharedKv::new();
    let a = kv.publish(&eng, 0, toks, 0, aligned, "harbour", "", 0, Publish::Share, true).expect("publish a");
    let after_a = live_pages(&eng);
    let b = kv.publish(&eng, 0, toks, 0, aligned, "harbour", "", 0, Publish::Share, true).expect("publish b");
    assert_eq!(a, b, "identical content must intern to one entry");
    assert_eq!(live_pages(&eng), after_a, "interning must not add pages");
    assert_eq!(kv.get(a).unwrap().refcount(), 2, "both publishes hold a claim");
    assert_eq!(kv.live(), 1);

    let c = kv.publish(&eng, 0, toks, 0, aligned, "harbour", "", 0, Publish::Copy, true).expect("publish copy");
    assert_ne!(c, a, "a private copy allocates new pids, so it is a different entry");
    let z = kv.publish(&eng, 0, toks, 0, aligned, "harbour", "", 0, Publish::Zero, true).expect("publish zero");
    assert_ne!(z, a, "a control is a different entry");
    assert_eq!(kv.live(), 3);
    let full = kv.get(a).unwrap().full();
    assert_eq!(kv.find_by_pages(&full, Publish::Share).map(|e| e.id), Some(a), "lookup by pages");

    kv.release(&eng, a).expect("release a");
    kv.release(&eng, b).expect("release b");
    kv.release(&eng, c).expect("release c");
    kv.release(&eng, z).expect("release zero");
    eng.reset_stream(0);
    assert_eq!(live_pages(&eng), base, "pages leaked");
    println!("[shared_kv] interning: same pids -> one entry, no pages; copy/control/other pages -> new");
}

/// Residency is a tier of a span, not a new span. Publishing a private copy, demoting it to host
/// RAM and mounting it again must keep the id and lease and reproduce the same continuation.
#[test]
#[ignore]
fn demote_to_host_and_promote_on_mount() {
    use inkling::kv_native::Tier;

    let eng = engine(2, 2048);
    let tk = Tokenizer::load(&eng.g);
    let raw = tk.encode(
        &"The ferry leaves the harbour at dawn and returns before the lamps are lit. ".repeat(4), true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    assert!(aligned >= 2 * KV_BLK);
    let passage = &raw[..aligned];

    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, passage, 0, 0);
    let base = live_pages(&eng);
    let mut kv = SharedKv::new();
    let id = kv.publish(&eng, 0, passage, 0, aligned, "ferry", "", 0, Publish::Copy, true).expect("publish copy");
    let resident = live_pages(&eng);
    assert!(resident.0 > base.0, "a private copy owns VRAM pages before demotion");
    assert_eq!(kv.get(id).unwrap().tier(), Tier::Vram);

    let instr = tk.encode("When does the ferry return?", true);
    let run = |kv: &mut SharedKv| -> Vec<f32> {
        eng.reset_stream(1);
        let m = kv.attach(&eng, 1, id, 0, 1, Aperture::Near).expect("attach");
        shared_kv::assert_mounted_dense(&eng, &m).unwrap();
        shared_kv::prefill_stream(&eng, 1, &instr, aligned, 0);
        let lg = logits(&eng);
        kv.detach(&eng, &m);
        lg
    };
    let vram = run(&mut kv);
    // The test reader's own instruction page is not part of the span; retire it before measuring.
    eng.reset_stream(1);

    kv.demote(&eng, id).expect("demote to host");
    assert_eq!(kv.get(id).unwrap().tier(), Tier::Host, "demotion changes tier, not identity");
    assert_eq!(kv.get(id).unwrap().leases(), 1, "the lease survives demotion");
    assert_eq!(kv.get(id).unwrap().refcount(), 1, "no mount was held");
    assert_eq!(live_pages(&eng), base, "demotion releases the copy's VRAM pages");

    let promoted = run(&mut kv);
    assert_eq!(vram, promoted, "a demoted span must promote in place without changing rows");
    assert_eq!(kv.get(id).unwrap().tier(), Tier::Vram, "mount promotes the span");
    kv.release(&eng, id).expect("release after promotion");
    eng.reset_stream(1);
    eng.reset_stream(0);
    assert_eq!(live_pages(&eng), (0, 0), "promotion leaked pages");
    println!("[shared_kv] demote/promote: id {id} kept its lease and continuation across tiers");
}

/// Full 3-tier residency round-trip (`VRAM -> Host -> Disk -> VRAM`, plus `VRAM -> Disk -> release`),
/// verifying bit-exact logits after disk promotion, spill-file cleanup, zero page leaks, and real
/// `KvStats` counters.
#[test]
#[ignore]
fn demote_to_disk_and_promote_on_mount() {
    use inkling::kv_native::Tier;

    let eng = engine(2, 2048);
    let tk = Tokenizer::load(&eng.g);
    let raw = tk.encode(
        &"The lighthouse keeper trims the wick at dusk and records every ship in the ledger. ".repeat(4), true);
    let aligned = (raw.len() / KV_BLK) * KV_BLK;
    assert!(aligned >= 2 * KV_BLK);
    let passage = &raw[..aligned];

    eng.reset_stream(0);
    shared_kv::prefill_stream(&eng, 0, passage, 0, 0);
    let base = live_pages(&eng);
    let mut kv = SharedKv::new();
    let id = kv.publish(&eng, 0, passage, 0, aligned, "lighthouse", "ledger", 0, Publish::Copy, true)
        .expect("publish copy");
    let info_vram = kv.info(id).expect("vram info");
    assert_eq!(info_vram.tier, Tier::Vram);
    assert!(info_vram.bytes > 0 && info_vram.has_seam);

    let instr = tk.encode("When does the keeper trim the wick?", true);
    let run = |kv: &mut SharedKv| -> Vec<f32> {
        eng.reset_stream(1);
        let m = kv.attach(&eng, 1, id, 0, 1, Aperture::Near).expect("attach");
        shared_kv::assert_mounted_dense(&eng, &m).unwrap();
        shared_kv::prefill_stream(&eng, 1, &instr, aligned, 0);
        let lg = logits(&eng);
        kv.detach(&eng, &m);
        lg
    };
    let vram = run(&mut kv);
    eng.reset_stream(1);

    // VRAM -> Host -> Disk
    kv.demote_to(&eng, id, Tier::Host).expect("demote to host");
    assert_eq!(kv.info(id).unwrap().tier, Tier::Host);
    assert_eq!(live_pages(&eng), base, "host demotion releases VRAM pages");

    kv.demote_to(&eng, id, Tier::Disk).expect("demote host -> disk");
    let info_disk = kv.info(id).expect("disk info");
    assert_eq!(info_disk.tier, Tier::Disk);
    assert!(info_disk.bytes > 0 && info_disk.has_seam, "disk info must report bytes & seam: {info_disk:?}");
    assert_eq!(info_disk.leases, 1);
    assert_eq!(live_pages(&eng), base, "disk demotion holds zero VRAM pages");

    // Mount from Disk auto-promotes in-place to VRAM with bit-exact logits.
    let promoted = run(&mut kv);
    assert_eq!(vram, promoted, "disk-demoted span must promote in place without changing rows");
    assert_eq!(kv.info(id).unwrap().tier, Tier::Vram);
    eng.reset_stream(1);

    // Direct VRAM -> Disk -> rejected attach must keep span on Disk (no premature promote) and
    // increment `denied`; release from Disk cleans up spill file with zero page leaks.
    kv.demote_to(&eng, id, Tier::Disk).expect("demote vram -> disk");
    assert_eq!(kv.info(id).unwrap().tier, Tier::Disk);
    assert_eq!(live_pages(&eng), base);
    assert!(kv.attach(&eng, 1, id, 1, 1, Aperture::Near).is_err(), "unaligned attach must fail");
    assert_eq!(kv.info(id).unwrap().tier, Tier::Disk, "rejected attach must not promote from disk");
    kv.release(&eng, id).expect("release from disk");
    assert!(kv.info(id).is_none());

    // Regression: `by_pages` dedup seam upgrade (`seam: false` then `seam: true` on the same live
    // pages) must neither double-free nor leak SWA pages.
    let u0 = kv.publish(&eng, 0, passage, 0, aligned, "lighthouse", "no-seam", 0, Publish::Share, false)
        .expect("publish share without seam");
    let u1 = kv.publish(&eng, 0, passage, 0, aligned, "lighthouse", "with-seam", 0, Publish::Share, true)
        .expect("upgrade share with seam");
    assert_eq!(u0, u1, "same live pages must intern");
    assert!(kv.info(u0).unwrap().has_seam, "dedup upgrade must install seam");
    kv.release(&eng, u0).expect("release lease 1");
    kv.release(&eng, u1).expect("release lease 2");

    let st = kv.kv_stats();
    assert_eq!(st.published, 3);
    assert_eq!(st.copied, 1);
    assert_eq!(st.attached, 2);
    assert_eq!(st.detached, 2);
    assert_eq!(st.denied, 1);
    assert_eq!(st.released, 3);
    assert_eq!(st.live, 0);
    assert_eq!(st.attached_ctx, 0);

    eng.reset_stream(0);
    assert_eq!(live_pages(&eng), (0, 0), "disk demote/promote or seam upgrade leaked pages");
    println!("[shared_kv] disk tier round-trip + seam upgrade + KvStats verified ({} bytes on disk)", info_disk.bytes);
}
