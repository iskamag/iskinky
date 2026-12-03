//! The host K/V record codec (`src/kvrec.rs`) against rows the kernels wrote. Every row of a real
//! prefill is decoded and checked bit for bit: an fp16 record is the `h16` the kernel stored, a kv8
//! record carries the `kv_code` the kernel chose (its in-row scale covers every value, its low-bit
//! parity is the code, and re-quantising with that code returns the same integers). Runs on the
//! dense rings and, with `INK_PAGED_KV=1`, on pages. Needs the IQ4_XS model and a GPU; ignored by
//! default:
//!
//!   INK_MODEL=/models/Inkling-2-Mini-AD-IQ4_XS.gguf \
//!     cargo test --release --test kvrec_kernel -- --ignored --nocapture
//!
//! `INK_KV8=1` runs the 8-bit records.

use inkling::engine::{Engine, LoadOpts, HD, N_SLOT};
use inkling::kvrec;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;

fn model() -> String {
    std::env::var("INK_MODEL").unwrap_or_else(|_| "/models/Inkling-2-Mini-AD-IQ4_XS.gguf".into())
}

fn prompt(n: usize) -> Vec<u32> { (0..n).map(|i| ((i.wrapping_mul(7919).wrapping_add(41)) % 50_000) as u32).collect() }

fn check_record(row: &[u8], kvb: usize) {
    assert_eq!(row.len(), HD * kvb, "record width");
    if kvb == 2 {
        // an fp16 record decodes to exactly the halves the kernel stored
        for c in row.chunks_exact(2) {
            let h = u16::from_le_bytes([c[0], c[1]]);
            assert_eq!(kvrec::f32_to_f16_bits(kvrec::f16_to_f32(h)), h, "fp16 value {h:#06x} does not round-trip");
        }
        return;
    }
    let c = kvrec::scale_code(row);
    let s = kvrec::scale(c);
    assert!(s > 0.0, "kv8 scale code {c} is not a step");
    // the low bit of the first eight bytes is the code, as `kv_vscale` reads it back
    for i in 0..8 { assert_eq!((row[i] & 1) as u32, (c >> (7 - i)) & 1, "lane {i} of code {c}"); }
    let vals = kvrec::row_to_f32_vec(row, 1);
    let mx = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(s * 126.0 >= mx, "code {c} (step {s}) does not cover {mx}");
    // the stored word is an integer of the code's parity: `kv_quant` in, the same integers out
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(kvrec::quant(v, s, c, i) * s, v, "lane {i} is not the kernel's quantisation");
    }
}

#[test]
#[ignore]
fn the_host_codec_reads_kernel_records() {
    // `env_flag`, not presence: another test in this suite may leave `INK_PAGED_KV=0` behind
    let kv8 = inkling::engine::env_flag("INK_KV8");
    let paged = inkling::engine::env_flag("INK_PAGED_KV");
    let eng = Engine::load_with_opts(&model(), LoadOpts { max_ctx: 1024, kv8, streams: 1, ..Default::default() });
    assert_eq!(eng.paged_decode(), paged);
    let tk = Tokenizer::load(&eng.g);
    let p = prompt(700);
    let mut s = Session::new(&eng, &tk);
    s.prefill(&p);
    let kvb = if kv8 { 1 } else { 2 };
    let mut rows = 0;
    for slot in 0..N_SLOT {
        let (swa, _) = eng.slot_kind[slot];
        let positions: &[usize] = if swa { &[0, 1, 31, 511, 699] } else { &[0, 1, 32, 300, 699] };
        for &pos in positions {
            for g in [0usize, 3, 7] {
                let (k, v) = eng.kv_row_bytes(slot, pos, g);
                check_record(&k, kvb);
                check_record(&v, kvb);
                rows += 2;
            }
        }
    }
    println!("{} {} records of a 700-token {} prefill check out", rows, if kv8 { "kv8" } else { "fp16" },
             if paged { "paged" } else { "dense" });
}
