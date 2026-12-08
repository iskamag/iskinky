use std::io::Cursor;

use crate::json::parse_json;
use crate::kv_native::Step;
use super::generation::StopWindow;
use super::parse::{parse_contexts, parse_embd, parse_kv_steps, parse_u64_strict};
use super::types::ServeHttpCfg;
use super::{drain_valid_utf8, read_chunked_body};

#[test]
fn chunked_body_rejects_usize_overflow_without_panicking() {
    let payload = b"1\r\nA\r\nffffffffffffffff\r\n";
    let mut cur = Cursor::new(&payload[..]);
    assert!(read_chunked_body(&mut cur, 1024).is_err());
}

#[test]
fn drain_valid_utf8_preserves_split_multibyte_codepoints() {
    let emoji = "🦊こんにちは";
    let raw = emoji.as_bytes();
    let mut buf = Vec::new();
    let mut out = String::new();
    for &b in raw {
        buf.push(b);
        drain_valid_utf8(&mut buf, &mut out, false);
    }
    assert_eq!(out, emoji);
    assert!(buf.is_empty());
}

#[test]
fn a_kv_request_parses_writes_pads_and_span_maps_without_text() {
    let json = parse_json(r#"{"steps":[{"write":[1,2,3]},{"pad":29},{"map":{"id":7,"from_page":2,"pages":0}}]}"#).unwrap();
    assert_eq!(parse_kv_steps(&json).unwrap(), vec![
        Step::Write(vec![1, 2, 3]),
        Step::Pad(29),
        Step::Map { id: 7, from_page: 2, pages: 0 },
    ]);
    assert!(parse_kv_steps(&parse_json(r#"{"steps":[{"pad":0}]}"#).unwrap()).is_err());
    assert!(parse_kv_steps(&parse_json(r#"{"steps":[{"pad":-4}]}"#).unwrap()).is_err());
    assert!(parse_kv_steps(&parse_json(r#"{"steps":[{"write":[1],"pad":31}]}"#).unwrap()).is_err());
}

#[test]
fn a_kv_request_refuses_steps_that_are_not_writes_or_maps() {
    let json = parse_json(r#"{"steps":[{"text":"hello"}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[4294967296]}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[-1]}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[1.5]}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"map":{"from_page":0}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"map":{"id":-5}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"map":{"id":7,"from_page":-1}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[1],"map":{"id":7}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
}

#[test]
fn strict_u64_and_contexts_reject_negatives_and_fractions() {
    assert!(parse_u64_strict(&parse_json("-1").unwrap(), "id").is_err());
    assert!(parse_u64_strict(&parse_json("1.5").unwrap(), "id").is_err());
    assert!(parse_u64_strict(&parse_json("18446744073709551616").unwrap(), "id").is_err());
    assert_eq!(parse_u64_strict(&parse_json("42").unwrap(), "id").unwrap(), 42);
    let bad = parse_json(r#"{"contexts":[{"id":1,"at":-32}]}"#).unwrap();
    assert!(parse_contexts(&bad).is_err());
}

#[test]
fn top_level_encoder_fp_is_honored_in_parse_embd() {
    let vecs = vec!["0.0"; crate::engine::E].join(",");
    let body = format!(r#"{{"encoder_fp":"smoke-encoder","embd":[{{"pos":0,"vectors":[{vecs}]}}]}}"#);
    let json = parse_json(&body).unwrap();
    let cfg = ServeHttpCfg {
        port: 0, max_batch: 1, default_temp: 0.0, default_top_k: 1, default_top_p: 1.0,
        default_effort: "none".into(), default_system: String::new(), base_seed: 0,
        prefix_sharing: false, chunk_reuse: false, stitch_pad: false, chunk_swa_replay: 0, host_cache_mib: 0,
        ikv_paths: Vec::new(), cpu_offload: false, spec: Default::default(),
        model_id: "m".into(), vision: None,
    };
    let (rows, fp) = parse_embd(&json, &cfg).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(fp, "smoke-encoder");
}

#[test]
fn stop_window_holds_back_split_stop_sequences_and_flushes_cleanly() {
    let stops = vec!["STOP".to_string()];
    let mut w = StopWindow::new(&stops);
    let mut out = String::new();
    for piece in ["hello ", "ST", "OP", " trailing"] {
        out.push_str(w.push(piece));
        if w.hit { break; }
    }
    assert!(w.hit);
    assert_eq!(out, "hello ");

    let mut w2 = StopWindow::new(&stops);
    let mut out2 = String::new();
    for piece in ["hello ", "ST", "AY"] {
        out2.push_str(w2.push(piece));
    }
    out2.push_str(w2.flush());
    assert!(!w2.hit);
    assert_eq!(out2, "hello STAY");

    // Empty stop list: `push` returns the full piece immediately and `flush` returns empty.
    let mut w3 = StopWindow::new(&[]);
    assert_eq!(w3.push("tail"), "tail");
    assert_eq!(w3.flush(), "");
}

#[test]
fn routes_are_typed_and_prefix_paths_are_parsed_once() {
    use super::routes::{Get, Post, Route};
    assert!(matches!(Route::parse("OPTIONS", "/anything"), Route::Options));
    assert!(matches!(Route::parse("GET", "/health"), Route::Get(Get::Health)));
    assert!(matches!(Route::parse("GET", "/kv/42"), Route::Get(Get::KvInfo(42))));
    assert!(matches!(Route::parse("GET", "/kv/no"), Route::NotFound));
    assert!(matches!(Route::parse("POST", "/v1/kv/publish"), Route::Post(Post::KvPublish)));
    assert!(matches!(Route::parse("POST", "/v1/kv/forget"), Route::Post(Post::KvForget)));
    assert!(matches!(Route::parse("POST", "/v1/tokenize"), Route::Post(Post::Tokenize)));
    assert!(matches!(Route::parse("POST", "/tokenize"), Route::Post(Post::Tokenize)));
    assert!(matches!(Route::parse("POST", "/v1/detokenize"), Route::Post(Post::Detokenize)));
    assert!(matches!(Route::parse("POST", "/detokenize"), Route::Post(Post::Detokenize)));
    assert!(matches!(Route::parse("POST", "/v1/chat/completions"), Route::Post(Post::ChatCompletions)));
    assert!(matches!(Route::parse("POST", "/generate"), Route::Post(Post::TextGenerate)));
    assert!(matches!(Route::parse("POST", "/v1/completions"), Route::Post(Post::TextGenerate)));
    assert!(matches!(Route::parse("PUT", "/health"), Route::NotFound));
    assert!(matches!(Route::parse("GET", "/v1/kv/publish"), Route::NotFound));
}
