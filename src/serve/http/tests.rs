use std::io::Cursor;

use crate::json::parse_json;
use super::{drain_valid_utf8, read_chunked_body};
use super::parse::{parse_kv_steps, KvStep};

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
fn a_kv_request_parses_writes_and_span_maps_without_text() {
    let json = parse_json(r#"{"steps":[{"write":[1,2,3]},{"map":{"id":7,"from_page":2,"pages":0}}]}"#).unwrap();
    assert_eq!(parse_kv_steps(&json).unwrap(), vec![
        KvStep::Write(vec![1, 2, 3]),
        KvStep::Map { id: 7, from_page: 2, pages: 0 },
    ]);
}

#[test]
fn a_kv_request_refuses_steps_that_are_not_writes_or_maps() {
    let json = parse_json(r#"{"steps":[{"text":"hello"}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[4294967296]}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"map":{"from_page":0}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
    let json = parse_json(r#"{"steps":[{"write":[1],"map":{"id":7}}]}"#).unwrap();
    assert!(parse_kv_steps(&json).is_err());
}

#[test]
fn routes_are_typed_and_prefix_paths_are_parsed_once() {
    use super::routes::{Get, Post, Route};
    assert!(matches!(Route::parse("OPTIONS", "/anything"), Route::Options));
    assert!(matches!(Route::parse("GET", "/health"), Route::Get(Get::Health)));
    assert!(matches!(Route::parse("GET", "/kv/42"), Route::Get(Get::KvInfo(42))));
    assert!(matches!(Route::parse("GET", "/kv/no"), Route::NotFound));
    assert!(matches!(Route::parse("POST", "/v1/kv/publish"), Route::Post(Post::KvPublish)));
    assert!(matches!(Route::parse("POST", "/v1/chat/completions"), Route::Post(Post::Generate)));
    assert!(matches!(Route::parse("PUT", "/health"), Route::NotFound));
    assert!(matches!(Route::parse("GET", "/v1/kv/publish"), Route::NotFound));
}
