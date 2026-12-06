//! HTTP/SSE server plumbing for `inkling serve-paged`: connection parsing, route dispatch and
//! shared scheduler queues. Endpoint implementations live in the sibling modules.

mod generation;
mod io;
mod parse;
mod routes;
mod runtime;
mod types;

pub use runtime::run_serve_paged;
pub use types::ServeHttpCfg;

use io::{drain_valid_utf8, read_chunked_body, write_http_response};
use types::{ClientMsg, HttpShared};

use std::io::{BufRead, BufReader};
use std::net::TcpStream;
use std::sync::{Arc, Condvar, Mutex};

use crate::json::{json_escape, parse_json};
use crate::tokenizer::Tokenizer;

const MAX_BODY: usize = 32 << 20;

enum BodyErr {
    TooLarge,
    Bad(&'static str),
}

pub(super) fn handle_http_conn(
    mut stream: TcpStream,
    shared: Arc<(Mutex<HttpShared>, Condvar)>,
    tk: Arc<Tokenizer>,
    cfg: ServeHttpCfg,
    seed_bump: u64,
) {
    let mut reader = BufReader::new(match stream.try_clone() { Ok(s) => s, Err(_) => return });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 { return; }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 { return; }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len = 0usize;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    match routes::Route::parse(method, path) {
        routes::Route::Options => write_http_response(&mut stream, "204 No Content", "text/plain", ""),
        routes::Route::Get(route) => routes::get(&route, &mut stream, &shared, &cfg),
        routes::Route::Post(route) => {
            let body = match read_body(&mut reader, content_len, is_chunked) {
                Ok(b) => b,
                Err(BodyErr::TooLarge) => {
                    write_http_response(&mut stream, "413 Payload Too Large", "application/json",
                                        "{\"error\":\"request body exceeds 32 MiB limit\"}\n");
                    return;
                }
                Err(BodyErr::Bad(e)) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json",
                                        &format!("{{\"error\":{}}}\n", json_escape(e)));
                    return;
                }
            };
            let body = String::from_utf8_lossy(&body);
            let json = match parse_json(&body) {
                Ok(v) => v,
                Err(e) => {
                    write_http_response(&mut stream, "400 Bad Request", "application/json",
                                        &format!("{{\"error\":{}}}\n", json_escape(&e)));
                    return;
                }
            };
            routes::post(&route, &mut stream, &shared, &tk, cfg, seed_bump, &json);
        }
        routes::Route::NotFound => write_http_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}\n"),
    }
}

fn read_body<R: std::io::BufRead>(reader: &mut R, content_len: usize, is_chunked: bool) -> Result<Vec<u8>, BodyErr> {
    if is_chunked {
        read_chunked_body(reader, MAX_BODY).map_err(|_| BodyErr::Bad("bad chunked body"))
    } else if content_len > MAX_BODY {
        Err(BodyErr::TooLarge)
    } else {
        let mut buf = vec![0u8; content_len];
        reader.read_exact(&mut buf).map_err(|_| BodyErr::Bad("short body"))?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests;
