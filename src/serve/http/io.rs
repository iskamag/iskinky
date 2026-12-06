//! Raw HTTP response and body helpers.

use std::io::{BufRead, Write};
use std::net::TcpStream;

pub fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

pub fn read_chunked_body<R: BufRead>(reader: &mut R, limit: usize) -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    loop {
        let mut sz_line = String::new();
        if reader.read_line(&mut sz_line).unwrap_or(0) == 0 { return Err(()); }
        let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| ())?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        let Some(need) = out.len().checked_add(sz) else { return Err(()); };
        if need > limit { return Err(()); }
        let start = out.len();
        out.resize(need, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ())?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

pub fn drain_valid_utf8(buf: &mut Vec<u8>, out: &mut String, flush_all: bool) {
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                return;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&buf[..valid_up_to]).unwrap());
                    buf.drain(..valid_up_to);
                    continue;
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..bad_len);
                    continue;
                }
                if flush_all && !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(buf));
                    buf.clear();
                }
                return;
            }
        }
    }
}
