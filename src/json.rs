//! Minimal zero-dependency JSON parser and string escaper used by the HTTP serving API.

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        if let JVal::Obj(pairs) = self {
            for (k, v) in pairs {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }
    pub fn as_str(&self) -> Option<&str> {
        if let JVal::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let JVal::Num(n) = self { Some(*n) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n as u64)
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let JVal::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[JVal]> {
        if let JVal::Arr(v) = self { Some(v) } else { None }
    }
    pub fn as_obj(&self) -> Option<&[(String, JVal)]> {
        if let JVal::Obj(v) = self { Some(v) } else { None }
    }
    /// Serialize compact JSON (`separators=(",", ":")`), optionally sorting object keys lexicographically
    /// to match Inkling-2-Mini's exact GGUF chat template canonicalization (`tojson(sort_keys=true)`).
    pub fn to_json(&self, sort_keys: bool) -> String {
        let mut out = String::new();
        self.write_json(&mut out, sort_keys);
        out
    }
    fn write_json(&self, out: &mut String, sort_keys: bool) {
        match self {
            JVal::Null => out.push_str("null"),
            JVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JVal::Num(n) => {
                if n.is_finite() {
                    if *n == n.trunc() && n.abs() < 9.007e15 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            JVal::Str(s) => out.push_str(&json_escape(s)),
            JVal::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    v.write_json(out, sort_keys);
                }
                out.push(']');
            }
            JVal::Obj(pairs) => {
                out.push('{');
                if sort_keys {
                    let mut idx: Vec<usize> = (0..pairs.len()).collect();
                    idx.sort_by(|&a, &b| pairs[a].0.cmp(&pairs[b].0));
                    for (pos, i) in idx.into_iter().enumerate() {
                        if pos > 0 { out.push(','); }
                        out.push_str(&json_escape(&pairs[i].0));
                        out.push(':');
                        pairs[i].1.write_json(out, sort_keys);
                    }
                } else {
                    for (i, (k, v)) in pairs.iter().enumerate() {
                        if i > 0 { out.push(','); }
                        out.push_str(&json_escape(k));
                        out.push(':');
                        v.write_json(out, sort_keys);
                    }
                }
                out.push('}');
            }
        }
    }
}

pub fn parse_json(s: &str) -> Result<JVal, String> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let v = parse_jval(b, &mut i, 0)?;
    Ok(v)
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn parse_jstr(b: &[u8], i: &mut usize) -> Result<String, String> {
    if *i >= b.len() || b[*i] != b'"' {
        return Err(format!("expected '\"' at {}", *i));
    }
    *i += 1;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            if *i >= b.len() {
                return Err("unterminated escape".into());
            }
            let e = b[*i];
            *i += 1;
            match e {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if *i + 4 > b.len() {
                        return Err("short \\u escape".into());
                    }
                    let hex = std::str::from_utf8(&b[*i..*i + 4]).map_err(|e| e.to_string())?;
                    let code = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    *i += 4;
                    if (0xD800..=0xDBFF).contains(&code)
                        && *i + 6 <= b.len()
                        && b[*i] == b'\\'
                        && b[*i + 1] == b'u'
                    {
                        let hex2 = std::str::from_utf8(&b[*i + 2..*i + 6]).map_err(|e| e.to_string())?;
                        if let Ok(lo) = u16::from_str_radix(hex2, 16) {
                            if (0xDC00..=0xDFFF).contains(&lo) {
                                *i += 6;
                                let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                    continue;
                                }
                            }
                        }
                    }
                    if let Some(ch) = char::from_u32(code as u32) {
                        out.push(ch);
                    }
                }
                _ => out.push(e as char),
            }
        } else {
            // Decode UTF-8 multi-byte characters cleanly
            let start = *i - 1;
            if c < 0x80 {
                out.push(c as char);
            } else {
                let len = if c & 0xE0 == 0xC0 {
                    2
                } else if c & 0xF0 == 0xE0 {
                    3
                } else {
                    4
                };
                let end = (start + len).min(b.len());
                *i = end;
                if let Ok(seg) = std::str::from_utf8(&b[start..end]) {
                    out.push_str(seg);
                }
            }
        }
    }
    Err("unterminated string".into())
}

const MAX_JSON_DEPTH: usize = 128;

fn parse_jval(b: &[u8], i: &mut usize, depth: usize) -> Result<JVal, String> {
    if depth > MAX_JSON_DEPTH {
        return Err("JSON nesting too deep".into());
    }
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected EOF".into());
    }
    match b[*i] {
        b'"' => Ok(JVal::Str(parse_jstr(b, i)?)),
        b'{' => {
            *i += 1;
            let mut pairs = Vec::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b'}' {
                *i += 1;
                return Ok(JVal::Obj(pairs));
            }
            loop {
                skip_ws(b, i);
                let k = parse_jstr(b, i)?;
                skip_ws(b, i);
                if *i >= b.len() || b[*i] != b':' {
                    return Err(format!("expected ':' at {}", *i));
                }
                *i += 1;
                let v = parse_jval(b, i, depth + 1)?;
                pairs.push((k, v));
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == b'}' {
                    *i += 1;
                    return Ok(JVal::Obj(pairs));
                }
                return Err(format!("expected ',' or '}}' at {}", *i));
            }
        }
        b'[' => {
            *i += 1;
            let mut arr = Vec::new();
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b']' {
                *i += 1;
                return Ok(JVal::Arr(arr));
            }
            loop {
                arr.push(parse_jval(b, i, depth + 1)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                    continue;
                }
                if *i < b.len() && b[*i] == b']' {
                    *i += 1;
                    return Ok(JVal::Arr(arr));
                }
                return Err(format!("expected ',' or ']' at {}", *i));
            }
        }
        b't' => {
            if b[*i..].starts_with(b"true") {
                *i += 4;
                Ok(JVal::Bool(true))
            } else {
                Err("invalid literal".into())
            }
        }
        b'f' => {
            if b[*i..].starts_with(b"false") {
                *i += 5;
                Ok(JVal::Bool(false))
            } else {
                Err("invalid literal".into())
            }
        }
        b'n' => {
            if b[*i..].starts_with(b"null") {
                *i += 4;
                Ok(JVal::Null)
            } else {
                Err("invalid literal".into())
            }
        }
        _ => {
            let start = *i;
            while *i < b.len()
                && matches!(b[*i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                *i += 1;
            }
            let s = std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
            let n: f64 = s.parse().map_err(|_| format!("bad number '{s}'"))?;
            Ok(JVal::Num(n))
        }
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_json_rejects_deep_nesting_without_stack_overflow() {
        let deep = "[".repeat(512) + &"]".repeat(512);
        let err = parse_json(&deep).expect_err("must reject deep nesting");
        assert!(err.contains("nesting too deep"), "unexpected err: {err}");
    }
}
