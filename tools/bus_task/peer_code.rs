#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Err {
    Parse(usize),
    DivZero,
    BadExponent,
    UnknownVar,
}

struct P<'a> { b: &'a [u8], i: usize, x: i64, skip: bool }

impl<'a> P<'a> {
    fn ws(&mut self) { while self.i < self.b.len() && matches!(self.b[self.i], b' '|b'\t'|b'\n'|b'\r') { self.i += 1; } }
    fn bin_at(&self) -> (&'static str, u8, bool, usize) {
        let s = std::str::from_utf8(&self.b[self.i..]).unwrap();
        for (pat, prec, right) in [
            ("||", 1u8, true), ("&&", 2u8, true),
            ("==", 3u8, false), ("!=", 3u8, false), ("<=", 3u8, false), (">=", 3u8, false), ("<", 3u8, false), (">", 3u8, false),
            ("+", 4u8, false), ("-", 4u8, false),
            ("*", 5u8, false), ("/", 5u8, false), ("%", 5u8, false),
            ("^", 6u8, true),
        ].iter() {
            if s.starts_with(pat) { return (pat, *prec, *right, pat.len()); }
        }
        ("", 0, false, 0)
    }
    fn expr(&mut self, prec: u8) -> Result<i64, Err> {
        let mut lhs = self.piece()?;
        loop {
            self.ws();
            let (op, p, right, len) = self.bin_at();
            if len == 0 || p < prec { return Ok(lhs); }
            let op_start = self.i;
            self.i += len;
            if !self.skip && op == "&&" && lhs == 0 {
                self.skip = true;
                let _ = self.expr(p + 1)?;
                self.skip = false;
                return Ok(0);
            }
            if !self.skip && op == "||" && lhs != 0 {
                self.skip = true;
                let _ = self.expr(p + 1)?;
                self.skip = false;
                return Ok(1);
            }
            let rhs = self.expr(if right { p } else { p + 1 })?;
            if self.skip { return Ok(0); }
            lhs = apply(op, lhs, rhs)?;
        }
    }
    fn piece(&mut self) -> Result<i64, Err> {
        self.ws();
        if self.i >= self.b.len() { return Err(Err::Parse(self.i)); }
        match self.b[self.i] {
            b'-' => { self.i += 1; let v = self.piece()?; Ok(if self.skip { 0 } else { v.wrapping_neg() }) }
            b'(' => {
                self.i += 1;
                let v = self.expr(1)?;
                self.ws();
                if self.i < self.b.len() && self.b[self.i] == b')' { self.i += 1; Ok(v) } else { Err(Err::Parse(self.i)) }
            }
            c if c.is_ascii_digit() => {
                let mut v: i64 = 0;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() { v = v.wrapping_mul(10).wrapping_add((self.b[self.i]-b'0') as i64); self.i += 1; }
                Ok(v)
            }
            c if c.is_ascii_alphabetic() => {
                let start = self.i;
                while self.i < self.b.len() && (self.b[self.i].is_ascii_alphanumeric() || self.b[self.i]==b'_') { self.i += 1; }
                let name = std::str::from_utf8(&self.b[start..self.i]).unwrap();
                if name == "x" { return Ok(if self.skip { 0 } else { self.x }); }
                if name == "min" || name == "max" || name == "gcd" {
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b'(' {
                        self.i += 1;
                        let a = self.expr(1)?;
                        self.ws();
                        if self.i < self.b.len() && self.b[self.i] == b',' { self.i += 1; } else { return Err(Err::Parse(self.i)); }
                        let c = self.expr(1)?;
                        self.ws();
                        if self.i < self.b.len() && self.b[self.i] == b')' { self.i += 1; } else { return Err(Err::Parse(self.i)); }
                        if self.skip { return Ok(0); }
                        return Ok(match name {
                            "min" => a.min(c),
                            "max" => a.max(c),
                            _ => { let (mut a, mut c) = (a.unsigned_abs(), c.unsigned_abs()); while c != 0 { let t = a % c; a = c; c = t; } a as i64 }
                        });
                    }
                    return Err(Err::UnknownVar);
                }
                Err(Err::UnknownVar)
            }
            _ => Err(Err::Parse(self.i)),
        }
    }
}
fn apply(op: &str, l: i64, r: i64) -> Result<i64, Err> {
    Ok(match op {
        "||" => if l != 0 || r != 0 { 1 } else { 0 },
        "&&" => if l != 0 && r != 0 { 1 } else { 0 },
        "==" => if l == r { 1 } else { 0 },
        "!=" => if l != r { 1 } else { 0 },
        "<=" => if l <= r { 1 } else { 0 },
        ">=" => if l >= r { 1 } else { 0 },
        "<" => if l < r { 1 } else { 0 },
        ">" => if l > r { 1 } else { 0 },
        "+" => l.wrapping_add(r),
        "-" => l.wrapping_sub(r),
        "*" => l.wrapping_mul(r),
        "/" => { if r == 0 { return Err(Err::DivZero); } l.wrapping_div(r) }
        "%" => { if r == 0 { return Err(Err::DivZero); } l.wrapping_rem(r) }
        "^" => {
            if r < 0 { return Err(Err::BadExponent); }
            let mut v: i64 = 1; let mut base = l; let mut e = r;
            while e > 0 { if e & 1 == 1 { v = v.wrapping_mul(base); } base = base.wrapping_mul(base); e >>= 1; }
            v
        }
        _ => return Err(Err::Parse(0)),
    })
}

pub fn eval(src: &str, x: i64) -> Result<i64, Err> {
    let mut p = P { b: src.as_bytes(), i: 0, x, skip: false };
    let v = p.expr(1)?;
    p.ws();
    if p.i < p.b.len() { return Err(Err::Parse(p.i)); }
    Ok(v)
}
