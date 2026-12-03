#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Err { Parse(usize), DivZero, BadExponent, UnknownVar }

fn fdiv(a: i64, b: i64) -> i64 {
    let q = a.wrapping_div(b); let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { q.wrapping_sub(1) } else { q }
}
fn fmod(a: i64, b: i64) -> i64 { a.wrapping_sub(fdiv(a, b).wrapping_mul(b)) }

struct P<'a> { s: &'a [u8], i: usize }

impl<'a> P<'a> {
    fn ws(&mut self) { while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() { self.i += 1; } }
    fn peek(&mut self) -> Option<u8> { self.ws(); self.s.get(self.i).copied() }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        if self.s[self.i..].starts_with(t.as_bytes()) { self.i += t.len(); true } else { false }
    }
    fn push(&self, at: usize) -> Err { Err::Parse(at) }
    fn expr(&mut self, x: i64, live: bool) -> Result<i64, Err> { self.or(x, live) }
    fn or(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let mut a = self.and(x, live)?;
        loop {
            if self.eat("||") {
                let left = a != 0;
                let b = self.and(x, live && !left)?;
                a = if left || b != 0 { 1 } else { 0 };
            } else { return Ok(a) }
        }
    }
    fn and(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let mut a = self.cmp(x, live)?;
        loop {
            if self.eat("&&") {
                let left = a != 0;
                let b = self.cmp(x, live && left)?;
                a = if left && b != 0 { 1 } else { 0 };
            } else { return Ok(a) }
        }
    }
    fn cmp(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let a = self.pow(x, live)?;
        for op in ["==", "!=", "<=", ">=", "<", ">"] {
            if self.eat(op) {
                let b = self.pow(x, live)?;
                if !live { return Ok(0) }
                return Ok(match op {
                    "==" => (a == b) as i64, "!=" => (a != b) as i64, "<=" => (a <= b) as i64,
                    ">=" => (a >= b) as i64, "<" => (a < b) as i64, _ => (a > b) as i64,
                });
            }
        }
        Ok(a)
    }
    fn add(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let mut a = self.unary(x, live)?;
        loop {
            if self.eat("+") { let b = self.unary(x, live)?; a = a.wrapping_add(b); }
            else if self.eat("-") { let b = self.unary(x, live)?; a = a.wrapping_sub(b); }
            else { return Ok(a) }
        }
    }
    fn mul(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let mut a = self.add(x, live)?;
        loop {
            let op = match self.peek() { Some(b'*') => '*', Some(b'/') => '/', Some(b'%') => '%', _ => return Ok(a) };
            self.i += 1;
            let b = self.add(x, live)?;
            a = match op {
                '*' => a.wrapping_mul(b),
                '/' => if !live { 0 } else if b == 0 { return Err(Err::DivZero) } else { fdiv(a, b) },
                _ => if !live { 0 } else if b == 0 { return Err(Err::DivZero) } else { fmod(a, b) },
            };
        }
    }
    fn unary(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        if self.eat("-") { let v = self.unary(x, live)?; return Ok(if live { v.wrapping_neg() } else { 0 }) }
        self.atom(x, live)
    }
    fn pow(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        let a = self.mul(x, live)?;
        if self.eat("^") {
            let e = self.pow(x, live)?;
            if !live { return Ok(0) }
            if e < 0 { return Err(Err::BadExponent) }
            return Ok(a.wrapping_pow(e as u32));
        }
        Ok(a)
    }
    fn atom(&mut self, x: i64, live: bool) -> Result<i64, Err> {
        self.ws();
        let start = self.i;
        if self.eat("(") {
            let v = self.expr(x, live)?;
            if !self.eat(")") { return Err(self.push(start)) }
            return Ok(v);
        }
        if let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                let mut n: i64 = 0;
                while let Some(&d) = self.s.get(self.i) {
                    if !d.is_ascii_digit() { break }
                    self.i += 1;
                    n = n.wrapping_mul(10).wrapping_add((d - b'0') as i64);
                }
                return Ok(if live { n } else { 0 });
            }
            if c.is_ascii_alphabetic() || c == b'_' {
                let id0 = self.i;
                while let Some(&d) = self.s.get(self.i) {
                    if !(d.is_ascii_alphanumeric() || d == b'_') { break }
                    self.i += 1;
                }
                let id = std::str::from_utf8(&self.s[id0..self.i]).unwrap();
                if id == "x" { return Ok(if live { x } else { 0 }) }
                if ["min", "max", "gcd"].contains(&id) {
                    if !self.eat("(") { return Err(self.push(self.i)) }
                    let a = self.expr(x, live)?;
                    if !self.eat(",") { return Err(self.push(self.i)) }
                    let b = self.expr(x, live)?;
                    if !self.eat(")") { return Err(self.push(self.i)) }
                    if !live { return Ok(0) }
                    let v = match id {
                        "min" => a.min(b),
                        "max" => a.max(b),
                        _ => { let (mut p, mut q) = (a.unsigned_abs(), b.unsigned_abs());
                               while q != 0 { let r = p % q; p = q; q = r; }
                               p as i64 }
                    };
                    return Ok(v);
                }
                return Err(Err::UnknownVar);
            }
        }
        Err(self.push(self.i))
    }
}

pub fn eval(src: &str, x: i64) -> Result<i64, Err> {
    let mut p = P { s: src.as_bytes(), i: 0 };
    let v = p.expr(x, true)?;
    p.ws();
    if p.i != p.s.len() { return Err(Err::Parse(p.i)) }
    Ok(v)
}
