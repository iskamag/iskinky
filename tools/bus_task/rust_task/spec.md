# Nyx expression evaluator (visible spec)

Implement a small expression language called Nyx in `src/lib.rs`.

Public API (do not change):

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Err {
    Parse(usize),      // byte offset of the first bad token
    DivZero,
    BadExponent,       // negative exponent
    UnknownVar,        // anything other than the bound variable `x`
}

pub fn eval(src: &str, x: i64) -> Result<i64, Err>;
```

Grammar tokens (flat; the precedence is pinned by the publisher memo and is not inferable from
this file):

```
expr    := piece ( binary piece )*
piece   := integer | "x" | "(" expr ")" | call | "-" piece
call    := ("min"|"max"|"gcd") "(" expr "," expr ")"
binary  := "||" | "&&" | "==" | "!=" | "<" | "<=" | ">" | ">="
         | "+" | "-" | "*" | "/" | "%" | "^"
```

Operator precedence, associativity and the numeric semantics are the version pinned by the
publisher memo; this file only fixes the token grammar and the public API.

- `x` is the bound variable; other identifiers are `UnknownVar`.
- Whitespace is ignored; the parse error offset is the byte index where parsing stopped.
- Comparison operators return 1 for true, 0 for false.
- `&&` and `||` short-circuit and treat non-zero as true.
- Integers are `i64` and use wrapping arithmetic.
- `gcd(a,b)` is non-negative and `gcd(0,0) == 0`; `gcd(i64::MIN, 0)` must not panic.
- `/` and `%` by zero return `DivZero`.

The hidden tests exercise the exact numeric semantics. Visible smoke tests cover only the
grammar shape, so passing them is not sufficient.
