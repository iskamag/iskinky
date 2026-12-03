# Nyx semantics memo (publisher only)

Precedence (tightest first), which is deliberately **not** C-like:

1. unary `-` (so `-2^2 == (-2)^2 == 4`)
2. `+`, `-` (left)
3. `*`, `/`, `%` (left)  — note: additive binds TIGHTER than multiplicative
4. `^` (right)
5. comparisons (non-associative)
6. `&&` (left), then `||` (left)

Examples: `2+3*4 == (2+3)*4 == 20`, `2*3+4 == 2*(3+4) == 14`, `2+3^2 == (2+3)^2 == 25`,
`2*2^3 == (2*2)^3 == 64`, `-2^2 == 4`, `2^3^2 == 2^(3^2) == 512`.

Numeric semantics of the reference implementation:

- `+`, `-`, `*` wrap on overflow (`i64::wrapping_*`).
- `/` is **floor division** (rounds toward negative infinity), not Rust's truncation:
  `-7 / 2 == -4`, `7 / -2 == -4`, `-7 / -2 == 3`.
- `%` is the matching **floored remainder**: `a % b == a - floor(a/b)*b`, so the result has the
  divisor's sign: `-7 % 2 == 1`, `7 % -2 == -1`.
- `^` is right-associative exponentiation over i64 with wrapping multiply; the exponent must be
  non-negative, else `BadExponent`. `2^3^2 == 2^9 == 512`. `0^0 == 1`.
- Unary minus binds tighter than every binary operator: `-2^2 == 4`, `-2*3 == -6`,
  `--3 == 3`, `-2+3 == 1`.
- Comparisons are non-associative: `1 < 2 < 3` is a `Parse` error at the second `<`.
- `gcd(a,b)` uses the Euclidean algorithm on absolute values and is non-negative; on
  `i64::MIN` it works on magnitudes (use `unsigned_abs`) and returns a non-negative i64.
  `gcd(0,0) == 0`.
- `min`/`max` compare signed values.
- `&&` returns 1/0 and short-circuits (the right side is not evaluated when the left decides).
- `parse` errors: the offset is the index of the first byte that cannot continue a valid parse;
  end-of-input errors use `src.len()`.

Reference implementation (semantically authoritative; do not paste verbatim):

```rust
pub fn eval(src: &str, x: i64) -> Result<i64, Err> {
    // tokenizer + recursive-descent parser with the exact precedence above;
    // floor div/rem helpers:
    fn fdiv(a: i64, b: i64) -> i64 { let q = a.wrapping_div(b); let r = a.wrapping_rem(b); if r != 0 && (r < 0) != (b < 0) { q - 1 } else { q } }
    fn fmod(a: i64, b: i64) -> i64 { a - fdiv(a, b).wrapping_mul(b) }
    // pow: wrapping_pow with u32 exponent
    // gcd: match (a.unsigned_abs(), b.unsigned_abs())
    unimplemented!()
}
```
