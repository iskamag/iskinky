#!/usr/bin/env python3
"""Hard mathematics with exact answers: does a compressed trace still *solve* the problem?

Thinking length says nothing on its own -- a trace can be short because it compressed the
narration, or short because it gave up (see `think_narration_share`). These problems are chosen
so that the work cannot be skipped: each needs several steps and has one exact integer answer,
graded on the reply's final integer, no judge.

Answers were computed, not asserted (`pow`, inclusion-exclusion, a sieve, `isqrt`); the comment
next to each is the computation that produced it.

    python3 -m tools.mi.mathbench --help      # listed through eval_harness: --prompts mathbench
"""
from __future__ import annotations

import re
from typing import Sequence

# v1: too easy -- a reasoner saturates it, kept so the calibration is on record.
PROBLEMS_EASY: tuple[tuple[str, str, int, str], ...] = (
    ("modpow", "Compute 17^13 mod 1000. Reply with the integer only.", 937, "pow(17,13,1000)"),
    ("even_subsets", "How many subsets of {1,2,3,4,5,6,7,8,9,10} have an even sum? "
                     "Reply with the integer only.", 512, "2**9"),
    ("digitsum", "What is the sum of the decimal digits of 2^100? Reply with the integer only.",
     115, "sum(int(c) for c in str(2**100))"),
    ("trailing_zeros", "How many trailing zeros does 100! have in base 10? "
                       "Reply with the integer only.", 24, "sum(100//5**k for k in (1,2,3))"),
    ("coprime_30", "How many integers from 1 to 1000 inclusive are divisible by none of 2, 3 "
                   "or 5? Reply with the integer only.", 266, "count of n<=1000 with n%2,n%3,n%5"),
    ("primes_1_mod_4", "How many primes less than 200 are congruent to 1 modulo 4? "
                       "Reply with the integer only.", 21, "sieve(200) filtered q%4==1"),
    ("fact_digits", "What is the smallest n such that n! has more than 1000 decimal digits? "
                    "Reply with the integer only.", 450, "next(n for n in N if digits(n!)>1000)"),
    ("odd_divisors", "How many integers from 1 to 1000 inclusive have an odd number of positive "
                     "divisors? Reply with the integer only.", 31, "isqrt(1000)"),
)


# The first set was too easy (a reasoner saturates it), so these are chosen to need real
# enumeration: each one has a cheap-to-verify exact answer and an expensive-to-guess path.
# Answers computed: divisor sieve, floor sum, profile DP, pow(3,27,1000), Legendre symbol,
# prime sums, a mod-1e9+7 DP, and a divisor-summatory sieve.
PROBLEMS_HARD: tuple[tuple[str, str, int, str], ...] = (
    # A difficulty a reasoner cannot brute-force and cannot recall: each needs an identity, a
    # sieve or a closed form because naive enumeration needs 10^5-10^7 steps. Answers computed
    # here, and the test re-derives three of them. Calibration target: base should fail several.
    ("hyp_tau", "Compute (sum over n = 1..10^7 of the number of positive divisors of n) "
                "modulo 10^6. Reply with the integer only.", 725364,
     "hyperbola identity 2*sum_{d<=sqrt} floor(N/d) - sqrt^2"),
    ("phi_prefix", "Compute (sum over n = 1..10^6 of Euler's totient phi(n)) modulo 10^6. "
                   "Reply with the integer only.", 552392, "linear-sieve prefix sum of phi"),
    ("coprime_pairs", "How many pairs (a,b) with 1 <= a < b <= 10^4 have gcd(a,b) = 1? "
                      "Reply with the integer only.", 30397485, "1 + sum_{b<=1e4} phi(b)"),
    ("lattice_7_11", "How many lattice points (x,y) with x >= 0, y >= 0 satisfy "
                     "7x + 11y <= 10^5? Reply with the integer only.", 64947403,
     "sum over y of floor((10^5-11y)/7)+1"),
    ("beatty", "Compute (sum over k = 1..10^5 of floor(k*sqrt(2))) modulo 1000. "
               "Reply with the integer only.", 522, "Beatty/complementary-sequence identity"),
    ("omega3", "How many integers from 2 to 10^6 inclusive have exactly three prime factors "
               "counted with multiplicity? Reply with the integer only.", 250853,
     "smallest-prime-factor sieve with an exponent walk"),
    ("prime_floor", "Compute the sum over primes p < 10^5 of floor(10^5 / p). "
                    "Reply with the integer only.", 266400, "sieve, then integer division"),
    ("sqrt_one", "How many solutions (n, x) are there with 1 <= n <= 2000, 0 <= x < n and "
                 "x^2 = 1 (mod n)? Reply with the integer only.", 10394,
     "brute force over n <= 2000"),
)

PROBLEMS = PROBLEMS_HARD


def last_integer(text: str) -> int | None:
    """The final integer in a reply: the answer, not a number quoted from the prompt."""
    nums = re.findall(r"-?\d[\d,]*", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def grade(text: str, expected: int) -> tuple[bool, str]:
    got = last_integer(text)
    if got is None:
        return False, "no integer in the reply"
    return (got == expected), f"got {got}, expected {expected}"


def score(rows: Sequence[dict]) -> dict:
    rows = list(rows)
    if not rows:
        return {}
    return {"passed": sum(bool(r["ok"]) for r in rows), "n": len(rows),
            "failed": [r["id"] for r in rows if not r["ok"]],
            "truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
            "timeouts": sum(1 for r in rows if r.get("finish_reason") == "timeout"),
            "errors": [r["id"] for r in rows if (r.get("finish_reason") or "").startswith("error")]}
