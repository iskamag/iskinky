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
    # Chosen by measurement, not guesswork: each was probed against the base model at temp 1
    # with the full window and kept only if it answered correctly inside a bounded trace.
    # The first hard set failed that test -- five of its eight drove the model into 5k-32k-token
    # enumeration (`qr2` filled the window) -- which is a finding about uncompressed reasoning
    # but useless inside a battery that has to run five times an evening.
    ("tower_mod", "What are the last three decimal digits of 3^(3^3)? "
                  "Reply with the integer only.", 987, "pow(3,27,1000); probed 545 tok"),
    ("m7k", "What are the last four decimal digits of 7^1000? Reply with the integer only.", 1,
     "pow(7,1000,10000); probed 930 tok"),
    ("m2p1009", "What is the remainder when 2^1000 is divided by 1009? "
                "Reply with the integer only.", 942, "pow(2,1000,1009); probed 2146 tok"),
    ("det3", "Compute the determinant of the matrix [[1,2,3],[4,5,6],[7,8,10]]. "
             "Reply with the integer only.", -3, "cofactor expansion; probed 249 tok"),
    ("k5trees", "How many spanning trees does the complete graph K5 have? "
                "Reply with the integer only.", 125, "Cayley 5^3; probed 74 tok"),
    ("binom_sum", "Compute the sum over k = 0..10 of C(10,k) * 2^k. "
                  "Reply with the integer only.", 59049, "(1+2)^10; probed 138 tok"),
    ("onto53", "How many surjective functions are there from a 5-element set onto a 3-element "
               "set? Reply with the integer only.", 150,
     "3^5 - 3*2^5 + 3; probed 296 tok"),
    ("domino_3x10", "In how many ways can a 3 by 10 rectangle be tiled with 1 by 2 dominoes? "
                    "Reply with the integer only.", 571, "profile DP mod 1000; probed 5225 tok"),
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
