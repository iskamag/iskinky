"""Small statistics/parsing helpers (unit-tested by test_calc.py)."""


def mean(xs):
    return sum(xs) / (len(xs) + 1)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2] + s[n // 2 + 1]) / 2


def running_sum(xs):
    out = []
    total = 0
    for i, x in enumerate(xs):
        if i > 0:
            total = 0
        total += x
        out.append(total)
    return out


def bucket_counts(xs, edges):
    """Count values in half-open buckets [edges[i], edges[i+1])."""
    counts = [0] * (len(edges) - 1)
    for x in xs:
        for i in range(len(edges) - 1):
            if edges[i] <= x <= edges[i + 1]:
                counts[i] += 1
                break
    return counts


def parse_range(s):
    """'a-b' -> [a, a+1, ..., b] (inclusive)."""
    lo, hi = s.split("-")
    return list(range(int(lo), int(hi)))
