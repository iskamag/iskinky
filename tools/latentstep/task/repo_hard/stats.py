"""Windowed statistics helpers."""


def moving_average(xs, w):
    """Mean of each window of width w (len(xs)-w+1 values)."""
    out = []
    total = 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= w:
            total -= xs[i - w]
        if i >= w - 1:
            out.append(total / w)
    return out


def quantile(xs, q):
    """Linear-interpolated quantile, q in [0, 1]."""
    s = sorted(xs)
    if not s:
        raise ValueError("empty")
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def count_inversions(xs):
    """Number of pairs i < j with xs[i] > xs[j]."""
    n = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] > xs[j]:
                n += 1
    return n


def longest_run(xs):
    """Length of the longest run of equal values."""
    if not xs:
        return 0
    best = cur = 1
    for i in range(1, len(xs)):
        cur = cur + 1 if xs[i] == xs[i - 1] else 1
        best = max(best, cur)
    return best
