"""Robust timing statistics (§7)."""
from __future__ import annotations

import math


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median_ci(xs, z=1.96):
    """Distribution-free CI for the median from order statistics (normal approx. to the binomial)."""
    s = sorted(xs)
    n = len(s)
    if n < 6:
        return (s[0], s[-1]) if s else (float("nan"), float("nan"))
    j = max(0, int(math.floor(n / 2 - z * math.sqrt(n) / 2)) - 1)
    k = min(n - 1, int(math.ceil(n / 2 + z * math.sqrt(n) / 2)) - 1)
    return s[j], s[k]


def summarize(xs) -> dict:
    lo, hi = median_ci(xs)
    return {"median": median(xs), "ci_lo": lo, "ci_hi": hi, "q1": quantile(xs, 0.25),
            "q3": quantile(xs, 0.75), "min": min(xs) if xs else None, "max": max(xs) if xs else None,
            "n": len(xs)}
