"""Paired pass/fail statistics (one run per case).

The 2x2 table of paired outcomes:

                    old pass     old fail
    new pass           a            b        <- b = cases the new model FIXED
    new fail           c            d        <- c = cases the new model BROKE

Only b and c (the "discordant" cases) carry information about the difference.
Difference new - old = (b - c) / n.

Confidence interval: Newcombe (1998) method 10, the hybrid score interval for
a paired difference of proportions. It is closed-form and keeps close to its
nominal coverage at small n, unlike the plain Wald interval.
Test: exact (binomial) McNemar test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import binom, norm


@dataclass(frozen=True)
class PairedBinaryResult:
    n: int
    both_pass: int
    fixed: int  # new pass, old fail (b)
    broke: int  # new fail, old pass (c)
    both_fail: int
    p_old: float
    p_new: float
    diff: float  # p_new - p_old
    ci_low: float
    ci_high: float
    mcnemar_p: float
    confidence: float
    method: str = "Newcombe hybrid score (method 10) + exact McNemar"


def wilson_interval(x: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    z = norm.ppf(0.5 + confidence / 2)
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    m = b + c
    if m == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(b, c), m, 0.5)))


def newcombe_paired_ci(
    a: int, b: int, c: int, d: int, confidence: float = 0.95
) -> tuple[float, float]:
    """CI for p_new - p_old, with p_new = (a+b)/n and p_old = (a+c)/n."""
    n = a + b + c + d
    if n <= 0:
        raise ValueError("empty table")
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_interval(a + b, n, confidence)
    l2, u2 = wilson_interval(a + c, n, confidence)

    big_a = (a + b) * (c + d) * (a + c) * (b + d)
    if big_a == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:  # Newcombe's continuity correction of phi
            num = max(num - n / 2, 0.0)
        phi = num / math.sqrt(big_a)

    diff = p1 - p2
    lo_sq = (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    hi_sq = (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    lo = diff - math.sqrt(max(lo_sq, 0.0))
    hi = diff + math.sqrt(max(hi_sq, 0.0))
    return max(-1.0, lo), min(1.0, hi)


def paired_binary(old: list[int], new: list[int], confidence: float = 0.95) -> PairedBinaryResult:
    if len(old) != len(new):
        raise ValueError("old and new must have the same length (already paired)")
    a = b = c = d = 0
    for o, w in zip(old, new):
        o, w = int(o), int(w)
        if o and w:
            a += 1
        elif w and not o:
            b += 1
        elif o and not w:
            c += 1
        else:
            d += 1
    n = a + b + c + d
    lo, hi = newcombe_paired_ci(a, b, c, d, confidence)
    return PairedBinaryResult(
        n=n,
        both_pass=a,
        fixed=b,
        broke=c,
        both_fail=d,
        p_old=(a + c) / n,
        p_new=(a + b) / n,
        diff=(b - c) / n,
        ci_low=lo,
        ci_high=hi,
        mcnemar_p=mcnemar_exact(b, c),
        confidence=confidence,
    )
