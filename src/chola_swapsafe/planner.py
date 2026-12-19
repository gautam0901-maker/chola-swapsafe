"""How many test cases do I need?

Normal-approximation sample size for a paired non-inferiority comparison.
Var(new - old) per case:
  * pass/fail, one run: discordance - diff^2, where discordance = P(old != new)
  * continuous:         sd_diff^2

n = (z_{1-alpha/2} + z_{power})^2 * var / (expected_diff + margin)^2

The result is an approximation; ``simulate_power_binary`` checks it by
simulation with the same Newcombe interval that ``compare`` uses.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from .decision import Verdict, decide
from .stats_binary import newcombe_paired_ci


def _z(confidence: float, power: float) -> float:
    if not (0 < confidence < 1 and 0 < power < 1):
        raise ValueError("confidence and power must be between 0 and 1")
    return norm.ppf(0.5 + confidence / 2) + norm.ppf(power)


def plan_binary(
    margin: float,
    discordance: float,
    power: float = 0.8,
    confidence: float = 0.95,
    expected_diff: float = 0.0,
) -> int:
    if margin <= 0:
        raise ValueError("margin must be > 0")
    if not 0 < discordance <= 1:
        raise ValueError("discordance must be in (0, 1]")
    if expected_diff + margin <= 0:
        raise ValueError("expected_diff must be greater than -margin")
    var = discordance - expected_diff**2
    if var <= 0:
        raise ValueError("discordance must be larger than expected_diff^2")
    return math.ceil(_z(confidence, power) ** 2 * var / (expected_diff + margin) ** 2)


def plan_continuous(
    margin: float,
    sd_diff: float,
    power: float = 0.8,
    confidence: float = 0.95,
    expected_diff: float = 0.0,
) -> int:
    if margin <= 0 or sd_diff <= 0:
        raise ValueError("margin and sd_diff must be > 0")
    if expected_diff + margin <= 0:
        raise ValueError("expected_diff must be greater than -margin")
    return max(2, math.ceil(_z(confidence, power) ** 2 * sd_diff**2 / (expected_diff + margin) ** 2))


def simulate_power_binary(
    n: int,
    margin: float,
    discordance: float,
    p_old: float = 0.8,
    expected_diff: float = 0.0,
    confidence: float = 0.95,
    sims: int = 4000,
    seed: int = 0,
) -> float:
    """Share of simulated studies of size n that end with SAFE or BETTER."""
    pb = (discordance + expected_diff) / 2  # new pass, old fail
    pc = (discordance - expected_diff) / 2  # new fail, old pass
    pa = p_old - pc
    pd = 1 - pa - pb - pc
    probs = np.array([pa, pb, pc, pd])
    if np.any(probs < 0):
        raise ValueError("these settings do not form a valid 2x2 table")
    rng = np.random.default_rng(seed)
    ok = 0
    for a, b, c, d in rng.multinomial(n, probs, size=sims):
        lo, hi = newcombe_paired_ci(int(a), int(b), int(c), int(d), confidence)
        if decide(lo, hi, margin) in (Verdict.SAFE, Verdict.BETTER):
            ok += 1
    return ok / sims
