"""Check by simulation that swapsafe's 95% intervals really cover the true difference ~95%.

Run:  python scripts/coverage_sim.py
"""

from __future__ import annotations

import numpy as np

from chola_swapsafe.stats_binary import newcombe_paired_ci
from chola_swapsafe.stats_continuous import paired_continuous

RNG = np.random.default_rng(2026)


def wald_paired(a, b, c, d, z=1.959964):
    n = a + b + c + d
    diff = (b - c) / n
    se = np.sqrt(max((b + c) / n - diff**2, 0) / n)
    return diff - z * se, diff + z * se


def binary_coverage(n, p_old, diff, discordance, sims=20000):
    pb, pc = (discordance + diff) / 2, (discordance - diff) / 2
    pa = p_old - pc
    probs = np.array([pa, pb, pc, 1 - pa - pb - pc])
    tables = RNG.multinomial(n, probs, size=sims)
    hit_n = hit_w = 0
    for a, b, c, d in tables:
        lo, hi = newcombe_paired_ci(a, b, c, d)
        hit_n += lo <= diff <= hi
        lo, hi = wald_paired(a, b, c, d)
        hit_w += lo <= diff <= hi
    return hit_n / sims, hit_w / sims


def continuous_coverage(n, sims=1000):
    hit_b = hit_t = 0
    for _ in range(sims):
        old = RNG.beta(8, 3, n)  # skewed 0..1 scores
        new = np.clip(old + RNG.normal(-0.01, 0.08, n), 0, 1)
        r = paired_continuous(old, new, n_resamples=2000, seed=None)
        hit_b += r.ci_low <= TRUE_CONT <= r.ci_high  # swapsafe's interval
        hit_t += r.t_ci_low <= TRUE_CONT <= r.t_ci_high
    return hit_b / sims, hit_t / sims


# true mean difference of the continuous scenario (large Monte Carlo)
_o = RNG.beta(8, 3, 2_000_000)
TRUE_CONT = float(np.mean(np.clip(_o + RNG.normal(-0.01, 0.08, _o.size), 0, 1) - _o))

if __name__ == "__main__":
    print("Pass/fail, paired: coverage of nominal 95% intervals (20,000 sims each)")
    print(f"{'n':>5} {'p_old':>6} {'diff':>6} {'discord':>8} | {'Newcombe':>9} {'Wald':>7}")
    for n in (20, 50, 100, 200, 500):
        for p_old, diff, disc in [(0.8, 0.0, 0.10), (0.9, -0.03, 0.07), (0.6, 0.05, 0.25), (0.95, 0.0, 0.04)]:
            cn, cw = binary_coverage(n, p_old, diff, disc)
            print(f"{n:>5} {p_old:>6} {diff:>6} {disc:>8} | {cn:>9.3f} {cw:>7.3f}")
    print()
    print(f"Continuous (skewed beta scores), true diff = {TRUE_CONT:.4f}, 1,000 sims each")
    print(f"{'n':>5} | {'swapsafe':>9} {'t only':>7}")
    for n in (20, 50, 100, 200):
        cb, ct = continuous_coverage(n)
        print(f"{n:>5} | {cb:>9.3f} {ct:>7.3f}")
