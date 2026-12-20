"""Paired statistics for continuous scores, or for repeated runs per case.

We work on per-case differences d_i = mean_new_i - mean_old_i. Averaging the
repeated runs inside each case first means the case (not the single run) is
the unit of analysis, so repeated runs do not fake extra sample size.

CI: the wider of a BCa bootstrap over cases and a Student t interval
(conservative on purpose: a "SAFE" verdict should not be given too easily).
Also reported: Wilcoxon signed-rank p-value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedContinuousResult:
    n: int
    mean_old: float
    mean_new: float
    diff: float
    sd_diff: float
    ci_low: float
    ci_high: float
    t_ci_low: float
    t_ci_high: float
    wilcoxon_p: float
    n_improved: int
    n_worse: int
    confidence: float
    method: str = "wider of BCa bootstrap (10,000 resamples) and t interval, over cases"


def paired_continuous(
    old: np.ndarray,
    new: np.ndarray,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int | None = 0,
) -> PairedContinuousResult:
    old = np.asarray(old, dtype=float)
    new = np.asarray(new, dtype=float)
    if old.shape != new.shape or old.ndim != 1:
        raise ValueError("old and new must be 1-D arrays of the same length")
    n = old.size
    if n < 2:
        raise ValueError("need at least 2 paired cases")
    d = new - old
    mean = float(d.mean())
    sd = float(d.std(ddof=1))

    if np.ptp(d) == 0:  # all differences identical: no sampling spread
        lo = hi = t_lo = t_hi = mean
    else:
        res = stats.bootstrap(
            (d,),
            np.mean,
            confidence_level=confidence,
            n_resamples=n_resamples,
            method="BCa",
            rng=np.random.default_rng(seed),
        )
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if not (np.isfinite(lo) and np.isfinite(hi)):  # BCa can fail on odd data
            res = stats.bootstrap(
                (d,), np.mean, confidence_level=confidence, n_resamples=n_resamples,
                method="percentile", rng=np.random.default_rng(seed),
            )
            lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        half = stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n)
        t_lo, t_hi = mean - half, mean + half
        # Use the more cautious (wider) of the two intervals. Simulation
        # (scripts/coverage_sim.py) showed BCa alone covers only ~92.6% at n=20.
        lo, hi = min(lo, t_lo), max(hi, t_hi)

    nonzero = d[d != 0]
    wil_p = float(stats.wilcoxon(nonzero).pvalue) if nonzero.size >= 1 else 1.0

    return PairedContinuousResult(
        n=n,
        mean_old=float(old.mean()),
        mean_new=float(new.mean()),
        diff=mean,
        sd_diff=sd,
        ci_low=lo,
        ci_high=hi,
        t_ci_low=float(t_lo),
        t_ci_high=float(t_hi),
        wilcoxon_p=wil_p,
        n_improved=int((d > 0).sum()),
        n_worse=int((d < 0).sum()),
        confidence=confidence,
    )


def paired_pooled(
    old_sum: np.ndarray,
    new_sum: np.ndarray,
    old_count: np.ndarray,
    new_count: np.ndarray,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int | None = 0,
) -> PairedContinuousResult:
    """Pooled ("ratio of sums") comparison with cases as clusters.

    Example: detection recall = all found objects / all objects, where each image
    (case) holds several objects. The rate is computed over all items, but the
    uncertainty is computed over cases, because items inside one case are not
    independent.

    Interval = the wider of a paired cluster bootstrap (percentile) and a
    delta-method t interval (ratio estimator linearisation).
    """
    so, sn = np.asarray(old_sum, float), np.asarray(new_sum, float)
    co, cn = np.asarray(old_count, float), np.asarray(new_count, float)
    n = so.size
    if not (sn.size == co.size == cn.size == n) or n < 2:
        raise ValueError("need at least 2 cases with sums and counts for old and new")
    if co.sum() <= 0 or cn.sum() <= 0:
        raise ValueError("counts must be positive")
    ro, rn = so.sum() / co.sum(), sn.sum() / cn.sum()
    diff = rn - ro

    # delta method: linearised per-case contributions
    z = (sn - rn * cn) / cn.mean() - (so - ro * co) / co.mean()
    sd_z = float(z.std(ddof=1))
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * sd_z / np.sqrt(n)
    t_lo, t_hi = diff - half, diff + half

    # paired cluster bootstrap (resample cases), in chunks to bound memory
    rng = np.random.default_rng(seed)
    boots = np.empty(n_resamples)
    chunk = max(1, min(n_resamples, 2_000_000 // max(n, 1)))
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        boots[start:start + m] = (sn[idx].sum(1) / cn[idx].sum(1)) - (so[idx].sum(1) / co[idx].sum(1))
    a = (1 - confidence) / 2
    b_lo, b_hi = np.quantile(boots, [a, 1 - a])

    lo, hi = (min(t_lo, b_lo), max(t_hi, b_hi)) if sd_z > 0 else (diff, diff)
    per_case = sn / np.where(cn > 0, cn, 1) - so / np.where(co > 0, co, 1)
    nonzero = per_case[per_case != 0]
    wil_p = float(stats.wilcoxon(nonzero).pvalue) if nonzero.size >= 1 else 1.0
    return PairedContinuousResult(
        n=n, mean_old=float(ro), mean_new=float(rn), diff=float(diff), sd_diff=sd_z,
        ci_low=float(lo), ci_high=float(hi), t_ci_low=float(t_lo), t_ci_high=float(t_hi),
        wilcoxon_p=wil_p, n_improved=int((per_case > 0).sum()), n_worse=int((per_case < 0).sum()),
        confidence=confidence,
        method="pooled rate (ratio of sums); wider of paired cluster bootstrap "
               f"({n_resamples:,} resamples over cases) and delta-method t interval",
    )
