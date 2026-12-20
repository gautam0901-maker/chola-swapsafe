"""Run the right paired analysis and produce a verdict."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import AlignedData
from .decision import Verdict, decide
from .planner import plan_binary, plan_continuous
from .stats_binary import PairedBinaryResult, paired_binary
from .stats_continuous import PairedContinuousResult, paired_continuous, paired_pooled


@dataclass
class CompareResult:
    kind: str  # "binary", "continuous" or "pooled"
    stats: PairedBinaryResult | PairedContinuousResult
    verdict: Verdict
    margin: float
    confidence: float
    lower_is_better: bool
    n_cases: int
    runs_old: int
    runs_new: int
    regressions: list[tuple[str, float]] = field(default_factory=list)  # (case_id, change)
    suggested_n: int | None = None
    dropped_old: list[str] = field(default_factory=list)
    dropped_new: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_rate: bool = False  # scores are 0/1, so differences are shown in percentage points


def compare(
    data: AlignedData,
    margin: float,
    *,
    confidence: float = 0.95,
    lower_is_better: bool = False,
    seed: int | None = 0,
    aggregate: str = "mean",
) -> CompareResult:
    """aggregate="mean": average per case, then over cases (each case counts equally).
    aggregate="pooled": sum over all runs/items / number of items (e.g. detection recall
    over all objects), with cases as clusters for the uncertainty."""
    if margin <= 0:
        raise ValueError("margin must be > 0")
    old_m, new_m = data.case_means()
    sign = -1.0 if lower_is_better else 1.0
    change = sign * (new_m - old_m)  # positive = new is better

    warnings: list[str] = []
    if data.n < 30:
        warnings.append(
            f"Only {data.n} cases. Results at this size are fragile; aim for the suggested size."
        )

    if aggregate not in ("mean", "pooled"):
        raise ValueError("aggregate must be 'mean' or 'pooled'")
    if aggregate == "pooled":
        so = np.array([sign * a.sum() for a in data.old])
        sn = np.array([sign * b.sum() for b in data.new])
        co = np.array([a.size for a in data.old], dtype=float)
        cn = np.array([b.size for b in data.new], dtype=float)
        st = paired_pooled(so, sn, co, cn, confidence, seed=seed)
        kind = "pooled"
        suggested = plan_continuous(margin, st.sd_diff, confidence=confidence) if st.sd_diff > 0 else None
        if data.single_run:
            warnings.append("Every case has one value, so 'pooled' equals 'mean' here.")
    elif data.is_binary and data.single_run and not lower_is_better:
        st = paired_binary(old_m.astype(int).tolist(), new_m.astype(int).tolist(), confidence)
        kind = "binary"
        discord = (st.fixed + st.broke) / st.n
        suggested = (
            plan_binary(margin, discord, confidence=confidence) if discord > 0 else None
        )
    else:
        st = paired_continuous(sign * old_m, sign * new_m, confidence, seed=seed)
        kind = "continuous"
        suggested = (
            plan_continuous(margin, st.sd_diff, confidence=confidence) if st.sd_diff > 0 else None
        )
        if data.n < 20:
            warnings.append("Bootstrap intervals can be too narrow below ~20 cases.")

    if not np.isfinite(st.ci_low) or not np.isfinite(st.ci_high):
        raise RuntimeError("could not compute a confidence interval for this data")

    verdict = decide(st.ci_low, st.ci_high, margin)

    if kind == "pooled":  # per-case rate change for the list of worse cases
        change = sign * np.array([b.mean() - a.mean() for a, b in zip(data.old, data.new)])
    regressions = sorted(
        ((cid, float(c)) for cid, c in zip(data.case_ids, change) if c < 0),
        key=lambda t: t[1],
    )

    return CompareResult(
        kind=kind,
        stats=st,
        verdict=verdict,
        margin=margin,
        confidence=confidence,
        lower_is_better=lower_is_better,
        n_cases=data.n,
        runs_old=max(a.size for a in data.old),
        runs_new=max(b.size for b in data.new),
        regressions=regressions,
        suggested_n=suggested,
        dropped_old=data.only_in_old,
        dropped_new=data.only_in_new,
        warnings=warnings,
        is_rate=bool(data.is_binary),
    )
