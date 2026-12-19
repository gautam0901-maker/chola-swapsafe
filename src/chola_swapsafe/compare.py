"""Run the right paired analysis and produce a verdict."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .align import AlignedData
from .decision import Verdict, decide
from .planner import plan_binary, plan_continuous
from .stats_binary import PairedBinaryResult, paired_binary
from .stats_continuous import PairedContinuousResult, paired_continuous


@dataclass
class CompareResult:
    kind: str  # "binary" or "continuous"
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


def compare(
    data: AlignedData,
    margin: float,
    *,
    confidence: float = 0.95,
    lower_is_better: bool = False,
    seed: int | None = 0,
) -> CompareResult:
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

    if data.is_binary and data.single_run and not lower_is_better:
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
    )
