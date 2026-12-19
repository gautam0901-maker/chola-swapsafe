"""Turn a confidence interval into a plain verdict.

The question is NOT "is there any difference?" but "is the new system
NOT WORSE than the old one by more than the margin I accept?"
(a non-inferiority question, as used in clinical trials).

With a two-sided 95% CI [low, high] for (new - old) and a margin m > 0:

    low  > 0          -> BETTER           (statistically better)
    low  > -m         -> SAFE             (at most m worse, with 95% confidence)
    high < -m         -> WORSE            (worse by more than the margin)
    otherwise         -> NOT_ENOUGH_DATA  (the interval is too wide to decide)

A 95% two-sided CI corresponds to a one-sided test at alpha = 0.025.
"""

from __future__ import annotations

from enum import Enum


class Verdict(str, Enum):
    BETTER = "BETTER"
    SAFE = "SAFE"
    WORSE = "WORSE"
    NOT_ENOUGH_DATA = "NOT_ENOUGH_DATA"

    @property
    def exit_code(self) -> int:
        return {"BETTER": 0, "SAFE": 0, "WORSE": 1, "NOT_ENOUGH_DATA": 2}[self.value]

    @property
    def headline(self) -> str:
        return {
            "BETTER": "SAFE TO SWITCH - the new system is better",
            "SAFE": "SAFE TO SWITCH",
            "WORSE": "WORSE - do not switch",
            "NOT_ENOUGH_DATA": "NOT ENOUGH DATA - cannot decide yet",
        }[self.value]


def decide(ci_low: float, ci_high: float, margin: float) -> Verdict:
    if margin <= 0:
        raise ValueError("margin must be > 0 (the largest drop you would accept)")
    if ci_low > ci_high:
        raise ValueError("ci_low must be <= ci_high")
    if ci_low > 0:
        return Verdict.BETTER
    if ci_low > -margin:
        return Verdict.SAFE
    if ci_high < -margin:
        return Verdict.WORSE
    return Verdict.NOT_ENOUGH_DATA
