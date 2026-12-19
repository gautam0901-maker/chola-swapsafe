"""Pair the old and new results case by case.

This is the "how do the old and the new model line up" step. Both result sets
must come from the SAME test cases. We never compare two averages from
different cases: every case is matched by its ``case_id``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np


class AlignmentError(ValueError):
    """Raised when the two result sets cannot be paired safely."""


@dataclass(frozen=True)
class Record:
    """One scored output: case ``case_id``, repetition ``run``, score ``score``."""

    case_id: str
    score: float
    run: int = 0
    slice: str | None = None


@dataclass
class AlignedData:
    case_ids: list[str]
    old: list[np.ndarray]  # scores per case (one entry per run)
    new: list[np.ndarray]
    slices: list[str | None]
    only_in_old: list[str] = field(default_factory=list)
    only_in_new: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.case_ids)

    @property
    def is_binary(self) -> bool:
        vals = np.concatenate(self.old + self.new) if self.n else np.array([])
        return bool(vals.size) and bool(np.all((vals == 0) | (vals == 1)))

    @property
    def single_run(self) -> bool:
        return all(a.size == 1 for a in self.old) and all(b.size == 1 for b in self.new)

    def case_means(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-case mean score for old and new (repeated runs are averaged per case)."""
        return (
            np.array([a.mean() for a in self.old], dtype=float),
            np.array([b.mean() for b in self.new], dtype=float),
        )


def _group(records: Iterable[Record], label: str) -> tuple[dict, dict]:
    scores: dict[str, dict[int, float]] = defaultdict(dict)
    slices: dict[str, str | None] = {}
    for r in records:
        cid = str(r.case_id)
        if not np.isfinite(r.score):
            raise AlignmentError(f"{label}: case '{cid}' run {r.run} has a non-finite score")
        if r.run in scores[cid]:
            raise AlignmentError(
                f"{label}: case '{cid}' run {r.run} appears twice. "
                "If you ran each case several times, give each repetition a different 'run' value."
            )
        scores[cid][r.run] = float(r.score)
        if cid in slices and slices[cid] != r.slice:
            raise AlignmentError(f"{label}: case '{cid}' has two different slices")
        slices[cid] = r.slice
    return scores, slices


def align(
    old: Iterable[Record], new: Iterable[Record], *, allow_missing: bool = False
) -> AlignedData:
    """Match old and new results by case_id.

    Cases present in only one side are an error by default, because silently
    dropping them can hide exactly the cases where the new model broke
    (e.g. it crashed or timed out). Use ``allow_missing=True`` to drop them
    and report them instead.
    """
    old_s, old_sl = _group(old, "old")
    new_s, new_sl = _group(new, "new")
    if not old_s or not new_s:
        raise AlignmentError("one of the result sets is empty")

    only_old = sorted(set(old_s) - set(new_s))
    only_new = sorted(set(new_s) - set(old_s))
    if (only_old or only_new) and not allow_missing:
        raise AlignmentError(
            f"{len(only_old)} case(s) only in old and {len(only_new)} only in new "
            f"(e.g. {(only_old + only_new)[:5]}). Both runs must use the same test cases. "
            "Use --allow-missing to drop them (they will be listed in the report)."
        )

    common = sorted(set(old_s) & set(new_s))
    if not common:
        raise AlignmentError("old and new have no case_id in common")

    slices = []
    for cid in common:
        a, b = old_sl.get(cid), new_sl.get(cid)
        if a is not None and b is not None and a != b:
            raise AlignmentError(f"case '{cid}' has slice '{a}' in old but '{b}' in new")
        slices.append(a if a is not None else b)

    return AlignedData(
        case_ids=common,
        old=[np.array([old_s[c][k] for k in sorted(old_s[c])]) for c in common],
        new=[np.array([new_s[c][k] for k in sorted(new_s[c])]) for c in common],
        slices=slices,
        only_in_old=only_old,
        only_in_new=only_new,
    )
