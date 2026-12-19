"""Agreement mode: did the outputs change?

Use it when you have NO correct answers, only the outputs of two systems on the
same inputs, e.g.

* the same package, two versions        (onnxruntime 1.20 vs 1.21)
* two packages / runtimes               (ONNX Runtime vs ncnn)
* full precision vs quantized           (FP32 vs INT8)
* the same LLM before and after a change (exact-match on answers)

For every case we decide "changed" or "unchanged":

* ``exact``   - outputs must be equal (labels, class ids, text, JSON values)
* ``numeric`` - number / vector outputs must agree within rtol/atol
                (like numpy.allclose); tiny float noise is not a change
* ``argmax``  - vector outputs (logits, probabilities): only the top-1 class
                counts; numeric drift is still reported

Then the share of changed cases gets an exact (Clopper-Pearson) confidence
interval, compared with the largest change rate you accept:

    upper bound < max_change_rate  -> SAFE            (behaviour preserved)
    lower bound > max_change_rate  -> WORSE           (too many outputs changed)
    otherwise                      -> NOT_ENOUGH_DATA (with a suggested size)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import beta

from .align import AlignmentError, Record, align
from .compare import CompareResult, compare
from .decision import Verdict

MODES = ("auto", "exact", "numeric", "argmax")


@dataclass(frozen=True)
class OutputRecord:
    case_id: str
    value: Any
    target: Any = None


@dataclass
class ChangedCase:
    case_id: str
    old: Any
    new: Any
    max_abs_diff: float | None = None


@dataclass
class AgreementResult:
    mode: str
    n_cases: int
    n_changed: int
    change_rate: float
    ci_low: float
    ci_high: float
    max_change_rate: float
    confidence: float
    verdict: Verdict
    rtol: float | None = None
    atol: float | None = None
    suggested_n: int | None = None
    shape_mismatches: int = 0
    max_abs_diff: float | None = None  # over all numeric cases
    median_case_max_abs_diff: float | None = None
    p99_case_max_abs_diff: float | None = None
    changed: list[ChangedCase] = field(default_factory=list)
    dropped_old: list[str] = field(default_factory=list)
    dropped_new: list[str] = field(default_factory=list)
    accuracy: CompareResult | None = None
    warnings: list[str] = field(default_factory=list)
    method: str = "exact Clopper-Pearson interval on the share of changed cases"


# ----------------------------------------------------------------- helpers


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _is_numeric(x: Any) -> bool:
    if _is_number(x):
        return True
    if isinstance(x, (list, tuple)) and len(x) > 0:
        return all(_is_numeric(v) for v in x)
    return False


def _norm_text(x: Any) -> Any:
    if isinstance(x, str):
        return " ".join(x.split())
    return x


def _pair(
    old: list[OutputRecord], new: list[OutputRecord], allow_missing: bool
) -> tuple[list[str], dict, dict, list[str], list[str]]:
    def index(recs: list[OutputRecord], label: str) -> dict[str, OutputRecord]:
        out: dict[str, OutputRecord] = {}
        for r in recs:
            if r.case_id in out:
                raise AlignmentError(
                    f"{label}: case '{r.case_id}' appears twice (agreement mode expects one output per case)"
                )
            out[r.case_id] = r
        if not out:
            raise AlignmentError(f"{label}: no outputs")
        return out

    o, w = index(old, "old"), index(new, "new")
    only_old, only_new = sorted(set(o) - set(w)), sorted(set(w) - set(o))
    if (only_old or only_new) and not allow_missing:
        raise AlignmentError(
            f"{len(only_old)} case(s) only in old and {len(only_new)} only in new "
            f"(e.g. {(only_old + only_new)[:5]}). Both runs must use the same inputs. "
            "Use --allow-missing to drop them (they will be listed in the report)."
        )
    common = sorted(set(o) & set(w))
    if not common:
        raise AlignmentError("old and new have no case_id in common")
    return common, o, w, only_old, only_new


def change_rate_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval: never narrower than it should be.

    Closed form via the beta distribution (same result as
    scipy.stats.binomtest(...).proportion_ci(method="exact"), much faster).
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    a = (1 - confidence) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def plan_change_rate(
    max_change_rate: float, expected_rate: float = 0.0, confidence: float = 0.95
) -> int | None:
    """Smallest n for which the upper bound falls below max_change_rate,
    if the change rate observed is exactly ``expected_rate``. None if impossible."""
    if not 0 < max_change_rate < 1:
        raise ValueError("max_change_rate must be between 0 and 1")
    if expected_rate >= max_change_rate:
        return None
    if expected_rate == 0:
        alpha = (1 - confidence) / 2
        return math.ceil(math.log(alpha) / math.log(1 - max_change_rate))

    def ok(n: int) -> bool:
        return change_rate_ci(round(expected_rate * n), n, confidence)[1] < max_change_rate

    hi = 16
    while not ok(hi):
        hi *= 2
        if hi > 50_000_000:
            return None
    lo = hi // 2
    while lo + 1 < hi:  # the bound is not perfectly monotone in n; this is a rough guide
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _short(x: Any, width: int = 40) -> str:
    s = repr(x) if not isinstance(x, str) else x
    return s if len(s) <= width else s[: width - 3] + "..."


# -------------------------------------------------------------------- main


def compare_outputs(
    old: list[OutputRecord],
    new: list[OutputRecord],
    max_change_rate: float,
    *,
    mode: str = "auto",
    rtol: float = 1e-4,
    atol: float = 1e-5,
    normalize_text: bool = False,
    allow_missing: bool = False,
    confidence: float = 0.95,
    accuracy_margin: float | None = None,
) -> AgreementResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not 0 < max_change_rate < 1:
        raise ValueError("max_change_rate must be between 0 and 1 (e.g. 0.01 = 1%)")

    ids, o, w, only_old, only_new = _pair(old, new, allow_missing)

    if mode == "auto":
        numeric = all(_is_numeric(o[c].value) and _is_numeric(w[c].value) for c in ids)
        mode = "numeric" if numeric else "exact"
    if mode in ("numeric", "argmax"):
        bad = [c for c in ids if not (_is_numeric(o[c].value) and _is_numeric(w[c].value))]
        if bad:
            raise ValueError(f"mode '{mode}' needs numbers or number lists; e.g. case '{bad[0]}' is not")

    changed: list[ChangedCase] = []
    case_max_diffs: list[float] = []
    shape_mismatch = 0

    for c in ids:
        a, b = o[c].value, w[c].value
        if mode == "exact":
            if normalize_text:
                a, b = _norm_text(a), _norm_text(b)
            if a != b:
                changed.append(ChangedCase(c, a, b))
            continue

        xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if xa.shape != xb.shape:
            shape_mismatch += 1
            changed.append(ChangedCase(c, f"shape {xa.shape}", f"shape {xb.shape}"))
            continue
        diff = np.abs(xa - xb)
        both_nan = np.isnan(xa) & np.isnan(xb)
        diff = np.where(both_nan, 0.0, diff)
        cmax = float(np.nanmax(diff)) if diff.size else 0.0
        if np.isnan(diff).any():  # NaN on one side only
            cmax = float("inf")
        case_max_diffs.append(cmax)

        if mode == "numeric":
            if not np.allclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True):
                changed.append(ChangedCase(c, _short(a), _short(b), cmax))
        else:  # argmax
            if xa.ndim == 0:
                raise ValueError("argmax mode needs vector outputs (e.g. logits per class)")
            ia, ib = int(np.argmax(xa)), int(np.argmax(xb))
            if ia != ib:
                changed.append(ChangedCase(c, f"class {ia}", f"class {ib}", cmax))

    n, k = len(ids), len(changed)
    lo, hi = change_rate_ci(k, n, confidence)
    if hi < max_change_rate:
        verdict = Verdict.SAFE
    elif lo > max_change_rate:
        verdict = Verdict.WORSE
    else:
        verdict = Verdict.NOT_ENOUGH_DATA

    warnings: list[str] = []
    if shape_mismatch:
        warnings.append(f"{shape_mismatch} case(s) have outputs of different shapes (counted as changed).")
    if mode == "exact" and not normalize_text and any(
        isinstance(o[c].value, str) for c in ids[:50]
    ):
        warnings.append("Text is compared exactly; use --normalize-text to ignore whitespace differences.")

    diffs = np.array(case_max_diffs) if case_max_diffs else None
    finite = diffs[np.isfinite(diffs)] if diffs is not None else None

    if mode == "numeric" and n and k / n > 0.5 and finite is not None and finite.size:
        warnings.append(
            f"Most cases differ slightly (typical max |diff| {np.median(finite):.3g}). If this is "
            "harmless float noise between versions/runtimes, raise --atol/--rtol, or for "
            "classifiers use --mode argmax to compare only the predicted class."
        )

    # Optional: accuracy against targets, using the main paired engine.
    acc = None
    if accuracy_margin is not None:
        acc = _accuracy(ids, o, w, mode, normalize_text, accuracy_margin, confidence)
        if acc is None:
            warnings.append("--margin given, but not every case has a target in both files; accuracy skipped.")

    return AgreementResult(
        mode=mode,
        n_cases=n,
        n_changed=k,
        change_rate=k / n,
        ci_low=lo,
        ci_high=hi,
        max_change_rate=max_change_rate,
        confidence=confidence,
        verdict=verdict,
        rtol=rtol if mode == "numeric" else None,
        atol=atol if mode == "numeric" else None,
        suggested_n=None if verdict is not Verdict.NOT_ENOUGH_DATA
        else plan_change_rate(max_change_rate, k / n, confidence),
        shape_mismatches=shape_mismatch,
        max_abs_diff=float(diffs.max()) if diffs is not None and diffs.size else None,
        median_case_max_abs_diff=float(np.median(finite)) if finite is not None and finite.size else None,
        p99_case_max_abs_diff=float(np.percentile(finite, 99)) if finite is not None and finite.size else None,
        changed=changed,
        dropped_old=only_old,
        dropped_new=only_new,
        accuracy=acc,
        warnings=warnings,
    )


def _accuracy(ids, o, w, mode, normalize_text, margin, confidence) -> CompareResult | None:
    if any(o[c].target is None or w[c].target is None for c in ids):
        return None
    for c in ids:
        if o[c].target != w[c].target:
            raise AlignmentError(f"case '{c}' has different targets in old and new")

    def correct(value: Any, target: Any) -> float:
        if mode == "argmax":
            return float(int(np.argmax(np.asarray(value, dtype=float))) == int(target))
        if normalize_text:
            value, target = _norm_text(value), _norm_text(target)
        if _is_number(value) and _is_number(target):
            return float(value == target)
        return float(value == target or str(value) == str(target))

    old_r = [Record(c, correct(o[c].value, o[c].target)) for c in ids]
    new_r = [Record(c, correct(w[c].value, w[c].target)) for c in ids]
    return compare(align(old_r, new_r), margin, confidence=confidence)
