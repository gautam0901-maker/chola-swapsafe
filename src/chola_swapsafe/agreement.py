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
* ``structured`` - any JSON-like output (dicts, lists, arrays from ``swapsafe
                record``): field-by-field, with a summary of WHAT changed
                (values, new/removed fields, longer/shorter lists, shape, dtype)

Crashes are compared too (``error`` field): a case where the new system crashes
and the old one did not ("new crash") always counts as changed. If both files
have ``time_ms``, the speed change is reported (geometric mean ratio with CI).

Then the share of changed cases gets an exact (Clopper-Pearson) confidence
interval, compared with the largest change rate you accept:

    upper bound < max_change_rate  -> SAFE            (behaviour preserved)
    lower bound > max_change_rate  -> WORSE           (too many outputs changed)
    otherwise                      -> NOT_ENOUGH_DATA (with a suggested size)
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import beta
from scipy.stats import t as student_t

from .align import AlignmentError, Record, align
from .compare import CompareResult, compare
from .decision import Verdict
from .serialize import is_array
from .structdiff import PathChange, Tally, diff_values, summarize

MODES = ("auto", "exact", "numeric", "argmax", "structured")


@dataclass(frozen=True)
class OutputRecord:
    case_id: str
    value: Any
    target: Any = None
    error: Any = None  # e.g. {"type": "ValueError", "message": "..."} when the call crashed
    time_ms: float | None = None
    warnings: Any = None  # list of {"category": ..., "message": ...} recorded during the call


@dataclass
class ChangedCase:
    case_id: str
    old: Any
    new: Any
    max_abs_diff: float | None = None
    summary: str | None = None  # structured mode / crashes: human-readable description
    diffs: list = field(default_factory=list)  # structured mode: all Diff objects of this case
    rel: float | None = None  # largest relative number change in this case
    unstable: bool = False  # also changes WITHOUT the update (seen in the baseline)


@dataclass
class Crash:
    case_id: str
    type: str
    message: str


@dataclass
class SpeedResult:
    n: int
    ratio: float  # geometric mean of new/old time; > 1 = new is slower
    ci_low: float
    ci_high: float
    median_old_ms: float
    median_new_ms: float
    max_slowdown: float | None = None
    verdict: Verdict | None = None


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
    new_crashes: list[Crash] = field(default_factory=list)
    fixed_crashes: list[Crash] = field(default_factory=list)
    crash_changed: int = 0  # both crash, different exception type
    both_crash: int = 0
    path_changes: list[PathChange] = field(default_factory=list)
    speed: SpeedResult | None = None
    warning_summary: list[dict] = field(default_factory=list)  # [{category, message, old, new}]
    baseline_used: bool = False
    unstable_ids: list[str] = field(default_factory=list)  # change between two OLD recordings
    rules_used: list[dict] = field(default_factory=list)  # per-rule: cases, accepted changes
    skipped_ids: list[str] = field(default_factory=list)  # left out by a 'skip' rule
    accepted_by_rules: list[str] = field(default_factory=list)  # changed by default, same under the rules
    groups: list[dict] = field(default_factory=list)  # by case-id prefix before "/": [{group, cases, changed}]
    changed_with_old_warning: int = 0  # changed cases that had a warning in the OLD version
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


def _unwrap(v: Any) -> Any:
    """Arrays saved by `swapsafe record` -> plain nested lists (for numeric/argmax)."""
    return v["__ndarray__"] if is_array(v) and "__ndarray__" in v else v


def _needs_structure(v: Any) -> bool:
    if isinstance(v, dict):
        return True
    if isinstance(v, (list, tuple)):
        return any(_needs_structure(x) for x in v)
    return False


def _err_type(e: Any) -> str:
    return str(e.get("type", "Error")) if isinstance(e, dict) else str(e)


def _err_msg(e: Any) -> str:
    return str(e.get("message", "")) if isinstance(e, dict) else ""


def speed_change(
    old_ms: list[float], new_ms: list[float], confidence: float = 0.95,
    max_slowdown: float | None = None,
) -> SpeedResult | None:
    """Paired speed comparison on log(new/old): geometric-mean ratio with a t interval."""
    pairs = [(a, b) for a, b in zip(old_ms, new_ms) if a and b and a > 0 and b > 0]
    if len(pairs) < 2:
        return None
    logs = np.log(np.array([b for _, b in pairs]) / np.array([a for a, _ in pairs]))
    n, m = len(logs), float(logs.mean())
    sd = float(logs.std(ddof=1))
    half = float(student_t.ppf(0.5 + confidence / 2, n - 1)) * sd / math.sqrt(n) if sd > 0 else 0.0
    lo, hi = math.exp(m - half), math.exp(m + half)
    verdict = None
    if max_slowdown is not None:
        if max_slowdown <= 0:
            raise ValueError("max_slowdown must be > 0 (e.g. 1.2 = at most 20% slower)")
        verdict = (Verdict.SAFE if hi < max_slowdown
                   else Verdict.WORSE if lo > max_slowdown else Verdict.NOT_ENOUGH_DATA)
    return SpeedResult(
        n=n, ratio=math.exp(m), ci_low=lo, ci_high=hi,
        median_old_ms=float(statistics.median(a for a, _ in pairs)),
        median_new_ms=float(statistics.median(b for _, b in pairs)),
        max_slowdown=max_slowdown, verdict=verdict,
    )


def _credit_rules(cr, a, b, plain, rules, rtol, atol, normalize_text, rule_stats) -> None:
    """A case changed under the default comparison but not under the rules: which rule(s)
    accepted it? Leave each rule out in turn; the rules without which the case would still
    change get the credit, together with the size of the differences they accept."""
    from .rules import CaseRule
    credited = False
    for r in cr.rules:
        rest = [x for x in cr.rules if x is not r]
        without = diff_values(a, b, rule=CaseRule(rest, rtol, atol, normalize_text)) if rest else plain
        if without:
            credited = True
            st = rule_stats[r.pattern]
            st["accepted"] += 1
            mx = [d.detail for d in without if d.kind == "value" and d.detail is not None]
            if mx:
                st["accepted_max"] = max(st["accepted_max"] or 0.0, max(mx))
    if not credited:  # several rules each accept it on their own
        for r in cr.rules:
            rule_stats[r.pattern]["accepted"] += 1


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
    max_slowdown: float | None = None,
    baseline: list[OutputRecord] | None = None,
    rules: Any = None,
) -> AgreementResult:
    """``baseline``: a second recording of the OLD system. Cases whose output differs between
    the two old recordings are unstable (non-deterministic): they are listed separately and
    left out of the verdict, so noise is not mistaken for an effect of the update."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not 0 < max_change_rate < 1:
        raise ValueError("max_change_rate must be between 0 and 1 (e.g. 0.01 = 1%)")

    ids, o, w, only_old, only_new = _pair(old, new, allow_missing)
    # per-case rules (COMPARE in the harness / --rules file)
    case_rules: dict = {}
    skipped: list[str] = []
    if rules:
        if mode not in ("auto", "structured"):
            raise ValueError(f"comparison rules need --mode structured (or auto), not '{mode}'")
        mode = "structured"
        for c in ids:
            cr = rules.for_case(c, rtol, atol, normalize_text)
            if cr is None:
                continue
            if cr.skip:
                skipped.append(c)
            else:
                case_rules[c] = cr
        if skipped:
            ids = [c for c in ids if c not in set(skipped)]
            if not ids:
                raise ValueError("every case is skipped by the comparison rules")
    rule_stats = {r.pattern: {"pattern": r.pattern, "options": r.describe(), "reason": r.reason,
                              "source": r.source, "cases": 0, "accepted": 0, "accepted_max": None}
                  for r in (rules.rules if rules else [])}
    accepted_cases: list[str] = []
    for c in skipped:
        for r in rules.rules:
            if r.matches(c):
                rule_stats[r.pattern]["cases"] += 1
    ok_ids = [c for c in ids if o[c].error is None and w[c].error is None]

    if mode == "auto":
        vals = [o[c].value for c in ok_ids] + [w[c].value for c in ok_ids]
        if any(_needs_structure(v) for v in vals):
            mode = "structured"
        elif vals and all(_is_numeric(v) for v in vals):
            mode = "numeric"
        else:
            mode = "exact"
    if mode in ("numeric", "argmax"):
        bad = [c for c in ok_ids
               if not (_is_numeric(_unwrap(o[c].value)) and _is_numeric(_unwrap(w[c].value)))]
        if bad:
            raise ValueError(f"mode '{mode}' needs numbers or number lists; e.g. case '{bad[0]}' is not")

    changed: list[ChangedCase] = []
    case_max_diffs: list[float] = []
    shape_mismatch = 0
    new_crashes: list[Crash] = []
    fixed_crashes: list[Crash] = []
    crash_changed = both_crash = 0
    per_case_diffs: list[list] = []
    tally = Tally()

    # noise baseline first, so that unstable cases stay out of every count below
    unstable: set[str] = set()
    if baseline is not None:
        base = compare_outputs(old, baseline, 0.5, mode=mode, rtol=rtol, atol=atol,
                               normalize_text=normalize_text, allow_missing=True,
                               confidence=confidence, rules=rules)
        unstable = {ch.case_id for ch in base.changed} & set(ids)
        if len(unstable) == len(ids):
            raise ValueError("every case differs between the two OLD recordings (baseline); "
                             "outputs are not deterministic, so nothing can be compared")

    for c in ids:
        eo, ew = o[c].error, w[c].error
        # --- crashes first
        if eo is not None or ew is not None:
            if eo is None:
                new_crashes.append(Crash(c, _err_type(ew), _err_msg(ew)))
                changed.append(ChangedCase(c, "ok", "crash",
                                           summary=f"NEW CRASH {_err_type(ew)}: {_short(_err_msg(ew), 60)}"))
            elif ew is None:
                fixed_crashes.append(Crash(c, _err_type(eo), _err_msg(eo)))
                changed.append(ChangedCase(c, "crash", "ok",
                                           summary=f"crash FIXED (was {_err_type(eo)})"))
            else:
                both_crash += 1
                if _err_type(eo) != _err_type(ew):
                    crash_changed += 1
                    changed.append(ChangedCase(c, _err_type(eo), _err_type(ew),
                                               summary=f"crash type {_err_type(eo)} -> {_err_type(ew)}"))
            continue

        a, b = o[c].value, w[c].value
        if mode == "structured":
            noisy = c in unstable
            cr = case_rules.get(c)
            diffs = diff_values(a, b, rtol=rtol, atol=atol, normalize_text=normalize_text,
                                tally=Tally() if noisy else tally, rule=cr)
            if cr is not None:
                for r in cr.rules:
                    rule_stats[r.pattern]["cases"] += 1
                plain = diff_values(a, b, rtol=rtol, atol=atol, normalize_text=normalize_text)
                if plain and not diffs and not noisy:
                    accepted_cases.append(c)
                    _credit_rules(cr, a, b, plain, rules, rtol, atol, normalize_text, rule_stats)
            if not noisy:
                per_case_diffs.append(diffs)
            if diffs:
                more = f" (+{len(diffs) - 1} more)" if len(diffs) > 1 else ""
                rels = [d.rel for d in diffs if d.rel is not None]
                mxs = [d.detail for d in diffs if d.kind == "value" and d.detail is not None]
                changed.append(ChangedCase(c, None, None, max(mxs) if mxs else None,
                                           summary=diffs[0].short() + more, diffs=diffs,
                                           rel=max(rels) if rels else None))
            continue

        if mode == "exact":
            if normalize_text:
                a, b = _norm_text(a), _norm_text(b)
            if a != b:
                rel = None
                if _is_number(a) and _is_number(b):
                    rel = abs(b - a) / max(abs(a), abs(b), 1e-12)
                changed.append(ChangedCase(c, a, b, rel=rel))
            continue

        a, b = _unwrap(a), _unwrap(b)
        xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if xa.shape != xb.shape:
            shape_mismatch += 1
            changed.append(ChangedCase(c, f"shape {xa.shape}", f"shape {xb.shape}"))
            continue
        with np.errstate(invalid="ignore"):
            diff = np.abs(xa - xb)
        both_nan = np.isnan(xa) & np.isnan(xb)
        diff = np.where(both_nan, 0.0, diff)
        cmax = float(np.nanmax(diff)) if diff.size and not np.isnan(diff).all() else 0.0
        if np.isnan(diff).any():  # NaN on one side only
            cmax = float("inf")
        case_max_diffs.append(cmax)

        with np.errstate(invalid="ignore"):
            scale = max(float(np.nanmax(np.abs(xa))) if np.isfinite(xa).any() else 0.0,
                        float(np.nanmax(np.abs(xb))) if np.isfinite(xb).any() else 0.0, 1e-12)
        crel = cmax / scale if math.isfinite(cmax) else math.inf
        if mode == "numeric":
            if not np.allclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True):
                changed.append(ChangedCase(c, _short(a), _short(b), cmax, rel=crel))
        else:  # argmax
            if xa.ndim == 0:
                raise ValueError("argmax mode needs vector outputs (e.g. logits per class)")
            ia, ib = int(np.argmax(xa)), int(np.argmax(xb))
            if ia != ib:
                changed.append(ChangedCase(c, f"class {ia}", f"class {ib}", cmax, rel=crel))

    # most important first: new crashes, then changed crashes, then fixed crashes, then the rest
    def _rank(ch: ChangedCase) -> int:
        if ch.summary and ch.summary.startswith("NEW CRASH"):
            return 0
        if ch.summary and ch.summary.startswith("crash type"):
            return 1
        if ch.summary and ch.summary.startswith("crash FIXED"):
            return 2
        return 3
    changed.sort(key=_rank)  # stable: case order is kept inside each group

    if unstable:
        for ch in changed:
            ch.unstable = ch.case_id in unstable
        changed.sort(key=lambda ch: ch.unstable)  # real changes first, noise last

    n = len(ids) - len(unstable)
    k = sum(1 for ch in changed if not ch.unstable)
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
    if mode in ("exact", "structured") and not normalize_text and any(
        isinstance(o[c].value, str) for c in ok_ids[:50]
    ):
        warnings.append("Text is compared exactly; use --normalize-text to ignore whitespace differences.")
    if both_crash:
        warnings.append(f"{both_crash} case(s) crash in BOTH versions (same type = not counted as changed).")

    diffs = np.array(case_max_diffs) if case_max_diffs else None
    finite = diffs[np.isfinite(diffs)] if diffs is not None else None

    if mode == "numeric" and n and k / n > 0.5 and finite is not None and finite.size:
        warnings.append(
            f"Most cases differ slightly (typical max |diff| {np.median(finite):.3g}). If this is "
            "harmless float noise between versions/runtimes, raise --atol/--rtol, or for "
            "classifiers use --mode argmax to compare only the predicted class."
        )

    path_changes = summarize(per_case_diffs, n, tally) if mode == "structured" else []
    if mode == "structured" and ok_ids and n and k / n > 0.5:
        vals = [p for p in path_changes if p.kind == "value" and p.max_abs_diff is not None]
        if vals and all(p.max_abs_diff < 1e-2 for p in vals):
            warnings.append("Most changes are small number differences; if that is float noise, "
                            "raise --atol/--rtol.")

    # Optional: accuracy against targets, using the main paired engine.
    acc = None
    if accuracy_margin is not None:
        acc = _accuracy(ids, o, w, mode, normalize_text, accuracy_margin, confidence)
        if acc is None:
            warnings.append("--margin given, but not every case has a target in both files; accuracy skipped.")

    # Warnings: which ones appear in old / new, and did old warnings announce the changes?
    wcount: dict = {}
    for side, recs in (("old", o), ("new", w)):
        for c in ids:
            for wm in recs[c].warnings or []:
                if isinstance(wm, dict):
                    key = (str(wm.get("category", "Warning")), str(wm.get("message", ""))[:120])
                    wcount.setdefault(key, {"old": 0, "new": 0})[side] += 1
    warning_summary = [
        {"category": k[0], "message": k[1], "old": v["old"], "new": v["new"]}
        for k, v in sorted(wcount.items(), key=lambda kv: -(kv[1]["old"] + kv[1]["new"]))
    ]
    changed_ids = {ch.case_id for ch in changed if not ch.unstable}
    changed_with_old_warning = sum(1 for c in changed_ids if o[c].warnings)

    # Case ids like "resize/img01" -> per-group summary ("which operation changed?")
    groups: list[dict] = []
    if ids and all("/" in c for c in ids):
        tot: dict = {}
        for c in ids:
            g = c.split("/", 1)[0]
            t = tot.setdefault(g, [0, 0, 0])
            t[0] += 1
            t[1] += c in changed_ids
            t[2] += c in unstable
        if 1 < len(tot) < len(ids):
            groups = [{"group": g, "cases": t[0], "changed": t[1], "unstable": t[2]}
                      for g, t in sorted(tot.items(), key=lambda kv: (-kv[1][1] / kv[1][0], kv[0]))]

    speed = speed_change([o[c].time_ms for c in ok_ids], [w[c].time_ms for c in ok_ids],
                         confidence, max_slowdown)
    if max_slowdown is not None and speed is None:
        warnings.append("--max-slowdown given, but the files have no time_ms; speed not checked.")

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
        rtol=rtol if mode in ("numeric", "structured") else None,
        atol=atol if mode in ("numeric", "structured") else None,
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
        new_crashes=new_crashes,
        fixed_crashes=fixed_crashes,
        crash_changed=crash_changed,
        both_crash=both_crash,
        path_changes=path_changes,
        speed=speed,
        warning_summary=warning_summary,
        changed_with_old_warning=changed_with_old_warning,
        groups=groups,
        baseline_used=baseline is not None,
        unstable_ids=sorted(unstable),
        rules_used=list(rule_stats.values()),
        skipped_ids=skipped,
        accepted_by_rules=accepted_cases,
        warnings=warnings,
    )


def _accuracy(ids, o, w, mode, normalize_text, margin, confidence) -> CompareResult | None:
    if any(o[c].target is None or w[c].target is None for c in ids):
        return None
    for c in ids:
        if o[c].target != w[c].target:
            raise AlignmentError(f"case '{c}' has different targets in old and new")

    def correct(rec: OutputRecord) -> float:
        if rec.error is not None:  # a crash is never a correct answer
            return 0.0
        value, target = _unwrap(rec.value), rec.target
        if mode == "argmax":
            return float(int(np.argmax(np.asarray(value, dtype=float))) == int(target))
        if normalize_text:
            value, target = _norm_text(value), _norm_text(target)
        if _is_number(value) and _is_number(target):
            return float(value == target)
        return float(value == target or str(value) == str(target))

    old_r = [Record(c, correct(o[c])) for c in ids]
    new_r = [Record(c, correct(w[c])) for c in ids]
    return compare(align(old_r, new_r), margin, confidence=confidence)
