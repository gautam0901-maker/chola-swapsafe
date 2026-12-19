"""Human-readable (text / markdown) and machine-readable (JSON) reports."""

from __future__ import annotations

import json
from dataclasses import asdict

from .agreement import AgreementResult, _short
from .compare import CompareResult
from .decision import Verdict


def _pts(x: float, binary: bool) -> str:
    return f"{x * 100:+.1f} pts" if binary else f"{x:+.4g}"


def _case_change(c: float, binary: bool) -> str:
    return "passed before, fails now" if binary else f"{c:+.4g}"


def _explain(r: CompareResult) -> str:
    s, b = r.stats, r.kind == "binary"
    m = _pts(-r.margin, b).lstrip("-+")
    lo = _pts(s.ci_low, b)
    conf = f"{r.confidence:.0%}"
    if r.verdict is Verdict.BETTER:
        return f"With {conf} confidence the new system is better (lower bound {lo})."
    if r.verdict is Verdict.SAFE:
        return (
            f"With {conf} confidence the new system is at most {lo.lstrip('+-')} worse, "
            f"which is inside your {m} margin."
        )
    if r.verdict is Verdict.WORSE:
        return f"With {conf} confidence the new system is worse by more than your {m} margin."
    msg = (
        f"The {conf} interval [{lo}, {_pts(s.ci_high, b)}] still includes drops larger "
        f"than your {m} margin."
    )
    if r.suggested_n:
        msg += f" If the systems are really equal, about {r.suggested_n} cases would be needed to decide."
    return msg


def to_text(r: CompareResult, show_regressions: int = 10) -> str:
    s, b = r.stats, r.kind == "binary"
    lines = ["chola-swapsafe: is the new system safe to switch to?", ""]
    lines.append(f"Cases compared : {r.n_cases} (paired by case_id)")
    if b:
        lines.append("Metric         : pass rate (pass/fail, 1 run per case)")
        lines.append(f"Old / New      : {s.p_old:.1%} / {s.p_new:.1%}")
    else:
        unit = "lower is better" if r.lower_is_better else "higher is better"
        lines.append(
            f"Metric         : score ({unit}; runs per case old={r.runs_old}, new={r.runs_new})"
        )
        lines.append(f"Old / New mean : {s.mean_old:.4g} / {s.mean_new:.4g}")
    lines.append(
        f"Change         : {_pts(s.diff, b)}   {r.confidence:.0%} CI [{_pts(s.ci_low, b)}, "
        f"{_pts(s.ci_high, b)}]   (positive = new is better)"
    )
    if b:
        lines.append(
            f"Changed cases  : {s.fixed + s.broke} (new fixed {s.fixed}, new broke {s.broke})"
            f"   exact McNemar p = {s.mcnemar_p:.3g}"
        )
    else:
        lines.append(
            f"Changed cases  : improved {s.n_improved}, worse {s.n_worse}"
            f"   Wilcoxon p = {s.wilcoxon_p:.3g}"
        )
    lines.append(f"Margin         : new may be at most {_pts(r.margin, b).lstrip('+')} worse")
    lines += ["", f"VERDICT: {r.verdict.headline}", f"  {_explain(r)}"]
    if r.regressions and show_regressions > 0:
        lines += ["", f"Cases where the new system is worse ({len(r.regressions)}):"]
        for cid, c in r.regressions[:show_regressions]:
            lines.append(f"  - {cid}  ({_case_change(c, b)})")
        if len(r.regressions) > show_regressions:
            lines.append(f"  ... and {len(r.regressions) - show_regressions} more")
    if r.dropped_old or r.dropped_new:
        lines += [
            "",
            (
                f"Dropped (not in both): {len(r.dropped_old)} only in old, "
                f"{len(r.dropped_new)} only in new"
            ),
        ]
    for w in r.warnings:
        lines.append(f"Warning: {w}")
    lines.append(f"\nMethod: {s.method}")
    return "\n".join(lines)


def to_markdown(r: CompareResult, show_regressions: int = 10) -> str:
    s, b = r.stats, r.kind == "binary"
    icon = {"BETTER": "✅", "SAFE": "✅", "WORSE": "❌", "NOT_ENOUGH_DATA": "⚠️"}[r.verdict.value]
    out = [
        f"### {icon} swapsafe: {r.verdict.headline}",
        "",
        _explain(r),
        "",
        "| | value |",
        "|---|---|",
        f"| Cases (paired) | {r.n_cases} |",
    ]
    if b:
        out.append(f"| Old / New pass rate | {s.p_old:.1%} / {s.p_new:.1%} |")
        out.append(f"| Fixed / Broke | {s.fixed} / {s.broke} |")
    else:
        out.append(f"| Old / New mean | {s.mean_old:.4g} / {s.mean_new:.4g} |")
    out.append(f"| Change ({r.confidence:.0%} CI) | {_pts(s.diff, b)} [{_pts(s.ci_low, b)}, {_pts(s.ci_high, b)}] |")
    out.append(f"| Margin | {_pts(r.margin, b).lstrip('+')} |")
    if r.regressions and show_regressions > 0:
        out += ["", "<details><summary>Cases where the new system is worse</summary>", ""]
        out += [f"- `{cid}` ({_case_change(c, b)})" for cid, c in r.regressions[:show_regressions]]
        out += ["", "</details>"]
    return "\n".join(out)


def to_json(r: CompareResult) -> str:
    d = asdict(r)
    d["verdict"] = r.verdict.value
    d["stats"] = asdict(r.stats)
    return json.dumps(d, indent=2)


# ------------------------------------------------------------ agreement mode

_AGREE_HEADLINE = {
    "SAFE": "SAFE - outputs are preserved",
    "WORSE": "CHANGED - too many outputs differ",
    "NOT_ENOUGH_DATA": "NOT ENOUGH DATA - cannot decide yet",
}

_MODE_TEXT = {
    "exact": "exact match",
    "numeric": "numbers equal within tolerance",
    "argmax": "same top-1 class (argmax)",
}


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _agree_explain(a: AgreementResult) -> str:
    conf = f"{a.confidence:.0%}"
    if a.verdict is Verdict.SAFE:
        return (
            f"With {conf} confidence at most {_pct(a.ci_high)} of outputs change, "
            f"below your {_pct(a.max_change_rate)} limit."
        )
    if a.verdict is Verdict.WORSE:
        return (
            f"With {conf} confidence at least {_pct(a.ci_low)} of outputs change, "
            f"above your {_pct(a.max_change_rate)} limit."
        )
    msg = (
        f"The {conf} interval [{_pct(a.ci_low)}, {_pct(a.ci_high)}] still includes "
        f"your {_pct(a.max_change_rate)} limit."
    )
    if a.suggested_n:
        msg += f" At the change rate seen here, about {a.suggested_n} cases would be needed to decide."
    elif a.change_rate >= a.max_change_rate:
        msg += " The change rate seen here is already above your limit."
    return msg


def agreement_to_text(a: AgreementResult, show_changed: int = 10) -> str:
    lines = ["chola-swapsafe: does the new system give the same outputs?", ""]
    lines.append(f"Cases compared : {a.n_cases} (paired by case_id)")
    rule = _MODE_TEXT[a.mode]
    if a.mode == "numeric":
        rule += f" (rtol={a.rtol:g}, atol={a.atol:g})"
    lines.append(f"Same means     : {rule}")
    lines.append(
        f"Changed        : {a.n_changed} of {a.n_cases} = {_pct(a.change_rate)}   "
        f"{a.confidence:.0%} CI [{_pct(a.ci_low)}, {_pct(a.ci_high)}]"
    )
    if a.max_abs_diff is not None:
        lines.append(
            f"Number drift   : max |diff| {a.max_abs_diff:.3g}, per-case max |diff| "
            f"median {a.median_case_max_abs_diff:.3g}, p99 {a.p99_case_max_abs_diff:.3g}"
        )
    lines.append(f"Limit          : at most {_pct(a.max_change_rate)} of outputs may change")
    lines += ["", f"VERDICT: {_AGREE_HEADLINE[a.verdict.value]}", f"  {_agree_explain(a)}"]
    if a.changed and show_changed > 0:
        lines += ["", f"Changed cases ({len(a.changed)}):"]
        for ch in a.changed[:show_changed]:
            extra = f"   max |diff| {ch.max_abs_diff:.3g}" if ch.max_abs_diff is not None else ""
            lines.append(f"  - {ch.case_id}: {_short(ch.old)} -> {_short(ch.new)}{extra}")
        if len(a.changed) > show_changed:
            lines.append(f"  ... and {len(a.changed) - show_changed} more")
    if a.accuracy is not None:
        r, s = a.accuracy, a.accuracy.stats
        lines += [
            "",
            "Accuracy against targets (paired):",
            (
                f"  Old / New      : {s.p_old:.1%} / {s.p_new:.1%}   "
                f"change {_pts(s.diff, True)} [{_pts(s.ci_low, True)}, {_pts(s.ci_high, True)}]"
            ),
            f"  VERDICT        : {r.verdict.headline}",
        ]
    if a.dropped_old or a.dropped_new:
        lines.append(
            f"\nDropped (not in both): {len(a.dropped_old)} only in old, {len(a.dropped_new)} only in new"
        )
    for w in a.warnings:
        lines.append(f"Warning: {w}")
    lines.append(f"\nMethod: {a.method}")
    return "\n".join(lines)


def agreement_to_markdown(a: AgreementResult, show_changed: int = 10) -> str:
    icon = {"SAFE": "✅", "WORSE": "❌", "NOT_ENOUGH_DATA": "⚠️"}[a.verdict.value]
    out = [
        f"### {icon} swapsafe diff: {_AGREE_HEADLINE[a.verdict.value]}",
        "",
        _agree_explain(a),
        "",
        "| | value |",
        "|---|---|",
        f"| Cases (paired) | {a.n_cases} |",
        f"| Same means | {_MODE_TEXT[a.mode]} |",
        (
            f"| Changed ({a.confidence:.0%} CI) | {a.n_changed} = {_pct(a.change_rate)} "
            f"[{_pct(a.ci_low)}, {_pct(a.ci_high)}] |"
        ),
        f"| Limit | {_pct(a.max_change_rate)} |",
    ]
    if a.max_abs_diff is not None:
        out.append(f"| Max abs diff | {a.max_abs_diff:.3g} |")
    if a.accuracy is not None:
        s = a.accuracy.stats
        out.append(f"| Accuracy old / new | {s.p_old:.1%} / {s.p_new:.1%} ({a.accuracy.verdict.value}) |")
    if a.changed and show_changed > 0:
        out += ["", "<details><summary>Changed cases</summary>", ""]
        out += [f"- `{c.case_id}`: {_short(c.old)} → {_short(c.new)}" for c in a.changed[:show_changed]]
        out += ["", "</details>"]
    return "\n".join(out)


def agreement_to_json(a: AgreementResult) -> str:
    d = asdict(a)
    d["verdict"] = a.verdict.value
    if a.accuracy is not None:
        d["accuracy"] = json.loads(to_json(a.accuracy))
    return json.dumps(d, indent=2, default=str)
