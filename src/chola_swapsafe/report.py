"""Human-readable (text / markdown) and machine-readable (JSON) reports."""

from __future__ import annotations

import json
from dataclasses import asdict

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
