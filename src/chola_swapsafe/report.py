"""Human-readable (text / markdown) and machine-readable (JSON) reports."""

from __future__ import annotations

import json
from dataclasses import asdict

from .agreement import AgreementResult, _short
from .compare import CompareResult
from .decision import Verdict


def _pts(x: float, binary: bool) -> str:
    return f"{x * 100:+.2f} pts" if binary else f"{x:+.4g}"


def _case_change(c: float, binary: bool, rate: bool = False) -> str:
    if binary:
        return "passed before, fails now"
    return _pts(c, True) if rate else f"{c:+.4g}"


def _explain(r: CompareResult) -> str:
    s, b = r.stats, (r.kind == "binary" or r.is_rate)
    m = _pts(-r.margin, b).lstrip("-+")
    lo = _pts(s.ci_low, b)
    conf = f"{r.confidence:.0%}"
    if r.verdict is Verdict.BETTER:
        return f"With {conf} confidence the new system is better (by at least {lo.lstrip('+-')})."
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
    if s.ci_high < 0:
        msg = (
            f"The new system is WORSE (the whole {conf} interval [{lo}, {_pts(s.ci_high, b)}] "
            f"is below 0), but it is not yet clear whether by more than your {m} margin."
        )
    if r.suggested_n:
        msg += f" If the systems are really equal, about {r.suggested_n} cases would be needed to decide."
    return msg


def to_text(r: CompareResult, show_regressions: int = 10) -> str:
    s, b = r.stats, (r.kind == "binary" or r.is_rate)
    lines = ["chola-swapsafe: is the new system safe to switch to?", ""]
    lines.append(f"Cases compared : {r.n_cases} (paired by case_id)")
    if r.kind == "binary":
        lines.append("Metric         : pass rate (pass/fail, 1 run per case)")
        lines.append(f"Old / New      : {s.p_old:.1%} / {s.p_new:.1%}")
    elif r.kind == "pooled":
        unit = "lower is better" if r.lower_is_better else "higher is better"
        sgn = -1 if r.lower_is_better else 1
        lines.append(f"Metric         : pooled rate = sum of all items / number of items ({unit}; "
                     f"cases are clusters, up to {max(r.runs_old, r.runs_new)} items per case)")
        if r.is_rate:
            lines.append(f"Old / New      : {sgn * s.mean_old:.2%} / {sgn * s.mean_new:.2%}")
        else:
            lines.append(f"Old / New mean : {sgn * s.mean_old:.4g} / {sgn * s.mean_new:.4g}")
    else:
        unit = "lower is better" if r.lower_is_better else "higher is better"
        sgn = -1 if r.lower_is_better else 1
        lines.append(
            f"Metric         : score ({unit}; runs per case old={r.runs_old}, new={r.runs_new})"
        )
        lines.append(f"Old / New mean : {sgn * s.mean_old:.4g} / {sgn * s.mean_new:.4g}")
    if r.lower_is_better:  # show plain units: new - old, where a rise is bad
        lines.append(
            f"Change         : {_pts(-s.diff, b)}   {r.confidence:.0%} CI [{_pts(-s.ci_high, b)}, "
            f"{_pts(-s.ci_low, b)}]   (new - old; lower is better)"
        )
    else:
        lines.append(
            f"Change         : {_pts(s.diff, b)}   {r.confidence:.0%} CI [{_pts(s.ci_low, b)}, "
            f"{_pts(s.ci_high, b)}]   (positive = new is better)"
        )
    if r.kind == "binary":
        lines.append(
            f"Changed cases  : {s.fixed + s.broke} (new fixed {s.fixed}, new broke {s.broke})"
            f"   exact McNemar p = {s.mcnemar_p:.3g}"
        )
    else:
        lines.append(
            f"Changed cases  : improved {s.n_improved}, worse {s.n_worse}"
            f"   Wilcoxon p = {s.wilcoxon_p:.3g}"
        )
    if r.lower_is_better:
        lines.append(f"Margin         : new may be at most {_pts(r.margin, b).lstrip('+')} higher")
    else:
        lines.append(f"Margin         : new may be at most {_pts(r.margin, b).lstrip('+')} worse")
    lines += ["", f"VERDICT: {r.verdict.headline}", f"  {_explain(r)}"]
    if r.regressions and show_regressions > 0:
        lines += ["", f"Cases where the new system is worse ({len(r.regressions)}):"]
        for cid, c in r.regressions[:show_regressions]:
            shown = -c if r.lower_is_better else c
            lines.append(f"  - {cid}  ({_case_change(shown, r.kind == 'binary', b)})")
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
    s, b = r.stats, (r.kind == "binary" or r.is_rate)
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
    if r.kind == "binary":
        out.append(f"| Old / New pass rate | {s.p_old:.1%} / {s.p_new:.1%} |")
        out.append(f"| Fixed / Broke | {s.fixed} / {s.broke} |")
    else:
        sgn = -1 if r.lower_is_better else 1
        out.append(f"| Old / New mean | {sgn * s.mean_old:.4g} / {sgn * s.mean_new:.4g} |")
    if r.lower_is_better:
        out.append(f"| Change new − old ({r.confidence:.0%} CI, lower is better) | {_pts(-s.diff, b)} "
                   f"[{_pts(-s.ci_high, b)}, {_pts(-s.ci_low, b)}] |")
    else:
        out.append(f"| Change ({r.confidence:.0%} CI) | {_pts(s.diff, b)} [{_pts(s.ci_low, b)}, {_pts(s.ci_high, b)}] |")
    out.append(f"| Margin | {_pts(r.margin, b).lstrip('+')} |")
    if r.regressions and show_regressions > 0:
        out += ["", "<details><summary>Cases where the new system is worse</summary>", ""]
        out += [f"- `{cid}` ({_case_change(c, r.kind == 'binary', b)})" for cid, c in r.regressions[:show_regressions]]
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
    "structured": "same fields and values (numbers within tolerance)",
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


def _speed_lines(a: AgreementResult) -> list[str]:
    sp = a.speed
    if sp is None:
        return []
    word = "slower" if sp.ratio > 1 else "faster"
    factor = sp.ratio if sp.ratio >= 1 else 1 / sp.ratio
    head = "about the same speed" if abs(sp.ratio - 1) < 0.01 else f"new is {factor:.2f}x {word}"
    line = (f"Speed          : {head} "
            f"(new/old time ratio {sp.ratio:.3f}, {a.confidence:.0%} CI [{sp.ci_low:.3f}, {sp.ci_high:.3f}]; "
            f"median {sp.median_old_ms:.3g} ms -> {sp.median_new_ms:.3g} ms, {sp.n} cases)")
    out = [line]
    if sp.verdict is not None:
        out.append(f"  Speed verdict: {sp.verdict.value} (limit: at most {sp.max_slowdown:g}x the old time)")
    return out


def agreement_to_text(a: AgreementResult, show_changed: int = 10, review=None) -> str:
    lines = ["chola-swapsafe: does the new system give the same outputs?", ""]
    if review is not None:
        from .review import review_to_text
        verdict_line = (f"VERDICT: {_AGREE_HEADLINE[a.verdict.value]} - {a.n_changed} of {a.n_cases} outputs "
                        f"changed ({_pct(a.change_rate)}, {a.confidence:.0%} CI [{_pct(a.ci_low)}, "
                        f"{_pct(a.ci_high)}]); limit {_pct(a.max_change_rate)}")
        lines = [review_to_text(review, a, verdict_line), "DETAILS", ""]
    lines.append(f"Cases compared : {a.n_cases} (paired by case_id)")
    rule = _MODE_TEXT[a.mode]
    if a.mode in ("numeric", "structured"):
        rule += f" (rtol={a.rtol:g}, atol={a.atol:g})"
    lines.append(f"Same means     : {rule}")
    lines.append(
        f"Changed        : {a.n_changed} of {a.n_cases} = {_pct(a.change_rate)}   "
        f"{a.confidence:.0%} CI [{_pct(a.ci_low)}, {_pct(a.ci_high)}]"
        + (("   (all outputs identical)" if a.max_abs_diff == 0
             else f"   (all outputs equal within the tolerance; largest difference {a.max_abs_diff:.3g})"
             if a.max_abs_diff else "   (no differences beyond the tolerance)")
           if a.n_changed == 0 and a.n_cases else "")
    )
    if a.max_abs_diff is not None:
        lines.append(
            f"Number drift   : max |diff| {a.max_abs_diff:.3g}, per-case max |diff| "
            f"median {a.median_case_max_abs_diff:.3g}, p99 {a.p99_case_max_abs_diff:.3g}"
        )
    if a.baseline_used:
        lines.append(f"Noise baseline : {len(a.unstable_ids)} case(s) change even between two OLD runs "
                     "(left out of the verdict)")
    if a.rules_used:
        acc = len(a.accepted_by_rules)
        lines.append(f"Rules          : {len(a.rules_used)} comparison rule(s); {acc} change(s) accepted by them; "
                     f"{len(a.skipped_ids)} case(s) skipped")
    if a.new_crashes or a.fixed_crashes or a.both_crash:
        lines.append(
            f"Crashes        : {len(a.new_crashes)} NEW, {len(a.fixed_crashes)} fixed, "
            f"{a.both_crash} in both versions"
        )
    lines += _speed_lines(a)
    lines.append(f"Limit          : at most {_pct(a.max_change_rate)} of outputs may change")
    lines += ["", f"VERDICT: {_AGREE_HEADLINE[a.verdict.value]}", f"  {_agree_explain(a)}"]

    if a.groups and a.n_changed:
        changed_groups = [g for g in a.groups if g["changed"]]
        same = [g["group"] for g in a.groups if not g["changed"] and not g.get("unstable")]
        noisy = [g for g in a.groups if g.get("unstable")]
        lines += ["", "Changed by group (case id before '/'):"]
        for g in changed_groups[:15]:
            lines.append(f"  {g['group']:<24} {g['changed']:>4} of {g['cases']:<4} cases changed")
        if same:
            shown = ", ".join(same[:12]) + (f", ... (+{len(same) - 12})" if len(same) > 12 else "")
            lines.append(f"  unchanged ({len(same)} groups): {shown}")
        if noisy:
            lines.append("  non-deterministic (baseline, left out): "
                         + ", ".join(f"{g['group']} {g['unstable']} of {g['cases']}" for g in noisy))

    if a.path_changes:
        lines += ["", "What changed (cases affected, by field):"]
        width = min(max(len(p.path) for p in a.path_changes[:15]), 40)
        for p in a.path_changes[:15]:
            lines.append(f"  {p.path[:40]:<{width}}  {p.cases:>5} cases ({_pct(p.case_rate):>7})  {p.describe()}")
        if len(a.path_changes) > 15:
            lines.append(f"  ... and {len(a.path_changes) - 15} more fields")
    if a.new_crashes:
        kinds: dict[str, int] = {}
        for c in a.new_crashes:
            kinds[f"{c.type}: {_short(c.message, 70)}"] = kinds.get(f"{c.type}: {_short(c.message, 70)}", 0) + 1
        lines += ["", "New crashes (old version worked):"]
        for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])[:5]:
            lines.append(f"  {v:>4} x {k}")

    if a.warning_summary:
        lines += ["", "Warnings recorded (cases in old / new):"]
        for wsum in a.warning_summary[:6]:
            lines.append(f"  {wsum['old']:>4} / {wsum['new']:<4} {wsum['category']}: {_short(wsum['message'], 80)}")
        if a.n_changed and a.changed_with_old_warning:
            lines.append(
                f"  -> {a.changed_with_old_warning} of the {a.n_changed} changed cases already raised a "
                "warning in the OLD version (warnings often announce what will change)."
            )

    if a.changed and show_changed > 0:
        nn = sum(1 for ch in a.changed if ch.unstable)
        head = f"{len(a.changed) - nn}" + (f" + {nn} non-deterministic, marked [noise]" if nn else "")
        lines += ["", f"Changed cases ({head}):"]
        for ch in a.changed[:show_changed]:
            tag = "[noise] " if ch.unstable else ""
            if ch.summary:
                lines.append(f"  - {tag}{ch.case_id}: {ch.summary}")
                continue
            extra = f"   max |diff| {ch.max_abs_diff:.3g}" if ch.max_abs_diff is not None else ""
            lines.append(f"  - {tag}{ch.case_id}: {_short(ch.old)} -> {_short(ch.new)}{extra}")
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


def agreement_to_markdown(a: AgreementResult, show_changed: int = 10, review=None) -> str:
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
    if a.new_crashes or a.fixed_crashes:
        out.append(f"| Crashes new / fixed | {len(a.new_crashes)} / {len(a.fixed_crashes)} |")
    if a.speed is not None:
        out.append(f"| Time new/old | {a.speed.ratio:.3f} [{a.speed.ci_low:.3f}, {a.speed.ci_high:.3f}] |")
    if a.accuracy is not None:
        s = a.accuracy.stats
        out.append(f"| Accuracy old / new | {s.p_old:.1%} / {s.p_new:.1%} ({a.accuracy.verdict.value}) |")
    if review is not None:
        from .review import review_to_markdown
        out += ["", review_to_markdown(review), "", "<details><summary>Details</summary>", ""]
    if a.groups and a.n_changed:
        out += ["", "**Changed by group**", "", "| Group | Changed |", "|---|---|"]
        out += [f"| `{g['group']}` | {g['changed']} of {g['cases']} |" for g in a.groups if g["changed"]]
    if a.path_changes:
        out += ["", "**What changed**", "", "| Field | Cases | Change |", "|---|---|---|"]
        out += [f"| `{p.path}` | {p.cases} ({_pct(p.case_rate)}) | {p.describe()} |" for p in a.path_changes[:15]]
    if a.changed and show_changed > 0:
        out += ["", "<details><summary>Changed cases</summary>", ""]
        out += [
            f"- `{c.case_id}`: {c.summary}" if c.summary else f"- `{c.case_id}`: {_short(c.old)} → {_short(c.new)}"
            for c in a.changed[:show_changed]
        ]
        out += ["", "</details>"]
    if review is not None:
        out += ["", "</details>"]
    return "\n".join(out)


def agreement_to_json(a: AgreementResult, review=None) -> str:
    d = asdict(a)
    if review is not None:
        d["review"] = asdict(review)
    d["verdict"] = a.verdict.value
    if a.accuracy is not None:
        d["accuracy"] = json.loads(to_json(a.accuracy))
    return json.dumps(d, indent=2, default=str)
