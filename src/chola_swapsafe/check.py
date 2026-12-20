"""``swapsafe check swapsafe.toml``: several checks, one decision.

Real switches need more than one number. INT8 may find MORE objects but also
make MORE false alarms; a package upgrade may keep outputs but get slower.
A config file lists all checks; the switch is SAFE only if EVERY check passes.

    [vars]                          # optional, usable as {name} in paths; override with --var
    variant = "int8"

    [[check]]
    name = "recall (all objects)"
    type = "compare"                # paired scores
    old = "results/recall_fp32.jsonl"
    new = "results/recall_{variant}.jsonl"
    margin = 0.01
    aggregate = "pooled"

    [[check]]
    name = "false positives per image"
    type = "compare"
    old = "results/fp_fp32.jsonl"
    new = "results/fp_{variant}.jsonl"
    margin = 0.25
    lower_is_better = true

    [[check]]
    name = "same outputs"
    type = "diff"                   # raw outputs
    old = "results/out_fp32.jsonl"
    new = "results/out_{variant}.jsonl"
    max_change_rate = 0.05
    mode = "exact"

Why no multiple-testing correction? The overall SAFE needs every check to pass,
each at the 95% level (an "intersection-union" test). That is already at least
as strict as each single check, so no correction (e.g. Bonferroni) is needed.
Choose the margins BEFORE looking at the results and commit the file.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agreement import AgreementResult, compare_outputs
from .align import align
from .compare import CompareResult, compare
from .decision import Verdict
from .io import load_outputs, load_records

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

_ORDER = {Verdict.BETTER: 0, Verdict.SAFE: 0, Verdict.NOT_ENOUGH_DATA: 1, Verdict.WORSE: 2}

_COMPARE_KEYS = {"name", "type", "old", "new", "margin", "aggregate", "lower_is_better",
                 "confidence", "allow_missing", "score_field", "case_field"}
_DIFF_KEYS = {"name", "type", "old", "new", "max_change_rate", "mode", "rtol", "atol",
              "normalize_text", "confidence", "allow_missing", "output_field", "case_field",
              "target_field", "margin", "max_slowdown"}


class ConfigError(ValueError):
    pass


@dataclass
class CheckOutcome:
    name: str
    type: str
    verdict: Verdict
    result: CompareResult | AgreementResult
    summary: str


def _fmt(cfg_vars: dict[str, str], value: Any, where: str) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return value.format(**cfg_vars)
    except KeyError as e:
        raise ConfigError(f"{where}: unknown variable {{{e.args[0]}}} (define it in [vars] or with --var)") from e


def _summary_compare(r: CompareResult) -> str:
    s = r.stats
    if r.kind == "binary" or r.is_rate:
        f = lambda x: f"{x * 100:+.2f} pts"
    else:
        f = lambda x: f"{x:+.4g}"
    if r.lower_is_better:
        return (f"new - old {f(-s.diff)} [{f(-s.ci_high)}, {f(-s.ci_low)}], "
                f"may rise at most {f(r.margin).lstrip('+')} (lower is better)")
    return f"change {f(s.diff)} [{f(s.ci_low)}, {f(s.ci_high)}], margin {f(r.margin).lstrip('+')}"


def _summary_diff(a: AgreementResult) -> str:
    s = (f"{a.n_changed}/{a.n_cases} changed = {a.change_rate:.2%} "
         f"[{a.ci_low:.2%}, {a.ci_high:.2%}], limit {a.max_change_rate:.2%}")
    if a.new_crashes:
        s += f", {len(a.new_crashes)} NEW crashes"
    return s


def run_checks(config: str | Path, overrides: dict[str, str] | None = None) -> list[CheckOutcome]:
    config = Path(config)
    if not config.exists():
        raise ConfigError(f"config not found: {config}")
    try:
        cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{config}: invalid TOML ({e})") from e
    cfg_vars = {k: str(v) for k, v in (cfg.get("vars") or {}).items()}
    cfg_vars.update(overrides or {})
    checks = cfg.get("check")
    if not isinstance(checks, list) or not checks:
        raise ConfigError(f"{config}: no [[check]] entries")
    base = config.parent

    outcomes = []
    for i, ch in enumerate(checks, 1):
        where = f"{config.name} check {i}"
        ch = {k: _fmt(cfg_vars, v, where) for k, v in ch.items()}
        kind = ch.get("type", "compare")
        name = ch.get("name", f"check {i}")
        for key in ("old", "new"):
            if key not in ch:
                raise ConfigError(f"{where}: '{key}' is missing")
        old_p, new_p = base / ch["old"], base / ch["new"]
        if kind == "compare":
            unknown = set(ch) - _COMPARE_KEYS
            if unknown:
                raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
            if "margin" not in ch:
                raise ConfigError(f"{where}: 'margin' is required for type 'compare'")
            data = align(
                load_records(old_p, score_field=ch.get("score_field"), case_field=ch.get("case_field")),
                load_records(new_p, score_field=ch.get("score_field"), case_field=ch.get("case_field")),
                allow_missing=bool(ch.get("allow_missing", False)),
            )
            r = compare(data, float(ch["margin"]), confidence=float(ch.get("confidence", 0.95)),
                        lower_is_better=bool(ch.get("lower_is_better", False)),
                        aggregate=ch.get("aggregate", "mean"))
            outcomes.append(CheckOutcome(name, kind, r.verdict, r, _summary_compare(r)))
        elif kind == "diff":
            unknown = set(ch) - _DIFF_KEYS
            if unknown:
                raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
            if "max_change_rate" not in ch:
                raise ConfigError(f"{where}: 'max_change_rate' is required for type 'diff'")
            kw = {"output_field": ch.get("output_field"), "case_field": ch.get("case_field"),
                  "target_field": ch.get("target_field")}
            a = compare_outputs(
                load_outputs(old_p, **kw), load_outputs(new_p, **kw), float(ch["max_change_rate"]),
                mode=ch.get("mode", "auto"), rtol=float(ch.get("rtol", 1e-4)),
                atol=float(ch.get("atol", 1e-5)), normalize_text=bool(ch.get("normalize_text", False)),
                allow_missing=bool(ch.get("allow_missing", False)),
                confidence=float(ch.get("confidence", 0.95)),
                accuracy_margin=ch.get("margin"), max_slowdown=ch.get("max_slowdown"),
            )
            verdict = a.verdict
            for extra in (a.accuracy.verdict if a.accuracy else None,
                          a.speed.verdict if a.speed else None):
                if extra is not None and _ORDER[extra] > _ORDER[verdict]:
                    verdict = extra
            outcomes.append(CheckOutcome(name, kind, verdict, a, _summary_diff(a)))
        else:
            raise ConfigError(f"{where}: type must be 'compare' or 'diff', not '{kind}'")
    return outcomes


def overall(outcomes: list[CheckOutcome]) -> Verdict:
    worst = max(outcomes, key=lambda o: _ORDER[o.verdict]).verdict
    if worst in (Verdict.BETTER, Verdict.SAFE):
        return Verdict.SAFE
    return worst


def to_text(outcomes: list[CheckOutcome], title: str = "") -> str:
    icon = {"BETTER": "PASS", "SAFE": "PASS", "WORSE": "FAIL", "NOT_ENOUGH_DATA": "????"}
    lines = [f"chola-swapsafe check{': ' + title if title else ''}", ""]
    width = min(max(len(o.name) for o in outcomes), 40)
    for o in outcomes:
        lines.append(f"  [{icon[o.verdict.value]}] {o.name[:40]:<{width}}  {o.verdict.value:<15}  {o.summary}")
    ov = overall(outcomes)
    lines.append("")
    lines.append({
        Verdict.SAFE: "OVERALL: SAFE TO SWITCH - every check passed",
        Verdict.WORSE: "OVERALL: DO NOT SWITCH - at least one check failed",
        Verdict.NOT_ENOUGH_DATA: "OVERALL: NOT ENOUGH DATA - no check failed, but not all could be shown safe",
    }[ov])
    lines.append("(Every check must pass at the 95% level; no multiple-testing correction is needed.)")
    return "\n".join(lines)


def to_markdown(outcomes: list[CheckOutcome], title: str = "") -> str:
    icon = {"BETTER": "✅", "SAFE": "✅", "WORSE": "❌", "NOT_ENOUGH_DATA": "⚠️"}
    ov = overall(outcomes)
    out = [f"### {icon[ov.value]} swapsafe check{': ' + title if title else ''} — {ov.value}", "",
           "| | Check | Verdict | Details |", "|---|---|---|---|"]
    out += [f"| {icon[o.verdict.value]} | {o.name} | {o.verdict.value} | {o.summary} |" for o in outcomes]
    return "\n".join(out)
