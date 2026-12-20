"""Per-case comparison rules: *your* definition of "the same".

One global ``--atol`` is rarely right for a whole test suite: a resize may move pixels by 1, a
kmeans result has no fixed label order, a timestamp always changes. Rules say this once, next
to the test cases, and every later ``swapsafe diff`` follows them.

Where rules come from (later ones override earlier ones for the same pattern):

1. ``COMPARE = {...}`` in the test script (harness). ``swapsafe record`` saves it in the
   recording's ``.meta.json``, so ``diff`` applies it automatically.
2. ``swapsafe diff --rules rules.toml`` (or ``.json``).

Format (Python dict / TOML table / JSON object)::

    COMPARE = {
        "warp_*":    {"atol": 4, "reason": "rounding in the new SIMD warp code is fine"},
        "kmeans/*":  {"unordered": ["centers"], "atol": 0.5},
        "*":         {"ignore": ["timestamp", "*.elapsed_ms"]},
        "legacy/*":  {"skip": True, "reason": "removed in v3, not used by us"},
        "detect/*":  {"fields": {"boxes[*][*]": {"atol": 2.0}, "scores[*]": {"atol": 0.02}}},
    }

Keys are case-id patterns (``*`` matches anything, also ``/``). Options:

``atol`` / ``rtol``  number tolerance for this case
``fields``          per-field tolerance: ``{field pattern: {"atol": .., "rtol": ..}}``
``ignore``          field patterns that are not compared at all
``unordered``       field patterns of lists whose order does not matter (compared as sorted)
``normalize_text``  ignore whitespace / line-ending differences in text
``skip``            leave matching cases out of the comparison (they are listed in the report)
``reason``          why the rule exists - shown to the reviewer

Field patterns are matched against the field path (``centers[0][1]``, ``meta.time``) and its
generic form (``centers[*][*]``); ``*`` matches anything. ``[`` and ``]`` are literal.

Every rule stays visible: the report lists which rules were used, on how many cases, and how
many changes each rule ACCEPTED (changes that would be reported without the rule).
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_OPTIONS = ("atol", "rtol", "fields", "ignore", "unordered", "normalize_text", "skip", "reason")
_IDX = re.compile(r"\[\d+\]")


def _rx(pattern: str) -> re.Pattern:
    return re.compile("^" + ".*".join(re.escape(p) for p in pattern.split("*")) + "$")


def _generic(path: str) -> str:
    return _IDX.sub("[*]", path)


@dataclass
class Rule:
    pattern: str
    atol: float | None = None
    rtol: float | None = None
    fields: dict[str, dict] = field(default_factory=dict)
    ignore: list[str] = field(default_factory=list)
    unordered: list[str] = field(default_factory=list)
    normalize_text: bool | None = None
    skip: bool = False
    reason: str | None = None
    source: str = ""

    def __post_init__(self) -> None:
        self._rx = _rx(self.pattern)

    def matches(self, case_id: str) -> bool:
        return bool(self._rx.match(case_id))

    def describe(self) -> str:
        parts = []
        if self.skip:
            parts.append("skip")
        if self.atol is not None:
            parts.append(f"atol={self.atol:g}")
        if self.rtol is not None:
            parts.append(f"rtol={self.rtol:g}")
        for k, v in self.fields.items():
            parts.append(f"{k}: " + ", ".join(f"{a}={b:g}" for a, b in v.items()))
        if self.ignore:
            parts.append("ignore " + ", ".join(self.ignore))
        if self.unordered:
            parts.append("any order: " + ", ".join(self.unordered))
        if self.normalize_text:
            parts.append("normalize text")
        return "; ".join(parts) or "(no options)"


class CaseRule:
    """The merged rules for one case; used by the structured diff."""

    def __init__(self, rules: list[Rule], rtol: float, atol: float, normalize_text: bool):
        self.rules = rules
        self.rtol, self.atol, self.normalize_text = rtol, atol, normalize_text
        self.skip = False
        self.field_tol: list[tuple[re.Pattern, dict]] = []
        self.ignore: list[re.Pattern] = []
        self.unordered: list[re.Pattern] = []
        for r in rules:
            if r.atol is not None:
                self.atol = float(r.atol)
            if r.rtol is not None:
                self.rtol = float(r.rtol)
            if r.normalize_text is not None:
                self.normalize_text = bool(r.normalize_text)
            self.skip = self.skip or r.skip
            self.field_tol += [(_rx(p), v) for p, v in r.fields.items()]
            self.ignore += [_rx(p) for p in r.ignore]
            self.unordered += [_rx(p) for p in r.unordered]

    @staticmethod
    def _hit(pats: list[re.Pattern], path: str) -> bool:
        g = _generic(path)
        return any(p.match(path) or p.match(g) for p in pats)

    def is_ignored(self, path: str) -> bool:
        return bool(path) and self._hit(self.ignore, path)

    def is_unordered(self, path: str) -> bool:
        return self._hit(self.unordered, path or "(output)")

    def tol(self, path: str, rtol: float, atol: float) -> tuple[float, float]:
        """Tolerance for a field: inherited from the parent field, overridden by field rules."""
        g = _generic(path)
        for p, v in self.field_tol:  # later field rules win
            if p.match(path) or p.match(g):
                rtol = float(v.get("rtol", rtol))
                atol = float(v.get("atol", atol))
        return rtol, atol


@dataclass
class Rules:
    rules: list[Rule] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.rules)

    def for_case(self, case_id: str, rtol: float, atol: float, normalize_text: bool) -> CaseRule | None:
        hit = [r for r in self.rules if r.matches(case_id)]
        return CaseRule(hit, rtol, atol, normalize_text) if hit else None

    def merged(self, other: Rules) -> Rules:
        return Rules(self.rules + other.rules)


def _num(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f"{where} must be a number >= 0, got {v!r}")
    return float(v)


def _patterns(v: Any, where: str) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return list(v)
    raise ValueError(f"{where} must be a field pattern or a list of them, got {v!r}")


def parse_rules(obj: Any, source: str = "rules") -> Rules:
    """Validate a ``{case pattern: {options}}`` mapping, with clear error messages."""
    if obj is None:
        return Rules()
    if isinstance(obj, dict) and set(obj) == {"rules"} and isinstance(obj["rules"], dict):
        obj = obj["rules"]  # TOML/JSON file with a [rules] table
    if not isinstance(obj, dict):
        raise ValueError(f"{source}: COMPARE / rules must be a dict {{case pattern: {{options}}}}")  # noqa: TRY004 - shown as an input error
    out = []
    for pat, opts in obj.items():
        where = f"{source}: rule '{pat}'"
        if not isinstance(pat, str) or not pat:
            raise ValueError(f"{source}: rule keys must be case-id patterns like 'warp_*'")
        if not isinstance(opts, dict):
            raise ValueError(f"{where}: options must be a dict, e.g. {{'atol': 4}}")  # noqa: TRY004
        for k in opts:
            if k not in _OPTIONS:
                near = difflib.get_close_matches(k, _OPTIONS, n=1)
                raise ValueError(f"{where}: unknown option '{k}'"
                                 + (f" (did you mean '{near[0]}'?)" if near else "")
                                 + f"; allowed: {', '.join(_OPTIONS)}")
        fields_ = {}
        for fp, fv in (opts.get("fields") or {}).items():
            if not isinstance(fv, dict) or not fv or set(fv) - {"atol", "rtol"}:
                raise ValueError(f"{where}: fields['{fp}'] must be like {{'atol': 2}} (atol / rtol only)")
            fields_[fp] = {k: _num(v, f"{where}: fields['{fp}'].{k}") for k, v in fv.items()}
        out.append(Rule(
            pattern=pat,
            atol=_num(opts["atol"], f"{where}: atol") if "atol" in opts else None,
            rtol=_num(opts["rtol"], f"{where}: rtol") if "rtol" in opts else None,
            fields=fields_,
            ignore=_patterns(opts["ignore"], f"{where}: ignore") if "ignore" in opts else [],
            unordered=_patterns(opts["unordered"], f"{where}: unordered") if "unordered" in opts else [],
            normalize_text=bool(opts["normalize_text"]) if "normalize_text" in opts else None,
            skip=bool(opts.get("skip", False)),
            reason=str(opts["reason"]) if opts.get("reason") else None,
            source=source,
        ))
    return Rules(out)


def load_rules_file(path: str | Path) -> Rules:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"rules file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib
        data = tomllib.loads(text)
    else:
        data = json.loads(text)
    return parse_rules(data, source=p.name)


def rules_to_jsonable(obj: Any) -> Any:
    """COMPARE from a harness as plain JSON (for .meta.json); validates it first."""
    parse_rules(obj, "COMPARE")
    return json.loads(json.dumps(obj))


def canonical_sort(items: list) -> list:
    """Sort a list of JSON-like values in a stable, type-independent way (for 'unordered')."""
    def key(x: Any) -> str:
        if isinstance(x, float):
            return json.dumps(round(x, 9))
        return json.dumps(x, sort_keys=True, default=str)
    return sorted(items, key=key)
