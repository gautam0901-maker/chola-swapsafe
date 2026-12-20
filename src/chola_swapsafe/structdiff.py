"""Field-by-field comparison of two outputs, and a summary of WHAT changed.

Outputs can be any JSON-like value: numbers, strings, lists, dicts, and arrays
as written by ``swapsafe record`` ({"__ndarray__": ..., "dtype": ..., "shape": ...}).

Kinds of differences:
  value    a number/string/bool differs (numbers: beyond rtol/atol)
  type     the kind of value changed (e.g. number -> string, list -> dict)
  added    a field exists only in the new output   ("extra results")
  removed  a field exists only in the old output
  length   a list got longer or shorter            ("more/fewer results")
  shape    an array changed shape
  dtype    an array changed dtype (e.g. float32 -> float16)

Paths use [*] for list positions, so "boxes[*].score" summarises all boxes.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .serialize import is_array

_IDX = re.compile(r"\[\d+\]")


def generic(path: str) -> str:
    return _IDX.sub("[*]", path) or "(output)"


@dataclass
class Diff:
    path: str
    kind: str
    old: Any = None
    new: Any = None
    detail: float | None = None  # abs difference, or length change
    rel: float | None = None  # size of a number change relative to the values (0.02 = 2% of range)

    def short(self) -> str:
        def s(x: Any) -> str:
            r = repr(x)
            return r if len(r) <= 30 else r[:27] + "..."

        p = self.path or "(output)"
        if self.kind == "value" and isinstance(self.old, str) and self.old.endswith("array values differ"):
            extra = f", max |diff| {self.detail:.3g}" if self.detail is not None else ""
            return f"{p}: {self.old}{extra}"
        if self.kind == "value":
            return f"{p}: {s(self.old)} -> {s(self.new)}"
        if self.kind == "length":
            return f"{p}: length {self.old} -> {self.new}"
        if self.kind in ("added", "removed"):
            return f"{p}: {self.kind}"
        return f"{p}: {self.kind} {s(self.old)} -> {s(self.new)}"


@dataclass
class Tally:
    """Leaf-level counts per generic path (how many values compared / changed)."""

    compared: dict = field(default_factory=lambda: defaultdict(int))
    changed: dict = field(default_factory=lambda: defaultdict(int))


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _norm(x: Any, normalize_text: bool) -> Any:
    return " ".join(x.split()) if normalize_text and isinstance(x, str) else x


def _kind(x: Any) -> str:
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "bool"
    if _is_num(x):
        return "number"
    if isinstance(x, str):
        return "string"
    if is_array(x):
        return "array"
    if isinstance(x, dict):
        return "object"
    if isinstance(x, list):
        return "list"
    return type(x).__name__


def diff_values(
    a: Any,
    b: Any,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    normalize_text: bool = False,
    path: str = "",
    tally: Tally | None = None,
    rule: Any = None,
) -> list[Diff]:
    """``rule``: a ``rules.CaseRule`` (per-case tolerance, ignored / unordered fields)."""
    out: list[Diff] = []
    if rule is not None:
        rtol, atol, normalize_text = rule.rtol, rule.atol, rule.normalize_text
    _walk(a, b, path, out, rtol, atol, normalize_text, tally, rule)
    return out


def _sort_rows(arr: dict) -> dict:
    x = np.asarray(arr["__ndarray__"])
    if x.ndim == 0 or x.shape[0] < 2:
        return arr
    flat = np.round(x.reshape(x.shape[0], -1).astype(float), 6)
    order = np.lexsort(flat.T[::-1])
    return {**arr, "__ndarray__": x[order].tolist()}


def _leaf(tally: Tally | None, path: str, changed: bool, n: int = 1, n_changed: int | None = None) -> None:
    if tally is None:
        return
    g = generic(path)
    tally.compared[g] += n
    tally.changed[g] += (n_changed if n_changed is not None else int(changed))


def _walk(a, b, path, out, rtol, atol, norm, tally, rule=None) -> None:
    if rule is not None:
        if rule.is_ignored(path):
            return
        rtol, atol = rule.tol(path, rtol, atol)
        if rule.is_unordered(path):
            if isinstance(a, list) and isinstance(b, list):
                from .rules import canonical_sort
                a, b = canonical_sort(a), canonical_sort(b)
            elif _kind(a) == _kind(b) == "array" and "__ndarray__" in a and "__ndarray__" in b:
                a, b = _sort_rows(a), _sort_rows(b)
    ka, kb = _kind(a), _kind(b)
    if ka != kb:
        out.append(Diff(path, "type", ka, kb))
        _leaf(tally, path, True)
        return

    if ka == "number":
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            _leaf(tally, path, False)
            return
        one_nan = math.isnan(float(a)) or math.isnan(float(b))
        same = False if one_nan else math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
        if not same:
            finite = math.isfinite(a) and math.isfinite(b)
            d = abs(b - a) if finite else math.inf
            rel = d / max(abs(a), abs(b), 1e-12) if finite else math.inf
            out.append(Diff(path, "value", a, b, d, rel))
        _leaf(tally, path, not same)
        return

    if ka in ("string", "bool", "null"):
        same = _norm(a, norm) == _norm(b, norm)
        if not same:
            out.append(Diff(path, "value", a, b))
        _leaf(tally, path, not same)
        return

    if ka == "array":
        if a.get("dtype") != b.get("dtype"):
            out.append(Diff(path, "dtype", a.get("dtype"), b.get("dtype")))
        if a.get("shape") != b.get("shape"):
            out.append(Diff(path, "shape", a.get("shape"), b.get("shape")))
            _leaf(tally, path, True)
            return
        if "__ndarray_summary__" in a or "__ndarray_summary__" in b:
            sa, sb = a.get("__ndarray_summary__"), b.get("__ndarray_summary__")
            same = sa is not None and sb is not None and sa.get("sha256") == sb.get("sha256")
            if not same:
                out.append(Diff(path, "value", "large array", "large array"))
            _leaf(tally, path, not same)
            return
        xa = np.asarray(a["__ndarray__"], dtype=float)
        xb = np.asarray(b["__ndarray__"], dtype=float)
        close = np.isclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True)
        n_bad = int((~close).sum())
        if n_bad:
            with np.errstate(invalid="ignore"):
                d = np.abs(xa - xb)
            d = np.where(np.isnan(xa) & np.isnan(xb), 0.0, d)
            mx = float(np.nanmax(d)) if np.isfinite(d).any() else math.inf
            if np.isnan(d).any():
                mx = math.inf
            with np.errstate(invalid="ignore"):
                scale = max(float(np.nanmax(np.abs(xa))) if np.isfinite(xa).any() else 0.0,
                            float(np.nanmax(np.abs(xb))) if np.isfinite(xb).any() else 0.0, 1e-12)
            out.append(Diff(path, "value", f"{n_bad} of {xa.size} array values differ", None, mx,
                            mx / scale if math.isfinite(mx) else math.inf))
        _leaf(tally, path + "[*]", bool(n_bad), n=max(int(xa.size), 1), n_changed=n_bad)
        return

    if ka == "object":
        def _skip(k: str) -> bool:
            return rule is not None and rule.is_ignored(f"{path}.{k}" if path else k)

        for k in sorted(a.keys() - b.keys()):
            if not _skip(k):
                out.append(Diff(f"{path}.{k}" if path else k, "removed", a[k], None))
        for k in sorted(b.keys() - a.keys()):
            if not _skip(k):
                out.append(Diff(f"{path}.{k}" if path else k, "added", None, b[k]))
        for k in sorted(a.keys() & b.keys()):
            if rule is not None and rule.is_ignored(f"{path}.{k}" if path else k):
                continue
            _walk(a[k], b[k], f"{path}.{k}" if path else k, out, rtol, atol, norm, tally, rule)
        return

    if ka == "list":
        if len(a) != len(b):
            out.append(Diff(path, "length", len(a), len(b), float(len(b) - len(a))))
        for i in range(min(len(a), len(b))):
            _walk(a[i], b[i], f"{path}[{i}]", out, rtol, atol, norm, tally, rule)
        return

    same = a == b
    if not same:
        out.append(Diff(path, "value", a, b))
    _leaf(tally, path, not same)


# ---------------------------------------------------------------- summary


@dataclass
class PathChange:
    path: str
    kind: str
    cases: int  # cases with at least one diff of this path/kind
    case_rate: float
    elements_changed: int | None = None
    elements_compared: int | None = None
    longer: int = 0
    shorter: int = 0
    mean_length_change: float | None = None
    max_abs_diff: float | None = None
    example: str | None = None
    is_array: bool = False

    def describe(self) -> str:
        if self.kind == "length":
            parts = []
            if self.longer:
                parts.append(f"longer in {self.longer}")
            if self.shorter:
                parts.append(f"shorter in {self.shorter}")
            return f"list {' and '.join(parts)} case(s), mean change {self.mean_length_change:+.2f} items"
        if self.kind == "added":
            return "NEW field (extra result)"
        if self.kind == "removed":
            return "field REMOVED"
        if self.kind == "value":
            s = "values changed"
            if self.example and "[*]" not in self.path and not self.is_array and ": " in self.example:
                s = "changed, e.g. " + self.example.split(": ", 1)[1]
            if self.elements_compared and ("[*]" in self.path or self.is_array):
                s += (f" ({self.elements_changed} of {self.elements_compared} values = "
                      f"{self.elements_changed / self.elements_compared:.2%})")
            if self.max_abs_diff is not None and math.isfinite(self.max_abs_diff):
                s += f", max |diff| {self.max_abs_diff:.3g}"
            return s
        return f"{self.kind} changed"


def summarize(per_case: list[list[Diff]], n_cases: int, tally: Tally | None = None) -> list[PathChange]:
    cases: dict = defaultdict(set)
    longer: dict = defaultdict(int)
    shorter: dict = defaultdict(int)
    len_changes: dict = defaultdict(list)
    max_d: dict = defaultdict(float)
    example: dict = {}
    for ci, diffs in enumerate(per_case):
        for d in diffs:
            key = (generic(d.path), d.kind)
            cases[key].add(ci)
            example.setdefault(key, d.short())
            if d.kind == "length":
                (longer if d.detail > 0 else shorter)[key] += 1
                len_changes[key].append(d.detail)
            if d.kind == "value" and d.detail is not None:
                max_d[key] = max(max_d[key], d.detail)
    out = []
    for key, cs in cases.items():
        gpath, kind = key
        pc = PathChange(gpath, kind, len(cs), len(cs) / n_cases if n_cases else 0.0, example=example[key])
        if kind == "length":
            pc.longer, pc.shorter = longer[key], shorter[key]
            pc.mean_length_change = float(np.mean(len_changes[key]))
        if kind == "value":
            pc.max_abs_diff = max_d.get(key) or None
            if tally is not None:
                base = "" if gpath == "(output)" else gpath
                array_diff = bool(example[key]) and "array values differ" in example[key]
                order = (base + "[*]", gpath) if array_diff else (gpath, base + "[*]")
                for tp in order:
                    if tp in tally.compared:
                        pc.elements_compared = tally.compared[tp]
                        pc.elements_changed = tally.changed[tp]
                        pc.is_array = tp.endswith("[*]") and "[*]" not in gpath
                        break
        out.append(pc)
    out.sort(key=lambda p: (-p.cases, p.path))
    return out
