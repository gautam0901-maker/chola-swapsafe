"""``swapsafe show OLD NEW --case ID``: everything about one case, to confirm a finding.

Order of the report (facts first, interpretation second):

  1. OUTPUT DIFFERENCE   what is different in the output - numbers only
  2. WHAT CHANGED        the most likely cause, with the evidence it is based on
  3. WHAT TO DO          concrete options
  Details                positions, timing of this single run, warnings
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

import numpy as np

from .agreement import OutputRecord
from .diagnose import array_facts, diagnose, facts_lines, pos_text
from .serialize import is_array
from .structdiff import diff_values

_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")

_KIND_MEANING = {
    "type": ("the type of this value changed",
             "code that checks or depends on the type can behave differently, even if it prints the same"),
    "added": ("the new version returns an extra field",
              "rarely breaks code, unless it compares whole outputs or schemas"),
    "removed": ("a field is missing in the new version",
                "code that reads this field will fail (KeyError / AttributeError)"),
    "length": ("a list or sequence has a different number of items",
               "code that indexes it or zips it with other data can break or silently misalign"),
    "shape": ("the array shape changed", "code that indexes or reshapes it may break"),
    "dtype": ("the array element type changed", "precision, memory and later arithmetic can change"),
}


def get_path(obj: Any, path: str) -> Any:
    for name, idx in _TOK.findall(path or ""):
        if idx:
            obj = obj[int(idx)]
        else:
            obj = obj[name]
    return obj


def _short(x: Any, n: int = 160) -> str:
    s = repr(x)
    return s if len(s) <= n else s[: n - 3] + "..."


def _nice_up(x: float) -> str:
    from .review import _nice_up as nu
    return nu(x)


def _describe(v: Any) -> str:
    if is_array(v):
        shp = v.get("shape") or []
        dt = v.get("dtype")
        img = dt == "uint8" and len(shp) in (2, 3) and (len(shp) == 2 or shp[-1] in (1, 3, 4))
        return f"{'x'.join(str(s) for s in shp)} {dt} {'image' if img else 'array'}"
    return type(v).__name__


def _crash_text(r: OutputRecord) -> str:
    e = r.error if isinstance(r.error, dict) else {"type": str(r.error)}
    return f"{e.get('type')}: {e.get('message', '')}" + (f"  (in {e['where']})" if e.get("where") else "")


def _warn_lines(label: str, r: OutputRecord) -> list[str]:
    return [f"  {label} warning: {w.get('category')}: {_short(w.get('message'), 140)}"
            for w in (r.warnings or []) if isinstance(w, dict)]


def show_case(
    old: list[OutputRecord], new: list[OutputRecord], case_id: str,
    rtol: float = 1e-4, atol: float = 1e-5, normalize_text: bool = False, limit: int = 8,
    baseline: list[OutputRecord] | None = None, small_change: float = 0.02,
    rules: Any = None,
) -> str:
    o = {r.case_id: r for r in old}
    w = {r.case_id: r for r in new}
    if case_id not in o or case_id not in w:
        near = difflib.get_close_matches(case_id, list(o) + list(w), n=5)
        where = "old" if case_id not in o else "new"
        raise ValueError(f"case '{case_id}' not found in the {where} file"
                         + (f"; did you mean: {', '.join(near)}?" if near else ""))
    ro, rn = o[case_id], w[case_id]
    L = [f"Case: {case_id}"]
    cr = rules.for_case(case_id, rtol, atol, normalize_text) if rules else None
    d_rtol, d_atol, d_norm = rtol, atol, normalize_text  # defaults, to show what the rules accept
    if cr is not None:
        for r in cr.rules:
            L.append(f"Rule '{r.pattern}': {r.describe()}" + (f"  (reason: {r.reason})" if r.reason else ""))
        if cr.skip:
            L.append("This case is SKIPPED by your rules (not compared). Use --no-rules to see it anyway.")
            return "\n".join(L)
        rtol, atol, normalize_text = cr.rtol, cr.atol, cr.normalize_text
    details: list[str] = []
    if ro.time_ms is not None and rn.time_ms is not None:
        details.append(f"  time of this one run: old {ro.time_ms:.4g} ms, new {rn.time_ms:.4g} ms "
                       "(a single run is not a benchmark; 'swapsafe diff' measures speed over all cases)")
    details += _warn_lines("OLD", ro) + _warn_lines("NEW", rn)

    # noise check against a second run of OLD
    noisy = False
    if baseline is not None:
        rb = {r.case_id: r for r in baseline}.get(case_id)
        if rb is not None:
            if (rb.error is None) != (ro.error is None):
                noisy = True
            elif rb.error is None:
                noisy = bool(diff_values(ro.value, rb.value, rtol=rtol, atol=atol,
                                         normalize_text=normalize_text, rule=cr))

    # ---- crashes
    if ro.error is not None or rn.error is not None:
        L.append("")
        L.append("1. OUTPUT DIFFERENCE")
        L.append(f"  OLD: {'CRASH ' + _crash_text(ro) if ro.error is not None else 'output ' + _describe(ro.value)}")
        L.append(f"  NEW: {'CRASH ' + _crash_text(rn) if rn.error is not None else 'output ' + _describe(rn.value)}")
        L += ["", "2. WHAT CHANGED"]
        if ro.error is not None and rn.error is not None:
            L.append("  same crash in both versions - not caused by the update")
        elif rn.error is not None:
            L.append("  NEW CRASH: this input works in the old version and fails in the new one")
            ow = [x for x in (ro.warnings or []) if isinstance(x, dict)]
            if ow:
                L.append(f"  the OLD version warned about it: {ow[0].get('category')}: "
                         f"{_short(ow[0].get('message'), 140)}")
                L.append("  -> a deprecated feature was removed")
            L += ["", "3. WHAT TO DO",
                  "  - read the error message and the release notes; change the calling code before switching"]
        else:
            L.append("  crash FIXED: this input failed in the old version and works in the new one")
        if details:
            L += ["", "Details"] + details
        return "\n".join(L)

    diffs = diff_values(ro.value, rn.value, rtol=rtol, atol=atol, normalize_text=normalize_text, rule=cr)
    accepted = []
    if cr is not None and not diffs:
        accepted = diff_values(ro.value, rn.value, rtol=d_rtol, atol=d_atol, normalize_text=d_norm)
    same_kind = _describe(ro.value) == _describe(rn.value)
    L.append(f"Output: {_describe(ro.value)}" + (" in both versions" if same_kind
                                                 else f" -> {_describe(rn.value)}"))
    if noisy:
        L += ["", "NOTE: this case ALSO changes between two runs of the OLD version (baseline).",
              "      The difference below is (at least partly) non-determinism, not the update."]
    if not diffs and accepted:
        L += ["", f"ACCEPTED BY YOUR RULES: {len(accepted)} difference(s) are within your rules:"]
        L += [f"  - {d.short()}" for d in accepted[:10]]
        L.append(f"  (default tolerance rtol={d_rtol:g}, atol={d_atol:g}; use --no-rules to see the full explanation)")
        if details:
            L += ["", "Details"] + details
        return "\n".join(L)
    if not diffs:
        L += ["", f"No differences (rtol={rtol:g}, atol={atol:g})."]
        if details:
            L += ["", "Details"] + details
        return "\n".join(L)

    part1 = ["", f"1. OUTPUT DIFFERENCE   (tolerance: rtol={rtol:g}, atol={atol:g})"]
    part2 = ["", "2. WHAT CHANGED (likely cause - check the evidence)"]
    part3: list[str] = []
    multi = len(diffs) > 1 or any(d.path for d in diffs)
    if noisy:
        part2.append("  non-deterministic output: the old version itself gives different results on "
                     "repeated runs (threads, unseeded randomness, uninitialised memory)")
        part3.append("fix seeds / set a single thread, or keep these cases out of the comparison")
    for d in diffs[:50]:
        label = d.path or "(output)"
        pre = f"  {label}: " if multi else "  "
        if d.kind == "value" and isinstance(d.old, str) and d.old.endswith("array values differ"):
            try:
                va, vb = get_path(ro.value, d.path), get_path(rn.value, d.path)
            except (KeyError, IndexError, TypeError):
                part1.append(pre + d.short())
                continue
            if "__ndarray__" not in va or "__ndarray__" not in vb:
                part1.append(pre + d.short() + "  (large array stored as a summary; values not available)")
                continue
            xa, xb = np.asarray(va["__ndarray__"], dtype=float), np.asarray(vb["__ndarray__"], dtype=float)
            frtol, fatol = cr.tol(d.path, rtol, atol) if cr is not None else (rtol, atol)
            f = array_facts(xa, xb, frtol, fatol, str(va.get("dtype") or ""))
            fl = facts_lines(f)
            if multi:
                part1.append(f"  {label}:")
                part1 += [f"    {x}" for x in fl]
            else:
                part1 += [f"  {x}" for x in fl]
            hint = _nice_up(f.max_abs) if f.max_abs else None
            dg = None if noisy else diagnose(f, small_change, hint)
            if dg:
                ind = "    " if multi else "  "
                if multi:
                    part2.append(f"  {label}:")
                part2.append(f"{ind}{dg.cause.upper()}")
                part2.append(f"{ind}meaning: {dg.meaning}")
                part2.append(f"{ind}evidence:")
                part2 += [f"{ind}  - {e}" for e in dg.evidence]
                part3 += dg.todo
            bad = ~np.isclose(xa, xb, rtol=frtol, atol=fatol, equal_nan=True)
            idx = np.argwhere(bad)[:limit]
            if len(idx):
                pos = "; ".join(f"{pos_text(tuple(p), f)}: {xa[tuple(p)]:g} -> {xb[tuple(p)]:g}" for p in idx)
                details.append(f"  first differing positions{' in ' + label if multi else ''}: {pos}"
                               + (" ..." if f.n_bad > limit else ""))
            continue
        # non-array differences
        if d.kind == "value":
            if isinstance(d.old, (int, float)) and isinstance(d.new, (int, float)) and not isinstance(d.old, bool):
                rel = f" ({d.rel:.2%} of the value)" if d.rel is not None and math.isfinite(d.rel) else ""
                part1.append(f"{pre}{_short(d.old, 60)} -> {_short(d.new, 60)}, change {d.new - d.old:+.4g}{rel}")
                if not noisy:
                    from .diagnose import scalar_cause
                    sc = scalar_cause([(d.old, d.new)], small_change)
                    if sc is not None:
                        part2.append(f"{pre}{sc.cause.upper()}")
                        part2.append(f"{pre}meaning: {sc.meaning}")
                        part2 += [f"{pre}evidence: {e}" for e in sc.evidence]
                        part3 += sc.todo
                    elif d.rel is not None and d.rel <= small_change:
                        part2.append(f"{pre}small numeric difference")
                        part3.append(f"accept it with --atol {_nice_up(abs(d.new - d.old))}")
                    else:
                        part2.append(f"{pre}the value changed - a real behaviour change, not rounding")
                        part3.append("decide which value is correct; check the release notes")
            else:
                part1.append(f"{pre}{_short(d.old, 70)} -> {_short(d.new, 70)}")
                if not noisy:
                    part2.append(f"{pre}different result (text / label / other value)")
            continue
        part1.append(pre + d.short())
        if not noisy and d.kind in _KIND_MEANING:
            what, why = _KIND_MEANING[d.kind]
            part2.append(f"{pre}{what}: {why}")
    if len(diffs) > 50:
        part1.append(f"  ... and {len(diffs) - 50} more")
    if not noisy:
        ow = [x for x in (ro.warnings or []) if isinstance(x, dict)]
        nw = [x for x in (rn.warnings or []) if isinstance(x, dict)
              and x.get("category") not in {y.get("category") for y in ow}]
        if ow:
            part2.append("  the OLD version warned about this (strongest evidence of the cause):")
            part2 += [f"    {x.get('category')}: {_short(x.get('message'), 140)}" for x in ow[:3]]
            part2.append("  -> an announced change: the release notes / migration guide describe it")
        if nw:
            part2.append("  the NEW version warns:")
            part2 += [f"    {x.get('category')}: {_short(x.get('message'), 140)}" for x in nw[:3]]
    L += part1 + part2
    if part3:
        seen: list[str] = []
        for t in part3:
            if t not in seen:
                seen.append(t)
        L += ["", "3. WHAT TO DO"] + [f"  - {t}" for t in seen]
    if details:
        L += ["", "Details"] + details
    return "\n".join(L)
