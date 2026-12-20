"""``swapsafe show OLD NEW --case ID``: everything about one case, to confirm a finding.

Prints both sides (output or crash, warnings, time) and every difference; for arrays
also where the largest difference is, the first differing positions with old/new values,
and how big the differences are (a small histogram).
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

import numpy as np

from .agreement import OutputRecord
from .serialize import is_array
from .structdiff import diff_values

_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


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


def _side(label: str, r: OutputRecord) -> list[str]:
    out = [f"{label}:"]
    if r.error is not None:
        e = r.error if isinstance(r.error, dict) else {"type": str(r.error)}
        out.append(f"  CRASH {e.get('type')}: {e.get('message', '')}"
                   + (f"   (in {e['where']})" if e.get("where") else ""))
    else:
        v = r.value
        if is_array(v):
            out.append(f"  array shape {v.get('shape')} dtype {v.get('dtype')}")
        else:
            out.append(f"  output: {_short(v)}")
    if r.time_ms is not None:
        out.append(f"  time: {r.time_ms:.4g} ms")
    for w in r.warnings or []:
        if isinstance(w, dict):
            out.append(f"  warning: {w.get('category')}: {w.get('message')}")
    return out


def _array_detail(a: dict, b: dict, rtol: float, atol: float, limit: int) -> list[str]:
    if "__ndarray__" not in a or "__ndarray__" not in b:
        return ["    (large array stored as a summary only; values not available)"]
    xa = np.asarray(a["__ndarray__"], dtype=float)
    xb = np.asarray(b["__ndarray__"], dtype=float)
    if xa.shape != xb.shape:
        return [f"    shape {list(xa.shape)} -> {list(xb.shape)}"]
    bad = ~np.isclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True)
    idx = np.argwhere(bad)
    out = [f"    {len(idx)} of {xa.size} values differ ({len(idx) / max(xa.size, 1):.2%})"]
    if not len(idx):
        return out
    with np.errstate(invalid="ignore"):
        d = np.abs(xa - xb)
    d = np.where(np.isnan(d), np.inf, d)
    worst = np.unravel_index(int(np.argmax(np.where(bad, d, -1))), xa.shape)
    out.append(f"    largest difference at {tuple(int(i) for i in worst)}: "
               f"old {xa[worst]:g} -> new {xb[worst]:g}")
    shown = ", ".join(f"{tuple(int(i) for i in p)}: {xa[tuple(p)]:g}->{xb[tuple(p)]:g}" for p in idx[:limit])
    out.append(f"    first differing positions: {shown}" + (" ..." if len(idx) > limit else ""))
    dv = d[bad]
    finite = dv[np.isfinite(dv)]
    if finite.size:
        if np.allclose(finite, np.round(finite)) and finite.max() <= 20:
            vals, counts = np.unique(np.round(finite).astype(int), return_counts=True)
            out.append("    size of differences: " + ", ".join(f"|d|={v}: {c}" for v, c in zip(vals, counts)))
        else:
            q = np.percentile(finite, [50, 90, 99, 100])
            out.append(f"    size of differences: median {q[0]:.3g}, p90 {q[1]:.3g}, p99 {q[2]:.3g}, max {q[3]:.3g}")
    if xa.ndim >= 2 and len(idx):
        rows = np.unique(idx[:, 0])
        out.append(f"    rows affected: {len(rows)} of {xa.shape[0]}"
                   + (f" ({rows[0]}..{rows[-1]})" if len(rows) > 1 else f" ({rows[0]})"))
    return out


def show_case(
    old: list[OutputRecord], new: list[OutputRecord], case_id: str,
    rtol: float = 1e-4, atol: float = 1e-5, normalize_text: bool = False, limit: int = 8,
) -> str:
    o = {r.case_id: r for r in old}
    w = {r.case_id: r for r in new}
    if case_id not in o or case_id not in w:
        near = difflib.get_close_matches(case_id, list(o) + list(w), n=5)
        where = "old" if case_id not in o else "new"
        raise ValueError(f"case '{case_id}' not found in the {where} file"
                         + (f"; did you mean: {', '.join(near)}?" if near else ""))
    ro, rn = o[case_id], w[case_id]
    L = [f"Case: {case_id}", ""] + _side("OLD", ro) + [""] + _side("NEW", rn) + [""]
    if ro.error is not None or rn.error is not None:
        L.append("Result: " + ("same crash in both" if (ro.error and rn.error) else
                               "NEW CRASH" if rn.error else "crash FIXED in the new version"))
        return "\n".join(L)
    diffs = diff_values(ro.value, rn.value, rtol=rtol, atol=atol, normalize_text=normalize_text)
    if not diffs:
        L.append(f"No differences (rtol={rtol:g}, atol={atol:g}).")
        return "\n".join(L)
    L.append(f"Differences ({len(diffs)}, rtol={rtol:g}, atol={atol:g}):")
    for d in diffs[:50]:
        L.append(f"  - {d.short()}")
        if d.kind == "value" and isinstance(d.old, str) and d.old.endswith("array values differ"):
            try:
                L += _array_detail(get_path(ro.value, d.path), get_path(rn.value, d.path), rtol, atol, limit)
            except (KeyError, IndexError, TypeError):
                pass
        elif d.kind == "value" and d.rel is not None and math.isfinite(d.rel):
            L.append(f"    change {d.detail:.4g} ({d.rel:.2%} of the value)")
    if len(diffs) > 50:
        L.append(f"  ... and {len(diffs) - 50} more")
    return "\n".join(L)
