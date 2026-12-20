"""Explain an array difference: measure it, then name the most likely cause.

No machine learning: a few deterministic checks on the differences (size, direction,
where they are, whether the output moved by one position, constant offset, scaling,
NaNs).  Every conclusion is printed together with the numbers it is based on, so the
developer can check it.  The cause is always a *likely* cause, never a certainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_INT_RANGE = {"uint8": 255, "int8": 255, "uint16": 65535, "int16": 65535}


@dataclass
class ArrayFacts:
    shape: tuple
    dtype: str
    n: int
    n_bad: int
    value_range: float
    range_text: str
    max_abs: float = 0.0
    worst_pos: tuple | None = None
    worst_old: float | None = None
    worst_new: float | None = None
    hist: list[tuple[str, int]] = field(default_factory=list)   # (label, count)
    small_share: float = 0.0   # share of differences <= 1 unit (integers) or <= 0.5% of range
    n_up: int = 0
    n_down: int = 0
    mean_signed: float = 0.0
    nan_new: int = 0
    nan_gone: int = 0
    rows: tuple[int, int] | None = None         # rows affected, total rows
    cols: tuple[int, int] | None = None
    channels: list[int] | None = None           # differing values per channel (images)
    border_share: float | None = None           # share of differences within 2 of an edge
    border_area: float | None = None            # share of the array that is border
    bbox: tuple[int, int, int, int] | None = None
    bbox_area: float | None = None
    shift: str | None = None                    # e.g. "1 position down"
    offset: float | None = None
    scale: float | None = None
    is_image: bool = False
    integer: bool = False

    @property
    def rel_max(self) -> float:
        return self.max_abs / self.value_range if self.value_range else float("inf")


@dataclass
class Diagnosis:
    cause: str
    meaning: str
    evidence: list[str]
    todo: list[str]
    kind: str            # rounding | rounding_bias | shift | offset | scale | border | nan | region | sparse | large


def _pos_text(p: tuple, f: ArrayFacts) -> str:
    if f.is_image and len(p) == 3:
        return f"row {p[0]}, col {p[1]}, channel {p[2]}"
    if len(p) == 2:
        return f"row {p[0]}, col {p[1]}"
    return str(tuple(int(i) for i in p))


def pos_text(p: tuple, f: ArrayFacts) -> str:
    return _pos_text(tuple(int(i) for i in p), f)


def _shift_check(xa: np.ndarray, xb: np.ndarray, tol: float) -> str | None:
    """Does NEW look like OLD moved by one position along rows or columns?"""
    if xa.ndim < 2 or min(xa.shape[:2]) < 6:
        return None
    inner = (slice(2, -2), slice(2, -2))
    base = np.mean(np.abs(xa[inner] - xb[inner]) > tol)
    if base < 0.05:
        return None
    best, name = base, None
    for axis, labels in ((0, ("down", "up")), (1, ("right", "left"))):
        for s, lab in zip((1, -1), labels):
            moved = np.roll(xa, s, axis=axis)
            m = np.mean(np.abs(moved[inner] - xb[inner]) > tol)
            if m < best:
                best, name = m, f"1 position {lab} ({'rows' if axis == 0 else 'columns'})"
    if name and best < 0.5 * base:
        return name
    return None


def array_facts(old: np.ndarray, new: np.ndarray, rtol: float, atol: float, dtype: str = "") -> ArrayFacts:
    xa = np.asarray(old, dtype=float)
    xb = np.asarray(new, dtype=float)
    bad = ~np.isclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True)
    integer = dtype.startswith(("uint", "int")) or (
        np.all(np.isfinite(xa)) and np.all(np.isfinite(xb)) and np.allclose(xa, np.round(xa))
        and np.allclose(xb, np.round(xb)))
    if dtype in _INT_RANGE:
        vr = float(_INT_RANGE[dtype])
        rng = "0..255 for uint8" if dtype == "uint8" else f"full {dtype} range"
    else:
        fin = np.concatenate([xa[np.isfinite(xa)], xb[np.isfinite(xb)]])
        vr = float(fin.max() - fin.min()) if fin.size else 0.0
        rng = f"observed range {fin.min():.4g}..{fin.max():.4g}" if fin.size else "no finite values"
        vr = vr or (float(np.abs(fin).max()) if fin.size else 0.0) or 1.0
    is_image = dtype == "uint8" and xa.ndim in (2, 3) and (xa.ndim == 2 or xa.shape[-1] in (1, 3, 4))
    f = ArrayFacts(tuple(xa.shape), dtype, int(xa.size), int(bad.sum()), vr, rng,
                   is_image=is_image, integer=bool(integer))
    f.nan_new = int(np.sum(np.isnan(xb) & ~np.isnan(xa)))
    f.nan_gone = int(np.sum(np.isnan(xa) & ~np.isnan(xb)))
    if not f.n_bad:
        return f
    with np.errstate(invalid="ignore"):
        sd = xb - xa
    d = np.abs(sd)
    dv = d[bad]
    fin = np.isfinite(dv)
    if fin.any():
        f.max_abs = float(dv[fin].max())
        w = np.unravel_index(int(np.argmax(np.where(bad & np.isfinite(d), d, -1))), xa.shape)
        f.worst_pos = tuple(int(i) for i in w)
        f.worst_old, f.worst_new = float(xa[w]), float(xb[w])
        if f.integer and f.max_abs <= 20:
            vals, cnt = np.unique(np.round(dv[fin]).astype(int), return_counts=True)
            f.hist = [(str(v), int(c)) for v, c in zip(vals, cnt)]
            f.small_share = float(np.mean(np.round(dv[fin]) <= 1))
        else:
            q = np.percentile(dv[fin], [50, 90, 99, 100])
            f.hist = [("median", float(q[0])), ("p90", float(q[1])), ("p99", float(q[2])), ("max", float(q[3]))]
            f.small_share = float(np.mean(dv[fin] <= 0.005 * vr))
    s = sd[bad]
    s = s[np.isfinite(s)]
    f.n_up, f.n_down = int(np.sum(s > 0)), int(np.sum(s < 0))
    f.mean_signed = float(s.mean()) if s.size else 0.0
    idx = np.argwhere(bad)
    if xa.ndim >= 2:
        H, W = xa.shape[0], xa.shape[1]
        r, c = idx[:, 0], idx[:, 1]
        f.rows = (len(np.unique(r)), H)
        f.cols = (len(np.unique(c)), W)
        edge = (r < 2) | (r >= H - 2) | (c < 2) | (c >= W - 2)
        f.border_share = float(edge.mean())
        f.border_area = 1 - max(H - 4, 0) * max(W - 4, 0) / (H * W)
        f.bbox = (int(r.min()), int(r.max()), int(c.min()), int(c.max()))
        f.bbox_area = (r.max() - r.min() + 1) * (c.max() - c.min() + 1) / (H * W)
        if is_image and xa.ndim == 3:
            f.channels = [int(np.sum(idx[:, 2] == k)) for k in range(xa.shape[2])]
        tol = max(atol, 0.5 if f.integer else 1e-9)
        f.shift = _shift_check(xa, xb, tol)
    # constant offset / scale (over all values)
    allfin = np.isfinite(sd)
    if f.n_bad > 0.9 * f.n and allfin.any():
        sv = sd[allfin]
        if np.ptp(sv) <= max(atol, 1e-9 * vr) * 2 and abs(sv.mean()) > 0:
            f.offset = float(sv.mean())
        nz = allfin & (np.abs(xa) > 1e-12)
        if f.offset is None and nz.sum() > 10:
            ratio = xb[nz] / xa[nz]
            if np.std(ratio) <= 1e-6 * max(abs(np.mean(ratio)), 1) and abs(np.mean(ratio) - 1) > 1e-6:
                f.scale = float(np.mean(ratio))
    return f


def _pct(x: float) -> str:
    return "<1%" if 0 < x < 0.005 else f"{x:.0%}"


def _fmt(x: float) -> str:
    return f"{x:g}" if abs(x) >= 1e-3 or x == 0 else f"{x:.3g}"


def facts_lines(f: ArrayFacts) -> list[str]:
    """Part 1 of the explanation: what is different in the output (facts only)."""
    L = []
    pct = f.n_bad / max(f.n, 1)
    L.append(f"{f.n_bad} of {f.n} values differ ({pct:.1%}); {f.n - f.n_bad} are identical")
    if not f.n_bad:
        return L
    if f.hist and f.hist[0][0] not in ("median",):
        tot = sum(c for _, c in f.hist)
        L.append("size of the differences: " + ", ".join(
            f"{lab} level{'s' if lab != '1' else ''}: {c} ({_pct(c / tot)})" for lab, c in f.hist))
    elif f.hist:
        L.append("size of the differences: " + ", ".join(f"{lab} {v:.3g}" for lab, v in f.hist))
    if f.worst_pos is not None:
        L.append(f"largest difference: {_fmt(f.max_abs)} = {f.rel_max:.1%} of the value range "
                 f"({f.range_text}), at {_pos_text(f.worst_pos, f)}: "
                 f"old {_fmt(f.worst_old)} -> new {_fmt(f.worst_new)}")
    if f.n_up + f.n_down:
        tot = f.n_up + f.n_down
        if max(f.n_up, f.n_down) / tot < 0.6:
            dirn = "no direction: about as many values went up as down"
        else:
            dirn = f"mostly {'HIGHER' if f.n_up > f.n_down else 'LOWER'} in the new version"
        L.append(f"direction: new higher {f.n_up}, new lower {f.n_down} "
                 f"(mean change {f.mean_signed:+.3g}) -> {dirn}")
    if f.rows is not None:
        where = f"where: {f.rows[0]} of {f.rows[1]} rows, {f.cols[0]} of {f.cols[1]} columns"
        if f.channels:
            where += ", per channel " + "/".join(str(c) for c in f.channels)
        if f.border_share is not None and f.border_share > 0.8 and f.border_area < 0.5:
            where += f"; {f.border_share:.0%} at the image border"
        elif f.bbox_area is not None and f.bbox_area < 0.25:
            b = f.bbox
            where += f"; only inside rows {b[0]}..{b[1]}, cols {b[2]}..{b[3]}"
        else:
            where += "; spread over the whole output"
        L.append(where)
    if f.nan_new or f.nan_gone:
        L.append(f"NaN: {f.nan_new} new, {f.nan_gone} gone")
    return L


def diagnose(f: ArrayFacts, small_change: float = 0.02, atol_hint: str | None = None,
             has_baseline: bool = False) -> Diagnosis | None:
    """Part 2: the most likely cause, with the evidence it is based on.

    Without a baseline (second run of OLD), non-determinism cannot be ruled out; for every
    cause except rounding the advice then starts with recording one.
    """
    dg = _diagnose(f, small_change, atol_hint)
    if dg is None or has_baseline or dg.kind in ("rounding", "rounding_bias"):
        return dg
    if f.bbox is not None and f.cols and f.bbox[2] == 0 and f.bbox[3] == f.cols[1] - 1 \
            and f.rows and f.rows[0] < f.rows[1]:
        dg.evidence.append("the changed area is a full-width band of rows - this is also how multi-threaded "
                           "code splits an image, so it may be non-determinism")
    dg.todo.insert(0, "rule out non-determinism first: record the OLD version a second time and add "
                      "--baseline OLD_AGAIN.jsonl")
    return dg


def _diagnose(f: ArrayFacts, small_change: float, atol_hint: str | None) -> Diagnosis | None:
    if not f.n_bad and not (f.nan_new or f.nan_gone):
        return None
    tot = max(f.n_up + f.n_down, 1)
    bias = (f.n_up - f.n_down) / tot
    spread = f.rows is None or (f.rows[0] / f.rows[1] > 0.5 and (f.bbox_area or 1) > 0.25)
    ev = []
    if f.nan_new or f.nan_gone:
        return Diagnosis(
            "NaN values appear or disappear",
            "a numerical problem (overflow, division by zero, log of 0) or a change in how missing "
            "values are handled",
            [f"{f.nan_new} new NaN, {f.nan_gone} NaN gone"],
            ["find the first NaN position and check the inputs there", ("read the release notes for "
             "changes in NaN / missing-value handling")], "nan")
    if f.shift:
        return Diagnosis(
            f"the output moved by {f.shift}",
            "a coordinate convention changed (e.g. pixel centre at 0 vs 0.5, anchor, rounding of "
            "coordinates) - the values are mostly the same, only shifted",
            [f"comparing OLD shifted by {f.shift} with NEW removes most differences"],
            ["check the release notes for coordinate / alignment / half-pixel changes",
             "downstream code that uses positions (boxes, keypoints, masks) may be off by one"],
            "shift")
    if f.offset is not None:
        return Diagnosis(
            f"every value changed by the same amount ({f.offset:+g})",
            "a changed constant: default offset, bias, zero point or brightness",
            [f"all {f.n_bad} differing values differ by exactly {f.offset:+g}"],
            ["look for a changed default parameter or zero point"], "offset")
    if f.scale is not None:
        return Diagnosis(
            f"every value is scaled by {f.scale:.6g}",
            "normalisation or units changed (e.g. 0..1 vs 0..255, degrees vs radians)",
            [f"NEW / OLD is {f.scale:.6g} for all values"],
            ["check for changed normalisation / unit defaults"], "scale")
    if f.border_share is not None and f.border_share > 0.8 and (f.border_area or 1) < 0.5:
        return Diagnosis(
            "only the edges changed",
            "border handling changed (padding / extrapolation mode, how pixels outside the input "
            "are filled)",
            [(f"{f.border_share:.0%} of the differences are within 2 positions of the edge, "
              f"which is only {f.border_area:.0%} of the array")],
            ["pass the border mode explicitly so both versions do the same",
             "usually harmless unless edges matter (small images, tiling)"], "border")
    if f.rel_max <= small_change:
        ev.append(f"largest difference is {f.rel_max:.1%} of the value range")
        if f.integer and f.hist and f.hist[0][0] == "1":
            ev.append(f"{f.small_share:.0%} of differences are exactly 1 level")
        if spread:
            ev.append("spread over the whole output, not in one region")
        if abs(bias) > 0.6:
            dirn = "higher" if bias > 0 else "lower"
            ev.append(f"{max(f.n_up, f.n_down) / tot:.0%} of differences go the same way ({dirn})")
            return Diagnosis(
                f"small one-directional change (new values slightly {dirn})",
                "a changed rounding rule (e.g. truncation vs round-to-nearest) or a small change in a "
                "constant; harmless alone, but it can add up over many processing steps",
                ev,
                [f"accept it: rerun with --atol {atol_hint}" if atol_hint else "accept it with a small --atol",
                 "if outputs are processed again and again, check that the drift does not add up"],
                "rounding_bias")
        ev.append("no direction (about as many up as down)")
        visible = ""
        if f.is_image:
            visible = (f"; for an image, {_fmt(f.max_abs)} of 255 levels is not visible"
                       if f.max_abs <= 8 else "")
        return Diagnosis(
            "same algorithm, slightly different arithmetic",
            "typical when a function is re-implemented or optimised (vectorised / SIMD code, fixed-point "
            "instead of float, different order of additions) or built with another compiler or for "
            "another CPU" + visible,
            ev,
            [f"accept it: rerun with --atol {atol_hint}" if atol_hint else "accept it with a small --atol",
             ("if you need bit-identical results across versions, pin the version (or check if the "
              "library has a bit-exact mode)")],
            "rounding")
    big = f"largest difference is {f.rel_max:.0%} of the value range"
    if f.bbox_area is not None and f.bbox_area < 0.25:
        b = f.bbox
        return Diagnosis(
            "a large change in one region",
            "the new version behaves differently for some content (an edge case, a threshold, a "
            "special value); look at this region",
            [big, (f"all differences inside rows {b[0]}..{b[1]}, cols {b[2]}..{b[3]} "
                   f"({f.bbox_area:.0%} of the output)")],
            ["look at the input in that region", "check the release notes for this function"], "region")
    if f.n_bad / max(f.n, 1) < 0.01:
        return Diagnosis(
            "a few values changed a lot",
            "edge cases: ties, values near a threshold, near-zero divisions",
            [big, f"only {f.n_bad} of {f.n} values ({f.n_bad / f.n:.2%})"],
            ["look at the inputs at those positions"], "sparse")
    return Diagnosis(
        "the output is substantially different",
        "the algorithm, model weights or a default parameter changed - this is a real behaviour change",
        [big, f"{f.n_bad / f.n:.0%} of values differ"],
        ["read the release notes for this function", "decide which result is correct before switching"],
        "large")


# ------------------------------------------------------------------ scalar numbers

_FLOAT_ROUNDING = 1e-6  # relative; covers float64 and accumulated float32 rounding


def scalar_cause(pairs: list[tuple[float, float]], small_change: float = 0.02) -> Diagnosis | None:
    """Likely cause for changed plain numbers (not arrays), from (old, new) pairs."""
    pairs = [(float(a), float(b)) for a, b in pairs
             if isinstance(a, (int, float)) and isinstance(b, (int, float))
             and not isinstance(a, bool) and not isinstance(b, bool)
             and np.isfinite(a) and np.isfinite(b)]
    if not pairs:
        return None
    rels = [abs(b - a) / max(abs(a), abs(b), 1e-12) for a, b in pairs]
    mx = max(rels)
    integers = all(float(a).is_integer() and float(b).is_integer() for a, b in pairs)
    if mx <= _FLOAT_ROUNDING and not integers:
        return Diagnosis(
            "floating-point rounding",
            "different order of operations, compiler, BLAS or CPU; harmless",
            [f"largest relative difference {mx:.1e} (float rounding is about 1e-16 to 1e-7)"],
            ["accept it with a small --rtol"], "rounding")
    nz = [(a, b) for a, b in pairs if abs(a) > 1e-12]
    if len(nz) >= 2:
        ratios = np.array([b / a for a, b in nz])
        if np.ptp(ratios) <= 1e-9 * max(abs(ratios.mean()), 1) and abs(ratios.mean() - 1) > 1e-9:
            return Diagnosis(
                f"every value is scaled by {ratios.mean():.6g}",
                "normalisation or units changed", [f"NEW / OLD = {ratios.mean():.6g} in all {len(nz)} cases"],
                ["check for changed normalisation / unit defaults"], "scale")
        offs = np.array([b - a for a, b in pairs])
        if np.ptp(offs) <= 1e-9 * max(abs(offs.mean()), 1e-12) and offs.mean() != 0:
            return Diagnosis(
                f"every value changed by the same amount ({offs.mean():+.6g})",
                "a changed constant: offset, bias or default", [f"NEW - OLD = {offs.mean():+.6g} in all cases"],
                ["look for a changed default parameter"], "offset")
    if integers:
        return None
    ev = [f"largest relative difference {mx:.2%}, far larger than floating-point rounding (about 1e-16)"]
    if len(rels) > 1 and max(rels) > 3 * min(rels):
        ev.append(f"the size of the change depends on the input ({min(rels):.2%} to {max(rels):.2%})")
    return Diagnosis(
        "a different formula or default setting (not rounding)",
        "e.g. sample vs population formula (n-1 vs n), a different interpolation / quantile method, "
        "different default parameters - or reduced precision (float32 / float16 / quantized)",
        ev,
        ["compare the two documented definitions / defaults before accepting",
         "if it is acceptable, accept it with --rtol (relative) rather than --atol"],
        "formula")
