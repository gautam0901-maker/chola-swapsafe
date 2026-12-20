"""Turn a comparison into a review a developer can act on.

A reviewer needs four things (and not a data dump):
  1. WHAT was switched     - package versions (major/minor/patch), Python, platform, build
  2. WHAT changed, ranked  - findings by severity, each with an example and a command to inspect it
  3. WHY it may have changed - hints: warnings the old version gave, systematic vs input-dependent,
                             rounding-size vs large differences, non-determinism
  4. WHAT to do next       - release notes to read, cases to inspect, noise to rule out

Severity classes (most important first):
  BREAKING   crash, missing field, different structure (list length, shape, type)
  BEHAVIOUR  same structure, different results
  TYPE       same values, different type/dtype (e.g. object -> str, float64 -> float32)
  PRECISION  small numeric differences (<= small_change of the value range): rounding, SIMD, compiler
  ADDED      new extra output fields (usually safe)
  FIXED      the old version crashed, the new one works
  NOISE      also changes between two runs of the OLD version (non-deterministic)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .agreement import AgreementResult, ChangedCase, OutputRecord
from .structdiff import generic

ORDER = ["BREAKING", "BEHAVIOUR", "TYPE", "PRECISION", "ADDED", "FIXED", "NOISE"]
MEANING = {
    "BREAKING": "can break code that uses the output (crash, missing field, different structure)",
    "BEHAVIOUR": "same structure, different results",
    "TYPE": "same values, different data type",
    "PRECISION": "small number differences (rounding / precision)",
    "ADDED": "new extra output (usually safe)",
    "FIXED": "the old version crashed, the new one works",
    "NOISE": "also changes WITHOUT the update (non-deterministic)",
}
_TYPE_FIELD = re.compile(r"(^|[.\]])(dtype|dtypes|type)(\.|\[|$)", re.IGNORECASE)


@dataclass
class EnvChange:
    what: str
    old: Any
    new: Any
    kind: str  # MAJOR / minor / patch / build / changed / added / removed / same
    link: str | None = None


@dataclass
class Finding:
    severity: str
    group: str
    title: str
    cases: list[str]
    group_total: int | None = None
    max_abs_diff: float | None = None
    max_rel: float | None = None
    example_case: str | None = None
    example: str | None = None
    hints: list[str] = field(default_factory=list)
    observed: list[str] = field(default_factory=list)   # 1. what is different in the output (facts)
    cause: str | None = None                             # 2. likely cause (from diagnose)
    cause_meaning: str | None = None
    cause_kind: str | None = None


@dataclass
class Review:
    env: list[EnvChange] = field(default_factory=list)
    env_notes: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    inspect_cmd: str = "swapsafe show OLD NEW --case CASE_ID"
    baseline_path: str | None = None
    rules: list[dict] = field(default_factory=list)   # comparison rules used, with accepted changes


# ----------------------------------------------------------------- environment


def _release(v: str) -> tuple[list[int], str, str]:
    public, _, local = str(v).partition("+")
    nums = [int(x) for x in re.findall(r"\d+", public)[:3]]
    return nums + [0] * (3 - len(nums)), public, local


def bump_kind(old: str | None, new: str | None) -> str:
    if old is None and new is not None:
        return "added"
    if new is None and old is not None:
        return "removed"
    if old == new:
        return "same"
    (ro, po, lo), (rn, pn, ln) = _release(old), _release(new)
    if ro[0] != rn[0]:
        return "MAJOR"
    if ro[1] != rn[1]:
        return "minor"
    if ro[2] != rn[2]:
        return "patch"
    if po != pn:
        return "build"  # e.g. 4.14.0.94 vs 4.14.0.95, or pre/post releases
    return "build" if lo != ln else "same"


def _changelog(name: str, version: str | None, meta: dict | None) -> str | None:
    urls = ((meta or {}).get("environment", {}).get("package_urls") or {}).get(name) or {}
    for key, url in urls.items():
        if any(w in key.lower() for w in ("changelog", "release", "news", "changes", "whatsnew", "history")):
            return url
    return f"https://pypi.org/project/{name}/{version}/" if version else None


def environment_changes(meta_old: dict | None, meta_new: dict | None) -> tuple[list[EnvChange], list[str]]:
    if not meta_old and not meta_new:
        return [], [("No .meta.json next to the files: record with `swapsafe record` to see what "
                     "changed in the environment (package versions, Python, platform).")]
    if not meta_old or not meta_new:
        return [], ["Only one of the two files has a .meta.json; environment comparison skipped."]
    eo, en = meta_old.get("environment", {}), meta_new.get("environment", {})
    out: list[EnvChange] = []
    for name in sorted(set(eo.get("packages", {})) | set(en.get("packages", {}))):
        vo, vn = eo.get("packages", {}).get(name), en.get("packages", {}).get(name)
        if vo is None and vn is None:
            continue
        kind = bump_kind(vo, vn)
        out.append(EnvChange(name, vo, vn, kind, _changelog(name, vn, meta_new) if kind != "same" else None))
    for key, label in (("python", "Python"), ("implementation", "Python implementation"),
                       ("platform", "Platform"), ("machine", "CPU architecture")):
        vo, vn = eo.get(key), en.get(key)
        if vo != vn:
            out.append(EnvChange(label, vo, vn, "changed"))
    notes: list[str] = []
    if meta_old.get("harness_sha256") and meta_old.get("harness_sha256") != meta_new.get("harness_sha256"):
        notes.append("WARNING: the test script (harness) is DIFFERENT between the two recordings. "
                     "Differences may come from the script, not from the update.")
    io, inew = meta_old.get("info"), meta_new.get("info")
    if isinstance(io, dict) and isinstance(inew, dict):
        for key in sorted(set(io) | set(inew)):
            a, b = io.get(key), inew.get(key)
            if a == b:
                continue
            if isinstance(a, list) and isinstance(b, list):
                boring = ("general configuration", "version control")
                gone = [x for x in a if x not in b and not str(x).lower().startswith(boring)][:4]
                new = [x for x in b if x not in a and not str(x).lower().startswith(boring)][:4]
                if not gone and not new:
                    continue
                notes.append(f"info '{key}' differs: " + "; ".join(
                    [f"old: {_cut(x)}" for x in gone] + [f"new: {_cut(x)}" for x in new]))
            elif not isinstance(a, (list, dict)) and not isinstance(b, (list, dict)):
                notes.append(f"info '{key}': {a} -> {b}")
    if any(c.what in ("Platform", "CPU architecture") for c in out):
        notes.append("Platform differs: small number differences between CPU types are normal "
                     "(different SIMD/compiler code paths).")
    return out, notes


def _cut(x: Any, n: int = 90) -> str:
    s = " ".join(str(x).split())
    return s if len(s) <= n else s[: n - 3] + "..."


# ----------------------------------------------------------------- findings


def classify(ch: ChangedCase, small_change: float = 0.02) -> str:
    if ch.unstable:
        return "NOISE"
    s = ch.summary or ""
    if s.startswith(("NEW CRASH", "crash type")):
        return "BREAKING"
    if s.startswith("crash FIXED"):
        return "FIXED"
    if ch.diffs:
        kinds = {d.kind for d in ch.diffs}
        if kinds & {"type", "removed", "length", "shape"}:
            return "BREAKING"
        values = [d for d in ch.diffs if d.kind == "value"]
        typeish = [d for d in values if _TYPE_FIELD.search(generic(d.path))]
        other = [d for d in values if d not in typeish]
        if other:
            if all(d.rel is not None and d.rel <= small_change for d in other):
                return "TYPE" if (typeish or "dtype" in kinds) else "PRECISION"
            return "BEHAVIOUR"
        if typeish or "dtype" in kinds:
            return "TYPE"
        if kinds <= {"added"}:
            return "ADDED"
        return "BEHAVIOUR"
    if isinstance(ch.old, str) and ch.old.startswith("shape"):
        return "BREAKING"
    if ch.rel is not None and math.isfinite(ch.rel) and ch.rel <= small_change:
        return "PRECISION"
    return "BEHAVIOUR"


def _group_key(ch: ChangedCase, severity: str, use_prefix: bool) -> str:
    if severity in ("BREAKING", "FIXED") and ch.summary and "CRASH" in ch.summary.upper():
        return ch.summary.split(":", 1)[0] + ":" + _cut(ch.summary.split(":", 1)[-1], 60)
    if use_prefix:
        return ch.case_id.split("/", 1)[0]
    if ch.diffs:
        first = next((d for d in ch.diffs if d.kind != "added"), ch.diffs[0])
        return generic(first.path)
    return "(output)"


def _title(sev: str, chs: list[ChangedCase], group: str) -> str:
    ex = chs[0]
    if sev == "BREAKING" and ex.summary and "CRASH" in ex.summary.upper():
        return ex.summary.replace("NEW CRASH ", "NEW CRASH: ")
    if sev == "FIXED":
        return ex.summary or "crash fixed"
    if sev == "NOISE":
        return "output changes even between two runs of the OLD version"
    if ex.diffs:
        kinds = sorted({d.kind for c in chs for d in c.diffs})
        if sev == "BREAKING":
            d = next(d for d in ex.diffs if d.kind in ("type", "removed", "length", "shape"))
            return f"structure changed ({', '.join(k for k in kinds if k != 'value')}), e.g. {d.short()}"
        if sev == "TYPE":
            d = next((d for d in ex.diffs if d.kind == "dtype" or _TYPE_FIELD.search(generic(d.path))), ex.diffs[0])
            return f"data type changed, e.g. {d.short()}"
        if sev == "ADDED":
            names = sorted({generic(d.path) for c in chs for d in c.diffs if d.kind == "added"})
            return "new output field(s): " + ", ".join(names[:5])
    rels = [c.rel for c in chs if c.rel is not None and math.isfinite(c.rel)]
    mx = [c.max_abs_diff for c in chs if c.max_abs_diff is not None and math.isfinite(c.max_abs_diff)]
    size = ""
    if mx:
        size = f" (max |diff| {max(mx):.3g}"
        size += f" = {max(rels):.1%} of the value range)" if rels else ")"
    if sev == "PRECISION":
        return "small number differences" + size
    return "results changed" + size


def build_review(
    a: AgreementResult,
    old: list[OutputRecord],
    old_path: str = "OLD",
    new_path: str = "NEW",
    meta_old: dict | None = None,
    meta_new: dict | None = None,
    small_change: float = 0.02,
    new: list[OutputRecord] | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    baseline_path: str | None = None,
) -> Review:
    rv = Review()
    tol = (f" --rtol {rtol:g}" if rtol != 1e-4 else "") + (f" --atol {atol:g}" if atol != 1e-5 else "")
    rv.inspect_cmd = f'swapsafe show "{old_path}" "{new_path}"{tol} --case '
    rv.baseline_path = baseline_path
    rv.rules = list(a.rules_used)
    rv.env, rv.env_notes = environment_changes(meta_old, meta_new)
    old_by_id = {r.case_id: r for r in old}
    group_total = {g["group"]: g["cases"] for g in a.groups}
    use_prefix = bool(a.groups)

    buckets: dict[tuple[str, str], list[ChangedCase]] = {}
    for ch in a.changed:
        if ch.unstable:
            continue  # noise is reported from the baseline below
        sev = classify(ch, small_change)
        buckets.setdefault((sev, _group_key(ch, sev, use_prefix)), []).append(ch)
    if a.unstable_ids:
        by_id = {ch.case_id: ch for ch in a.changed}
        for cid in a.unstable_ids:
            ch = by_id.get(cid) or ChangedCase(cid, None, None, unstable=True)
            key = cid.split("/", 1)[0] if use_prefix else "(output)"
            buckets.setdefault(("NOISE", key), []).append(ch)

    for (sev, group), chs in buckets.items():
        f = Finding(sev, group, _title(sev, chs, group), [c.case_id for c in chs])
        if f.title.startswith("NEW CRASH: "):
            f.title = "NEW CRASH " + f.title[len("NEW CRASH: "):]
        f.group_total = group_total.get(group) if use_prefix else None
        mx = [c.max_abs_diff for c in chs if c.max_abs_diff is not None and math.isfinite(c.max_abs_diff)]
        rl = [c.rel for c in chs if c.rel is not None and math.isfinite(c.rel)]
        f.max_abs_diff = max(mx) if mx else None
        f.max_rel = max(rl) if rl else None
        f.example_case = chs[0].case_id
        f.example = chs[0].summary or f"{chs[0].old!r} -> {chs[0].new!r}"
        if sev != "NOISE":
            _explain(f, chs, old_by_id, {r.case_id: r for r in new} if new else {}, rtol, atol,
                     small_change, a.baseline_used)
        # hints
        if f.group_total:
            if len(chs) == f.group_total and f.group_total > 1:
                f.hints.append(f"all {f.group_total} inputs of '{group}' are affected -> systematic change "
                               "(implementation, default setting or precision changed)")
            elif len(chs) < f.group_total:
                f.hints.append(f"only {len(chs)} of {f.group_total} inputs affected -> depends on the input data")
        warned = [w for c in chs for w in (old_by_id.get(c.case_id).warnings or [])
                  if old_by_id.get(c.case_id) is not None and isinstance(w, dict)]
        if warned:
            w = warned[0]
            f.hints.append(f"the OLD version warned: {w.get('category')}: {_cut(w.get('message', ''), 100)}")
        if sev == "PRECISION" and f.max_abs_diff is not None:
            if f.cause_kind == "formula":
                f.hints.append("small, but NOT rounding: accept it only if the different definition is fine "
                               f"for you (e.g. --rtol {_nice_up(f.max_rel or 0)})")
            else:
                f.hints.append(f"rounding-size difference; to accept it rerun with --atol {_nice_up(f.max_abs_diff)}")
        if sev == "BEHAVIOUR" and f.max_rel is not None and f.max_rel > 0.25:
            f.hints.append("LARGE difference (more than 25% of the value range): check correctness, not rounding")
        if sev == "NOISE":
            f.hints.append("non-deterministic: fix seeds / threads before trusting comparisons of these cases")
        if sev == "TYPE":
            f.hints.append("code that checks or depends on the type (e.g. dtype == 'object', float64 math) "
                           "may behave differently even though the values look the same")
        if sev == "ADDED":
            f.hints.append("extra fields rarely break code, unless it compares whole outputs or schemas")
        rv.findings.append(f)

    rv.findings.sort(key=lambda f: (ORDER.index(f.severity), -len(f.cases), f.group))
    by_group: dict[str, list[Finding]] = {}
    for f in rv.findings:
        if f.severity != "NOISE":
            by_group.setdefault(f.group, []).append(f)
    for fs in by_group.values():
        if len(fs) > 1 and fs[0].group != "(output)":
            total = fs[0].group_total
            if total and sum(len(f.cases) for f in fs) == total:
                for f in fs:  # all inputs changed, only split by size: "only k of n" would mislead
                    f.hints = [h for h in f.hints if not h.startswith("only ")]
                    f.hints.insert(0, f"all {total} inputs of '{f.group}' changed (split by size of change)")
            for f in fs:
                other = ", ".join(sorted({g.severity for g in fs if g is not f}))
                f.hints.append(f"'{f.group}' also has {other} changes - probably the same cause")
    rv.next_steps = _next_steps(a, rv)
    return rv


def _first_array_diff(ch: ChangedCase):
    for d in ch.diffs or []:
        if d.kind == "value" and isinstance(d.old, str) and d.old.endswith("array values differ"):
            return d
    return None


def _explain(f: Finding, chs: list[ChangedCase], old_by_id: dict, new_by_id: dict,
             rtol: float, atol: float, small_change: float, has_baseline: bool) -> None:
    """Fill f.observed (facts) and f.cause (likely cause) - facts first, interpretation second."""
    from .diagnose import array_facts, diagnose
    from .show import get_path

    facts, kinds, diags = [], {}, {}
    raw_line = ""
    for ch_ in chs[:200]:
        ch = ch_
        d = _first_array_diff(ch)
        ro, rn = old_by_id.get(ch.case_id), new_by_id.get(ch.case_id)
        if d is None or ro is None or rn is None:
            continue
        try:
            va, vb = get_path(ro.value, d.path), get_path(rn.value, d.path)
        except (KeyError, IndexError, TypeError):
            continue
        if not (isinstance(va, dict) and "__ndarray__" in va and isinstance(vb, dict) and "__ndarray__" in vb):
            continue
        import numpy as np
        xa, xb = np.asarray(va["__ndarray__"], dtype=float), np.asarray(vb["__ndarray__"], dtype=float)
        if xa.shape != xb.shape:
            continue
        fa = array_facts(xa, xb, rtol, atol, str(va.get("dtype") or ""))
        dg = diagnose(fa, small_change, _nice_up(fa.max_abs) if fa.max_abs else None, has_baseline)
        facts.append(fa)
        if not raw_line and fa.worst_pos is not None and xa.ndim >= 2:
            r, c = fa.worst_pos[0], fa.worst_pos[1]
            rest = tuple(fa.worst_pos[2:])
            c0 = max(0, min(c - 2, xa.shape[1] - 5))
            sl = (r, slice(c0, c0 + 5), *rest)
            fmt = (lambda v: f"{int(v)}") if fa.integer else (lambda v: f"{v:.4g}")
            ch = f", channel {rest[0]}" if fa.is_image and rest else (f", index {rest}" if rest else "")
            raw_line = (f"raw ({ch_.case_id}, row {r}, cols {c0}..{c0 + len(xa[sl]) - 1}{ch}): "
                        f"old [{' '.join(fmt(v) for v in xa[sl])}] -> new [{' '.join(fmt(v) for v in xb[sl])}]")
        if dg:
            kinds[dg.kind] = kinds.get(dg.kind, 0) + 1
            diags.setdefault(dg.kind, dg)
    if facts:
        n = sum(x.n for x in facts)
        bad = sum(x.n_bad for x in facts)
        mx = max(facts, key=lambda x: x.max_abs)
        line = (f"output: {bad / max(n, 1):.1%} of values differ"
                + (f" (all {len(facts)} cases together)" if len(facts) > 1 else "")
                + f"; largest {mx.max_abs:g} = {mx.rel_max:.1%} of the value range")
        ones = [x for x in facts if x.integer and x.hist and x.hist[0][0] == "1"]
        if ones and len(ones) == len(facts):
            c1 = sum(dict(x.hist).get("1", 0) for x in facts)
            line += f"; {c1 / max(bad, 1):.0%} are 1 level"
        up = sum(x.n_up for x in facts)
        dn = sum(x.n_down for x in facts)
        if up + dn:
            line += ("; no direction" if max(up, dn) / (up + dn) < 0.6
                     else f"; mostly {'higher' if up > dn else 'lower'} in NEW")
        f.observed.append(line)
        if raw_line:
            f.observed.append(raw_line)
        if kinds:
            k = max(kinds, key=kinds.get)
            dg = diags[k]
            f.cause = f"{dg.cause} ({kinds[k]} of {len(facts)} case{'s' if len(facts) != 1 else ''})"
            f.cause_meaning = dg.meaning
            f.cause_kind = dg.kind
            if dg.kind not in ("rounding", "rounding_bias") and dg.todo:
                f.hints.append(dg.todo[0])
        return
    # plain numbers: rounding, scale, offset or a different formula?
    from .diagnose import scalar_cause
    pairs = [(d.old, d.new) for ch in chs for d in (ch.diffs or []) if d.kind == "value"]
    if not pairs:
        pairs = [(ch.old, ch.new) for ch in chs]
    dg = scalar_cause(pairs, small_change)
    if dg is not None:
        f.cause, f.cause_meaning, f.cause_kind = dg.cause, dg.meaning, dg.kind
    # non-array findings: show one concrete example of the output difference
    for ch in chs:
        for d in ch.diffs or []:
            if d.short() not in f.title:
                f.observed.append(f"e.g. {ch.case_id}: {_cut(d.short(), 110)}")
            return


def _next_steps(a: AgreementResult, rv: Review) -> list[str]:
    steps: list[str] = []
    sev_count: dict[str, int] = {}
    for f in rv.findings:
        sev_count[f.severity] = sev_count.get(f.severity, 0) + len(f.cases)
    if any("DIFFERENT between the two recordings" in n for n in rv.env_notes):
        steps.append("Re-record old and new with the SAME test script; otherwise the comparison is not valid.")
    for r in rv.rules:
        if r["cases"] == 0:
            steps.append(f"Your rule '{r['pattern']}' matched no case: fix the pattern or remove the rule.")
    acc = len(a.accepted_by_rules)
    if acc:
        steps.append(f"Your rules accepted {acc} change(s). Check that every rule still has a good reason; "
                     "--no-rules shows everything they hide.")
    if sev_count.get("BREAKING"):
        steps.append(f"Fix or consciously accept the {sev_count['BREAKING']} BREAKING case(s) first; "
                     "they can make code that uses these outputs fail.")
    for c in rv.env:
        if c.kind in ("MAJOR", "minor") and c.link:
            steps.append(f"Read the release notes for {c.what} {c.old} -> {c.new} ({c.kind} update): {c.link}")
    top = next((f for f in rv.findings if f.severity != "NOISE"), None)
    if top is not None:
        steps.append(f"Inspect an example of the top finding: {rv.inspect_cmd}{_quote(top.example_case)}")
    if sev_count and set(sev_count) <= {"PRECISION", "NOISE", "ADDED"} and sev_count.get("PRECISION"):
        worst = max((f.max_abs_diff or 0) for f in rv.findings if f.severity == "PRECISION")
        if any(f.cause_kind == "formula" for f in rv.findings if f.severity == "PRECISION"):
            steps.append("Only small number differences, but some come from a different formula or default, "
                         "not rounding: compare the definitions before you accept them.")
        else:
            steps.append(f"Only small number differences: if they are acceptable, rerun with --atol {_nice_up(worst)} "
                         "(or put the tolerance for just these cases into COMPARE in your test script).")
    if not a.baseline_used and a.n_changed:
        steps.append("Rule out noise: record the OLD version a second time and add --baseline <file>; "
                     "non-deterministic code can look like a change.")
    if a.unstable_ids:
        steps.append(f"{len(a.unstable_ids)} case(s) are non-deterministic even without the update: "
                     "fix seeds / threads (e.g. cv2.setNumThreads(1), torch.manual_seed) or exclude them.")
    if a.suggested_n and a.suggested_n > a.n_cases:
        steps.append(f"Not enough cases for a clear verdict: about {a.suggested_n} are needed (now {a.n_cases}).")
    if a.speed is not None and a.speed.ci_low > 1.10:
        steps.append(f"Performance: the new version is {a.speed.ratio:.2f}x slower; check whether that matters.")
    if not a.n_changed and not sev_count:
        steps.append(f"Nothing changed in {a.n_cases} cases. If these cases cover your real usage, "
                     "the switch is safe for them.")
    return steps


def _nice_up(x: float) -> str:
    """Smallest 'round' tolerance that accepts x (integers stay integers)."""
    if x <= 0 or not math.isfinite(x):
        return "0"
    if abs(x - round(x)) < 1e-9:
        return f"{round(x):g}"
    exp = math.floor(math.log10(x)) - 1
    return f"{math.ceil(x / 10 ** exp) * 10 ** exp:.3g}"


def _quote(s: str | None) -> str:
    s = s or ""
    return f'"{s}"' if any(ch in s for ch in ' &|<>()') else s


# ----------------------------------------------------------------- rendering


def rules_lines(rules: list[dict]) -> list[str]:
    """How your comparison rules were used - accepted changes stay visible."""
    if not rules:
        return []
    src = sorted({r["source"] for r in rules if r.get("source")})
    L = [f"Your comparison rules ({', '.join(src)}):"]
    w = min(max(len(r["pattern"]) for r in rules), 24)
    for r in rules:
        if r["cases"] == 0:
            use = "matched NO case - check the pattern (typo?)"
        elif r["options"] == "skip":
            use = f"{r['cases']} case(s) SKIPPED (not compared)"
        else:
            use = f"{r['cases']} case(s)"
            if r["accepted"]:
                mx = f", max |diff| {r['accepted_max']:.3g}" if r.get("accepted_max") is not None else ""
                use += f", ACCEPTED {r['accepted']} change(s) that the default rules would report{mx}"
        L.append(f"  {r['pattern']:<{w}}  {r['options']}  -> {use}")
        if r.get("reason"):
            L.append(f"  {'':<{w}}  reason: {r['reason']}")
    return L


def review_to_text(rv: Review, a: AgreementResult, verdict_line: str) -> str:
    L = ["=" * 78, "REVIEW SUMMARY", "=" * 78]
    if rv.env:
        L.append("What was switched:")
        for c in rv.env:
            if c.kind == "same":
                continue
            tag = {"MAJOR": "MAJOR update", "minor": "minor update", "patch": "patch update",
                   "build": "different build", "added": "added", "removed": "removed"}.get(c.kind, "changed")
            L.append(f"  {c.what:<24} {c.old!s} -> {c.new!s}   [{tag}]")
            if c.link:
                L.append(f"  {'':<24} release notes: {c.link}")
        same = [c.what for c in rv.env if c.kind == "same"]
        if same:
            L.append(f"  unchanged: {', '.join(same)}")
    for n in rv.env_notes:
        L.append(f"  note: {n}")
    L += ["", verdict_line]
    if rv.findings:
        L.append(f"Inspect any case:  {rv.inspect_cmd}<case id>")
    if a.baseline_used:
        L.append(f"  (noise baseline used: {len(a.unstable_ids)} unstable case(s) left out of the verdict)")
    if rv.rules:
        L += [""] + rules_lines(rv.rules)
    if rv.findings:
        L += ["", "Findings (most important first):"]
        for f in rv.findings:
            count = f"{len(f.cases)} of {f.group_total}" if f.group_total else f"{len(f.cases)}"
            crash = "CRASH" in f.group.upper() or f.title.upper().startswith(("NEW CRASH", "CRASH"))
            where = "" if (crash or f.group == "(output)" or f.title.startswith(f.group)) else f"{f.group}: "
            plural = "s" if (f.group_total or len(f.cases)) != 1 else ""
            L.append(f"  [{f.severity:<9}] {where}{f.title}  ({count} case{plural})")
            if not f.group_total:  # name the affected cases
                names = ", ".join(f.cases[:4]) + (f", ... (+{len(f.cases) - 4})" if len(f.cases) > 4 else "")
                L.append(f"  {'':<11} cases: {names}")
            for o in f.observed:
                L.append(f"  {'':<11} {o}")
            if f.cause:
                L.append(f"  {'':<11} likely cause: {f.cause}")
                if f.cause_meaning:
                    import textwrap
                    for i, part in enumerate(textwrap.wrap(f.cause_meaning, 64)):
                        L.append(f"  {'':<11}   {'why: ' if i == 0 else '     '}{part}")
            for h in f.hints:
                L.append(f"  {'':<11} - {h}")
            extra = f' --baseline "{rv.baseline_path}"' if f.severity == "NOISE" and rv.baseline_path else ""
            L.append(f"  {'':<11} inspect: --case {_quote(f.example_case)}{extra}")
        L.append("")
        L.append("  Severity: " + "; ".join(f"{s} = {MEANING[s]}" for s in ORDER
                                           if any(f.severity == s for f in rv.findings)))
    if rv.next_steps:
        L += ["", "Next steps:"]
        L += [f"  {i}. {s}" for i, s in enumerate(rv.next_steps, 1)]
    L += ["=" * 78, ""]
    return "\n".join(L)


def _md(text: str) -> str:
    """Make text safe inside a Markdown table cell ('|' would start a new column)."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def review_to_markdown(rv: Review) -> str:
    icon = {"BREAKING": "🔴", "BEHAVIOUR": "🟠", "TYPE": "🟡", "PRECISION": "🔵", "ADDED": "🟢",
            "FIXED": "🟢", "NOISE": "⚪"}
    out = []
    changed = [c for c in rv.env if c.kind != "same"]
    if changed:
        out += ["**What was switched**", "", "| | old | new | |", "|---|---|---|---|"]
        out += [f"| {c.what} | {c.old} | {c.new} | {c.kind}{f' · [release notes]({c.link})' if c.link else ''} |"
                for c in changed]
        out.append("")
    out += [f"> {_md(n)}" for n in rv.env_notes]
    if rv.rules:
        out += ["", "**Your comparison rules**", "", "| Cases | Rule | Used on | Accepted changes | Reason |",
                "|---|---|---|---|---|"]
        for r in rv.rules:
            acc = (f"{r['accepted']} (max \\|diff\\| {r['accepted_max']:.3g})"
                   if r["accepted"] and r.get("accepted_max") is not None else str(r["accepted"]))
            used = "**no case - typo?**" if r["cases"] == 0 else str(r["cases"])
            out.append(f"| `{_md(r['pattern'])}` | {_md(r['options'])} | {used} | {acc} | {_md(r.get('reason') or '')} |")
    if rv.findings:
        out += ["", "**Findings**", "", "| | Severity | What | Cases |", "|---|---|---|---|"]
        for f in rv.findings:
            count = f"{len(f.cases)} of {f.group_total}" if f.group_total else str(len(f.cases))
            crash = "CRASH" in f.group.upper() or f.title.upper().startswith(("NEW CRASH", "CRASH"))
            where = "" if (crash or f.group == "(output)" or f.title.startswith(f.group)) else f"`{f.group}`: "
            cell = where + _md(f.title)
            if not f.group_total:
                cell += "<br>cases: " + ", ".join(f"`{c}`" for c in f.cases[:4]) + (
                    f" (+{len(f.cases) - 4})" if len(f.cases) > 4 else "")
            cell += "".join(f"<br>– {_md(h)}" for h in f.hints)
            out.append(f"| {icon[f.severity]} | {f.severity} | {cell} | {count} |")
    if rv.next_steps:
        out += ["", "**Next steps**", ""] + [f"{i}. {_md(s)}" for i, s in enumerate(rv.next_steps, 1)]
    return "\n".join(out)
