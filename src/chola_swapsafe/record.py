"""``swapsafe record``: run a test script (a "harness") and save every output.

A harness is a small Python file with two functions:

    def cases():          # the inputs: yield (case_id, input) pairs, or return a dict
        ...
    def run(x):           # call the thing you test (model, package function, tool)
        ...               # and return its output

Optional: ``setup()`` (called once before the first case),
``PACKAGES = ["onnxruntime", ...]`` (their versions are saved with the results) and
``info()`` (anything else worth saving, e.g. library build details, goes to .meta.json).

Run it once in the OLD environment and once in the NEW one:

    swapsafe record harness.py -o old.jsonl      # e.g. with onnxruntime 1.20
    swapsafe record harness.py -o new.jsonl      # e.g. with onnxruntime 1.21
    swapsafe diff old.jsonl new.jsonl --max-change-rate 0.01

Every row stores the output, or the crash (exception type and message), and the
time the call took. Environment details go to ``<output>.meta.json``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import statistics
import sys
import time
import traceback
import warnings
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

from .serialize import to_jsonable


class HarnessError(ValueError):
    pass


def load_harness(path: str | Path) -> ModuleType:
    path = Path(path).resolve()
    if not path.exists():
        raise HarnessError(f"harness not found: {path}")
    spec = importlib.util.spec_from_file_location(f"swapsafe_harness_{abs(hash(path))}", path)
    if spec is None or spec.loader is None:
        raise HarnessError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise HarnessError(f"error while importing {path.name}: {type(e).__name__}: {e}") from e
    for name in ("cases", "run"):
        if not callable(getattr(mod, name, None)):
            raise HarnessError(f"{path.name} must define a function '{name}()'")
    if getattr(mod, "COMPARE", None) is not None:  # check the rules before running anything
        from .rules import parse_rules
        try:
            parse_rules(mod.COMPARE, f"{path.name} COMPARE")
        except ValueError as e:
            raise HarnessError(str(e)) from e
    return mod


def _iter_cases(obj: Any) -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        yield from ((str(k), v) for k, v in obj.items())
        return
    for i, item in enumerate(obj):
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise HarnessError(f"cases() item {i} must be a (case_id, input) pair")
        yield str(item[0]), item[1]


def environment(packages: list[str]) -> dict[str, Any]:
    from . import __version__

    versions, urls = {}, {}
    for p in packages:
        try:
            dist = importlib.metadata.distribution(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
            continue
        versions[p] = dist.version
        links = {}
        for entry in dist.metadata.get_all("Project-URL") or []:  # "Changelog, https://..."
            label, _, url = entry.partition(",")
            if url.strip():
                links[label.strip()] = url.strip()
        if dist.metadata.get("Home-page"):
            links.setdefault("Homepage", dist.metadata["Home-page"])
        if links:
            urls[p] = links
    return {
        "swapsafe": __version__,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
        "package_urls": urls,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def record(
    harness: str | Path,
    out: str | Path,
    *,
    repeat: int = 1,
    warmup: int = 1,
    progress: bool = False,
) -> dict[str, Any]:
    """Run every case, write JSONL rows + a .meta.json file. Returns a small summary."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    mod = load_harness(harness)
    if callable(getattr(mod, "setup", None)):
        try:
            mod.setup()
        except Exception as e:
            raise HarnessError(f"setup() in {Path(harness).name} failed: {type(e).__name__}: {e}") from e
    run = mod.run
    try:
        cases = list(_iter_cases(mod.cases()))
    except HarnessError:
        raise
    except Exception as e:
        raise HarnessError(f"cases() in {Path(harness).name} failed: {type(e).__name__}: {e}") from e
    if not cases:
        raise HarnessError("cases() returned no cases")
    ids = [c for c, _ in cases]
    if len(set(ids)) != len(ids):
        raise HarnessError("cases() returned duplicate case ids")

    # warm-up (first calls are often slow: model loading, JIT, caches) - not recorded
    for _ in range(warmup):
        try:
            run(cases[0][1])
        except Exception:  # noqa: BLE001, S110 - a crash here is recorded properly below
            pass

    out = Path(out)
    n_err = 0
    t_start = last_print = time.perf_counter()
    with out.open("w", encoding="utf-8") as f:
        for i, (cid, x) in enumerate(cases):
            times, output, error, caught = [], None, None, []
            for rep in range(repeat):
                t0 = time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as wlist:
                        warnings.simplefilter("always")
                        output = run(x)
                    if rep == 0:
                        caught = wlist
                    error = None
                except Exception as e:  # noqa: BLE001 - the crash IS a result worth recording
                    error = {
                        "type": type(e).__name__,
                        "message": str(e)[:300],
                        "where": traceback.extract_tb(e.__traceback__)[-1].name
                        if e.__traceback__ else None,
                    }
                    output = None
                times.append((time.perf_counter() - t0) * 1000)
            n_err += error is not None
            seen, warns = set(), []
            for wm in caught:  # warnings are results too: they often announce coming changes
                text = next((ln.strip() for ln in str(wm.message).splitlines() if ln.strip()), "")
                key = (wm.category.__name__, text[:200])
                if key not in seen:
                    seen.add(key)
                    warns.append({"category": key[0], "message": key[1]})
            row = {
                "case_id": cid,
                "output": to_jsonable(output),
                "error": error,
                "time_ms": round(statistics.median(times), 4),
            }
            if warns:
                row["warnings"] = warns[:10]
            f.write(json.dumps(row) + "\n")
            if progress and time.perf_counter() - last_print > 5:  # only for slow runs
                last_print = time.perf_counter()
                print(f"  {i + 1}/{len(cases)} cases", file=sys.stderr)

    extra_info = None
    if callable(getattr(mod, "info", None)):  # optional: e.g. library build details
        try:
            extra_info = to_jsonable(mod.info())
        except Exception as e:  # noqa: BLE001 - info is optional, never fail the recording
            extra_info = {"error": f"{type(e).__name__}: {e}"}

    meta = {
        "harness": str(Path(harness)),
        "harness_sha256": hashlib.sha256(Path(harness).read_bytes()).hexdigest(),
        "cases": len(cases),
        "errors": n_err,
        "repeat": repeat,
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "environment": environment(list(getattr(mod, "PACKAGES", []) or [])),
    }
    if extra_info is not None:
        meta["info"] = extra_info
    if getattr(mod, "COMPARE", None) is not None:  # your comparison rules travel with the recording
        from .rules import rules_to_jsonable
        meta["compare_rules"] = rules_to_jsonable(mod.COMPARE)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
