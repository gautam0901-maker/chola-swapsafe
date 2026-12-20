"""Example: compare two DIFFERENT packages that should do the same job - your own test cases + rules.

Question: "Can I replace Python's built-in `statistics` module with NumPy in my reporting code?"

One test script, the backend is chosen with an environment variable, so both recordings use
exactly the same test cases (same case ids):

    # PowerShell:  $env:SWAPSAFE_BACKEND="stdlib"   (bash: SWAPSAFE_BACKEND=stdlib swapsafe ...)
    SWAPSAFE_BACKEND=stdlib swapsafe record examples/two_packages/harness.py -o stats_stdlib.jsonl
    SWAPSAFE_BACKEND=numpy  swapsafe record examples/two_packages/harness.py -o stats_numpy.jsonl
    swapsafe diff stats_stdlib.jsonl stats_numpy.jsonl --max-change-rate 0.01

The same pattern works for any pair: OpenCV vs Pillow resize, onnxruntime vs TFLite, two models,
two tokenizers, your old function vs its rewrite. (Two separate scripts also work, as long as
they use the same case ids.)

COMPARE below holds YOUR rules: what counts as "the same" for these cases. `swapsafe record`
saves the rules with the recording, so `swapsafe diff` applies them automatically, and the
report shows every change a rule accepted.
"""

import os
import random
import statistics
import time

BACKEND = os.environ.get("SWAPSAFE_BACKEND", "stdlib")
PACKAGES = ["numpy"]

COMPARE = {
    # floating-point sums in a different order: tiny differences are fine
    "*": {"rtol": 1e-9, "atol": 1e-9, "ignore": ["elapsed_ms"],
          "reason": "different summation order; timing is not a result"},
    # the mode of data with several equally common values: either answer is acceptable
    "mode/*": {"unordered": ["modes"], "reason": "order of tied modes does not matter"},
}


def cases():
    rng = random.Random(7)
    data = {
        "small_ints": [rng.randint(0, 9) for _ in range(15)],
        "floats": [rng.gauss(50, 12) for _ in range(200)],
        "skewed": [rng.expovariate(0.2) for _ in range(120)],
        "two_values": [3.0, 3.0, 7.0, 7.0],
    }
    for stat in ("mean", "median", "stdev", "quartiles", "mode"):
        for name, values in data.items():
            yield f"{stat}/{name}", {"stat": stat, "values": values}


def _stdlib(stat, v):
    if stat == "mean":
        return statistics.fmean(v)
    if stat == "median":
        return statistics.median(v)
    if stat == "stdev":
        return statistics.stdev(v)  # sample standard deviation (divides by n - 1)
    if stat == "quartiles":
        return statistics.quantiles(v, n=4)  # default method 'exclusive'
    return {"modes": sorted(statistics.multimode(v))}


def _numpy(stat, v):
    import numpy as np
    a = np.asarray(v, dtype=float)
    if stat == "mean":
        return float(a.mean())
    if stat == "median":
        return float(np.median(a))
    if stat == "stdev":
        return float(a.std())  # NumPy default ddof=0: population standard deviation
    if stat == "quartiles":
        return [float(q) for q in np.percentile(a, [25, 50, 75])]  # default method 'linear'
    vals, counts = np.unique(a, return_counts=True)
    return {"modes": [float(x) for x in vals[counts == counts.max()]][::-1]}


def run(x):
    t = time.perf_counter()
    fn = _numpy if BACKEND == "numpy" else _stdlib
    value = fn(x["stat"], x["values"])
    if isinstance(value, dict):
        return {**value, "elapsed_ms": (time.perf_counter() - t) * 1000}
    return value
