"""Turn any Python output (numpy arrays, tensors, dicts, objects...) into JSON-safe data.

Arrays keep their shape and dtype so that a change of shape or dtype between two
versions shows up in the report:  {"__ndarray__": [...], "dtype": "float32", "shape": [2, 3]}
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any

import numpy as np

MAX_ARRAY_ELEMENTS = 1_000_000


def to_jsonable(obj: Any, _depth: int = 0) -> Any:
    if _depth > 50:
        return {"__repr__": "<nested too deep>"}
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj  # NaN / inf are kept (Python's json reads them back)
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):  # torch tensor
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "OUSV":  # object / string arrays: plain nested lists
            return [to_jsonable(x, _depth + 1) for x in obj.tolist()]
        if obj.size > MAX_ARRAY_ELEMENTS:
            a = obj.astype(float, copy=False)
            return {
                "__ndarray_summary__": {
                    "mean": float(np.nanmean(a)), "std": float(np.nanstd(a)),
                    "min": float(np.nanmin(a)), "max": float(np.nanmax(a)),
                    "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest(),
                },
                "dtype": str(obj.dtype),
                "shape": list(obj.shape),
            }
        return {"__ndarray__": obj.tolist(), "dtype": str(obj.dtype), "shape": list(obj.shape)}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_jsonable(x, _depth + 1) for x in sorted(obj, key=repr)]
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes__": hashlib.sha256(bytes(obj)).hexdigest(), "len": len(obj)}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {"__class__": type(obj).__name__,
                **to_jsonable(dataclasses.asdict(obj), _depth + 1)}
    if hasattr(obj, "_asdict"):  # namedtuple
        return to_jsonable(obj._asdict(), _depth + 1)
    if hasattr(obj, "tolist"):
        return to_jsonable(obj.tolist(), _depth + 1)
    return {"__class__": type(obj).__name__, "__repr__": repr(obj)[:500]}


def is_array(x: Any) -> bool:
    return isinstance(x, dict) and ("__ndarray__" in x or "__ndarray_summary__" in x)


def finite_or_none(x: float) -> float | None:
    return x if math.isfinite(x) else None
