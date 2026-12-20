"""Load per-case results from CSV, JSONL or JSON.

Expected fields per row (common aliases are accepted):
  case_id  (id, case, test_id, input_id, question_id)
  score    (passed, pass, correct, success, value, accuracy)  -> number or true/false
  run      (optional: repeat, trial, seed, sample)              -> integer
  slice    (optional: category, group, tag)

Importers for promptfoo / DeepEval / Inspect / lm-eval-harness come later and
will convert into the same Record list.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .agreement import OutputRecord
from .align import Record

CASE_KEYS = ["case_id", "id", "case", "test_id", "input_id", "question_id"]
SCORE_KEYS = ["score", "passed", "pass", "correct", "success", "value", "accuracy"]
RUN_KEYS = ["run", "repeat", "trial", "seed", "sample"]
SLICE_KEYS = ["slice", "category", "group", "tag"]

_TRUE = {"true", "pass", "passed", "yes", "y", "correct", "ok"}
_FALSE = {"false", "fail", "failed", "no", "n", "incorrect", "wrong"}


class InputError(ValueError):
    pass


def _pick(row: dict[str, Any], keys: list[str], wanted: str | None) -> tuple[str | None, Any]:
    if wanted:
        return (wanted, row[wanted]) if wanted in row else (None, None)
    lower = {k.lower(): k for k in row}
    for k in keys:
        if k in lower:
            return lower[k], row[lower[k]]
    return None, None


def _to_score(v: Any, where: str) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower()
    if s in _TRUE:
        return 1.0
    if s in _FALSE:
        return 0.0
    try:
        return float(s)
    except ValueError as e:
        raise InputError(f"{where}: cannot read score value {v!r}") from e


def _rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    suf = path.suffix.lower()
    if suf == ".csv":
        return list(csv.DictReader(text.splitlines()))
    if suf in (".jsonl", ".ndjson"):
        out = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise InputError(f"{path}:{i}: invalid JSON ({e.msg})") from e
        return out
    if suf == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("results"), list):
            data = data["results"]
        if not isinstance(data, list):
            raise InputError(f"{path}: expected a JSON list of rows")
        return data
    raise InputError(f"{path}: unsupported file type '{suf}' (use .csv, .jsonl or .json)")


def load_records(
    path: str | Path, *, score_field: str | None = None, case_field: str | None = None
) -> list[Record]:
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    records = []
    for i, row in enumerate(_rows(path), 1):
        where = f"{path.name} row {i}"
        if not isinstance(row, dict):
            raise InputError(f"{where}: expected an object/row")
        _, cid = _pick(row, CASE_KEYS, case_field)
        if cid is None or str(cid) == "":
            raise InputError(f"{where}: no case id (expected one of {CASE_KEYS})")
        _, sc = _pick(row, SCORE_KEYS, score_field)
        if sc is None or str(sc) == "":
            raise InputError(f"{where}: no score (expected one of {SCORE_KEYS})")
        _, run = _pick(row, RUN_KEYS, None)
        _, sl = _pick(row, SLICE_KEYS, None)
        try:
            run_i = int(run) if run not in (None, "") else 0
        except (TypeError, ValueError) as e:
            raise InputError(f"{where}: run must be an integer, got {run!r}") from e
        records.append(
            Record(
                case_id=str(cid),
                score=_to_score(sc, where),
                run=run_i,
                slice=None if sl in (None, "") else str(sl),
            )
        )
    if not records:
        raise InputError(f"{path}: no rows found")
    return records


OUTPUT_KEYS = [
    "output", "prediction", "pred", "predicted", "logits", "probs", "probabilities",
    "embedding", "vector", "response", "answer", "label", "value",
]
TARGET_KEYS = ["target", "ground_truth", "expected", "gold", "reference", "y_true"]


def _csv_cell(v: Any) -> Any:
    """CSV cells are text; read JSON-looking cells ([1,2], 3, true) as values."""
    if not isinstance(v, str):
        return v
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


def load_outputs(
    path: str | Path,
    *,
    output_field: str | None = None,
    case_field: str | None = None,
    target_field: str | None = None,
) -> list[OutputRecord]:
    """Load raw outputs (labels, text, numbers or number lists) per case."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    is_csv = path.suffix.lower() == ".csv"
    out = []
    for i, row in enumerate(_rows(path), 1):
        where = f"{path.name} row {i}"
        if not isinstance(row, dict):
            raise InputError(f"{where}: expected an object/row")
        _, cid = _pick(row, CASE_KEYS, case_field)
        if cid is None or str(cid) == "":
            raise InputError(f"{where}: no case id (expected one of {CASE_KEYS})")
        key, val = _pick(row, OUTPUT_KEYS, output_field)
        if key is None:
            raise InputError(f"{where}: no output (expected one of {OUTPUT_KEYS})")
        _, tgt = _pick(row, TARGET_KEYS, target_field)
        err = row.get("error")
        tms = row.get("time_ms")
        if is_csv:
            val, tgt = _csv_cell(val), (None if tgt in (None, "") else _csv_cell(tgt))
            err = None if err in (None, "") else _csv_cell(err)
            tms = None if tms in (None, "") else _csv_cell(tms)
        try:
            tms = None if tms is None else float(tms)
        except (TypeError, ValueError) as e:
            raise InputError(f"{where}: time_ms must be a number, got {tms!r}") from e
        wns = row.get("warnings")
        if is_csv:
            wns = None if wns in (None, "") else _csv_cell(wns)
        out.append(OutputRecord(case_id=str(cid), value=val, target=tgt, error=err or None,
                                time_ms=tms, warnings=wns or None))
    if not out:
        raise InputError(f"{path}: no rows found")
    return out


def load_meta(results_path: str | Path) -> dict[str, Any] | None:
    """The .meta.json written by `swapsafe record` next to a results file, if it exists."""
    p = Path(str(results_path) + ".meta.json")
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
