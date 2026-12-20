"""Tests for v0.2.1: record, structured diff, crashes, warnings, speed, init, pooled, check."""

import json
import math
import textwrap

import numpy as np
import pytest

from chola_swapsafe.agreement import OutputRecord, compare_outputs, speed_change
from chola_swapsafe.align import Record, align
from chola_swapsafe.check import ConfigError, overall, run_checks
from chola_swapsafe.cli import main
from chola_swapsafe.compare import compare
from chola_swapsafe.decision import Verdict
from chola_swapsafe.init import detect_kind, render, write_harness
from chola_swapsafe.io import load_outputs
from chola_swapsafe.record import HarnessError, record
from chola_swapsafe.serialize import to_jsonable
from chola_swapsafe.stats_continuous import paired_pooled
from chola_swapsafe.structdiff import Tally, diff_values, generic, summarize

# ------------------------------------------------------------------ serialize


def test_to_jsonable_keeps_array_dtype_and_shape():
    out = to_jsonable({"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.int64(3), "c": (1, 2)})
    assert out["a"] == {"__ndarray__": [[0, 1, 2], [3, 4, 5]], "dtype": "float32", "shape": [2, 3]}
    assert out["b"] == 3 and out["c"] == [1, 2]
    json.dumps(out)


def test_to_jsonable_objects_and_bytes():
    class Thing:
        pass

    out = to_jsonable({"t": Thing(), "raw": b"abc", "s": {3, 1}})
    assert out["t"]["__class__"] == "Thing"
    assert out["raw"]["len"] == 3 and out["s"] == [1, 3]


# ------------------------------------------------------------------ structdiff


def kinds(a, b, **kw):
    return sorted((d.path, d.kind) for d in diff_values(a, b, **kw))


def test_structdiff_detects_every_kind():
    old = {"x": 1.0, "name": "a", "items": [1, 2], "gone": 1,
           "arr": {"__ndarray__": [1.0, 2.0], "dtype": "float32", "shape": [2]}}
    new = {"x": 1.5, "name": "a", "items": [1, 2, 3], "extra": True,
           "arr": {"__ndarray__": [1.0, 2.0], "dtype": "float16", "shape": [2]}}
    assert kinds(old, new) == [("arr", "dtype"), ("extra", "added"), ("gone", "removed"),
                               ("items", "length"), ("x", "value")]


def test_structdiff_tolerance_nan_and_types():
    assert kinds({"v": 1.0}, {"v": 1.0 + 1e-9}) == []
    assert kinds({"v": float("nan")}, {"v": float("nan")}) == []
    assert kinds({"v": float("nan")}, {"v": 1.0}) == [("v", "value")]
    assert kinds({"v": 1}, {"v": "1"}) == [("v", "type")]
    assert kinds({"v": 1}, {"v": 1.0}) == []  # int vs float is not a type change
    assert kinds("a  b", "a b") == [("", "value")]
    assert kinds("a  b", "a b", normalize_text=True) == []


def test_structdiff_shape_change_and_generic_paths():
    a = {"__ndarray__": [[1, 2]], "dtype": "int64", "shape": [1, 2]}
    b = {"__ndarray__": [[1], [2]], "dtype": "int64", "shape": [2, 1]}
    assert kinds(a, b) == [("", "shape")]
    assert generic("boxes[12].score") == "boxes[*].score"


def test_summarize_counts_cases_and_elements():
    old = [{"boxes": [{"s": 0.9}, {"s": 0.5}]}, {"boxes": [{"s": 0.7}]}]
    new = [{"boxes": [{"s": 0.9}, {"s": 0.6}]}, {"boxes": [{"s": 0.7}, {"s": 0.2}]}]
    tally = Tally()
    per_case = [diff_values(a, b, tally=tally) for a, b in zip(old, new)]
    s = {(p.path, p.kind): p for p in summarize(per_case, 2, tally)}
    assert s[("boxes[*].s", "value")].cases == 1
    assert s[("boxes[*].s", "value")].elements_compared == 3
    assert s[("boxes", "length")].longer == 1


# ------------------------------------------------------------------ crashes / speed


def test_crashes_are_tracked_and_counted_as_changes():
    err = {"type": "ValueError", "message": "bad"}
    old = [OutputRecord("a", 1), OutputRecord("b", None, error=err), OutputRecord("c", None, error=err),
           OutputRecord("d", 1)]
    new = [OutputRecord("a", None, error=err), OutputRecord("b", 2), OutputRecord("c", None, error=err),
           OutputRecord("d", 1)]
    r = compare_outputs(old, new, 0.5)
    assert [c.case_id for c in r.new_crashes] == ["a"]
    assert [c.case_id for c in r.fixed_crashes] == ["b"]
    assert r.both_crash == 1 and r.n_changed == 2


def test_crash_counts_as_wrong_for_accuracy():
    err = {"type": "RuntimeError", "message": "x"}
    old = [OutputRecord(f"c{i}", 1, target=1) for i in range(100)]
    new = [OutputRecord(f"c{i}", None, target=1, error=err) if i < 10 else OutputRecord(f"c{i}", 1, target=1)
           for i in range(100)]
    r = compare_outputs(old, new, 0.5, accuracy_margin=0.02)
    assert r.accuracy.stats.broke == 10


def test_speed_change_detects_slowdown():
    rng = np.random.default_rng(0)
    old = rng.uniform(5, 10, 200)
    new = old * 1.5 * rng.uniform(0.95, 1.05, 200)
    sp = speed_change(list(old), list(new), max_slowdown=1.2)
    assert 1.45 < sp.ratio < 1.55 and sp.verdict is Verdict.WORSE
    sp2 = speed_change(list(old), list(old * 1.01), max_slowdown=1.2)
    assert sp2.verdict is Verdict.SAFE
    assert speed_change([1.0], [2.0]) is None


def test_auto_mode_picks_structured_for_dicts():
    old = [OutputRecord(f"c{i}", {"a": i}) for i in range(10)]
    assert compare_outputs(old, old, 0.5).mode == "structured"


def test_warnings_summary_and_prediction(tmp_path):
    old = [OutputRecord("a", 1, warnings=[{"category": "FutureWarning", "message": "will change"}]),
           OutputRecord("b", 1)]
    new = [OutputRecord("a", 2), OutputRecord("b", 1)]
    r = compare_outputs(old, new, 0.5)
    assert r.warning_summary[0]["old"] == 1 and r.changed_with_old_warning == 1


# ------------------------------------------------------------------ record


def _harness(tmp_path, body):
    p = tmp_path / "h.py"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def test_record_outputs_crashes_warnings_and_meta(tmp_path):
    h = _harness(tmp_path, """
        import warnings
        import numpy as np
        PACKAGES = ["numpy"]
        def cases():
            return {"ok": 2, "crash": -1, "warn": 3}
        def run(x):
            if x < 0:
                raise ValueError("negative input")
            if x == 3:
                warnings.warn("old API", DeprecationWarning)
            return {"sq": np.array([x * x], dtype=np.float32)}
    """)
    meta = record(h, tmp_path / "out.jsonl", repeat=2)
    rows = {r["case_id"]: r for r in map(json.loads, (tmp_path / "out.jsonl").read_text().splitlines())}
    assert rows["ok"]["output"]["sq"]["dtype"] == "float32"
    assert rows["crash"]["error"]["type"] == "ValueError" and rows["crash"]["output"] is None
    assert rows["warn"]["warnings"][0]["category"] == "DeprecationWarning"
    assert meta["errors"] == 1 and meta["environment"]["packages"]["numpy"] == np.__version__
    recs = load_outputs(tmp_path / "out.jsonl")
    assert {r.case_id: r.error is not None for r in recs} == {"ok": False, "crash": True, "warn": False}


def test_record_rejects_bad_harness(tmp_path):
    with pytest.raises(HarnessError):
        record(_harness(tmp_path, "def run(x): return x\n"), tmp_path / "o.jsonl")
    with pytest.raises(HarnessError):
        record(_harness(tmp_path, "def cases(): return [1, 2]\ndef run(x): return x\n"), tmp_path / "o.jsonl")
    with pytest.raises(HarnessError):
        record(_harness(tmp_path, "def setup(): raise OSError('no model')\n"
                                  "def cases(): return {'a': 1}\ndef run(x): return x\n"), tmp_path / "o.jsonl")


def test_record_then_diff_end_to_end(tmp_path, capsys):
    h_old = _harness(tmp_path, "def cases(): return {f'c{i}': i for i in range(300)}\n"
                               "def run(x): return {'v': x * 2, 'label': 'even' if x % 2 == 0 else 'odd'}\n")
    record(h_old, tmp_path / "old.jsonl")
    h_new = tmp_path / "h2.py"
    h_new.write_text("def cases(): return {f'c{i}': i for i in range(300)}\n"
                     "def run(x):\n"
                     "    if x == 7: raise KeyError('seven')\n"
                     "    return {'v': x * 2, 'label': 'even' if x % 2 == 0 else 'odd', 'new_field': 1}\n")
    record(h_new, tmp_path / "new.jsonl")
    code = main(["diff", str(tmp_path / "old.jsonl"), str(tmp_path / "new.jsonl"), "--max-change-rate", "0.05"])
    out = capsys.readouterr().out
    assert code == 1
    assert "NEW field (extra result)" in out and "NEW CRASH KeyError" in out


# ------------------------------------------------------------------ init


def test_detect_kind():
    assert detect_kind("model.onnx") == "onnx"
    assert detect_kind("numpy.linalg:norm") == "function"
    assert detect_kind("mytool --in {input}") == "cli"
    with pytest.raises(ValueError):
        detect_kind("model.pt")


@pytest.mark.parametrize("target", ["m.onnx", "numpy:sort", "echo {input}"])
def test_rendered_harness_is_valid_python(target):
    _, text = render(target)
    compile(text, "harness.py", "exec")
    assert "def cases()" in text and "def run(" in text


def test_function_and_cli_harness_run(tmp_path):
    write_harness("numpy:sort", tmp_path / "f.py")
    meta = record(tmp_path / "f.py", tmp_path / "f.jsonl")
    assert meta["cases"] == 200 and meta["errors"] == 0
    write_harness("python -c \"import sys; print(sys.argv[1])\" {input}", tmp_path / "c.py")
    meta = record(tmp_path / "c.py", tmp_path / "c.jsonl")
    assert meta["errors"] == 0
    with pytest.raises(ValueError):
        write_harness("numpy:sort", tmp_path / "f.py")  # exists, no force


# ------------------------------------------------------------------ pooled


def test_pooled_equals_ratio_of_sums():
    rng = np.random.default_rng(1)
    counts = rng.integers(1, 20, 400)
    old = [rng.binomial(1, 0.7, c) for c in counts]
    new = [np.where(rng.random(c) < 0.03, 1 - o, o) for o, c in zip(old, counts)]
    data = align([Record(f"i{k}", float(v), run=j) for k, o in enumerate(old) for j, v in enumerate(o)],
                 [Record(f"i{k}", float(v), run=j) for k, w in enumerate(new) for j, v in enumerate(w)])
    r = compare(data, 0.02, aggregate="pooled")
    total = counts.sum()
    assert r.kind == "pooled" and r.is_rate
    assert r.stats.mean_old == pytest.approx(sum(o.sum() for o in old) / total)
    assert r.stats.diff == pytest.approx((sum(w.sum() for w in new) - sum(o.sum() for o in old)) / total)


def test_pooled_interval_coverage():
    rng = np.random.default_rng(5)
    true, hits = 0.03, 0
    sims = 200
    for _ in range(sims):
        counts = rng.integers(1, 15, 150)
        p_case = np.clip(rng.normal(0.6, 0.15, 150), 0.05, 0.95)  # clustered: cases differ
        so = np.array([rng.binomial(c, p) for c, p in zip(counts, p_case)])
        sn = np.array([rng.binomial(c, min(p + true, 1)) for c, p in zip(counts, p_case)])
        r = paired_pooled(so, sn, counts, counts, n_resamples=1000, seed=None)
        # the true pooled difference differs slightly from `true` because of clipping at 1
        truth = (np.minimum(p_case + true, 1) * counts).sum() / counts.sum() - (p_case * counts).sum() / counts.sum()
        hits += r.ci_low <= truth <= r.ci_high
    assert hits / sims >= 0.90  # 200 sims: nominal 0.95 minus simulation noise


def test_lower_is_better_report_shows_plain_units(tmp_path, capsys):
    (tmp_path / "o.jsonl").write_text("\n".join(json.dumps({"case_id": f"c{i}", "score": 2}) for i in range(200)))
    (tmp_path / "n.jsonl").write_text("\n".join(json.dumps({"case_id": f"c{i}", "score": 2 + (i % 3)})
                                                for i in range(200)))
    main(["compare", str(tmp_path / "o.jsonl"), str(tmp_path / "n.jsonl"), "--margin", "0.25", "--lower-is-better"])
    out = capsys.readouterr().out
    assert "Old / New mean : 2 / 2.995" in out and "(new - old; lower is better)" in out


# ------------------------------------------------------------------ check


def _write_scores(path, values):
    path.write_text("\n".join(json.dumps({"case_id": f"c{i}", "score": v}) for i, v in enumerate(values)))


def test_check_all_must_pass_and_vars(tmp_path, capsys):
    _write_scores(tmp_path / "acc_old.jsonl", [1] * 500)
    _write_scores(tmp_path / "acc_good.jsonl", [1] * 500)
    _write_scores(tmp_path / "fp_old.jsonl", [2] * 500)
    _write_scores(tmp_path / "fp_good.jsonl", [2] * 500)
    _write_scores(tmp_path / "fp_bad.jsonl", [5] * 500)
    (tmp_path / "s.toml").write_text(textwrap.dedent("""
        [vars]
        v = "good"
        [[check]]
        name = "accuracy"
        old = "acc_old.jsonl"
        new = "acc_good.jsonl"
        margin = 0.02
        [[check]]
        name = "false positives"
        old = "fp_old.jsonl"
        new = "fp_{v}.jsonl"
        margin = 0.25
        lower_is_better = true
    """))
    assert overall(run_checks(tmp_path / "s.toml")) is Verdict.SAFE
    assert overall(run_checks(tmp_path / "s.toml", {"v": "bad"})) is Verdict.WORSE
    assert main(["check", str(tmp_path / "s.toml"), "--var", "v=bad"]) == 1
    assert "DO NOT SWITCH" in capsys.readouterr().out


def test_check_config_errors(tmp_path):
    (tmp_path / "a.toml").write_text('[[check]]\nold = "x"\nnew = "{nope}"\nmargin = 0.1\n')
    with pytest.raises(ConfigError):
        run_checks(tmp_path / "a.toml")
    (tmp_path / "b.toml").write_text('[[check]]\nold = "x"\nnew = "y"\nmargn = 0.1\n')
    with pytest.raises(ConfigError):
        run_checks(tmp_path / "b.toml")
    (tmp_path / "c.toml").write_text("title = 'nothing'\n")
    with pytest.raises(ConfigError):
        run_checks(tmp_path / "c.toml")
    assert math.isfinite(1.0)


# ------------------------------------------------------------------ groups / arrays / info


def test_groups_by_case_prefix_and_identical_note(capsys, tmp_path):
    old = [OutputRecord(f"{op}/img{i}", i) for op in ("resize", "warp", "blur") for i in range(5)]
    new = [OutputRecord(r.case_id, r.value + (1 if r.case_id.startswith("warp") else 0)) for r in old]
    r = compare_outputs(old, new, 0.5)
    assert r.groups[0] == {"group": "warp", "cases": 5, "changed": 5, "unstable": 0}
    assert {g["group"]: g["changed"] for g in r.groups} == {"warp": 5, "blur": 0, "resize": 0}
    same = compare_outputs(old, old, 0.5)
    from chola_swapsafe.report import agreement_to_text
    assert "(all outputs identical)" in agreement_to_text(same)


def test_whole_array_outputs_report_element_counts():
    a = [OutputRecord(f"c{i}", to_jsonable(np.zeros((4, 4), np.uint8))) for i in range(3)]
    b = [OutputRecord("c0", to_jsonable(np.ones((4, 4), np.uint8) * 3))] + a[1:]
    r = compare_outputs(a, b, 0.5, atol=1)
    pc = r.path_changes[0]
    assert pc.is_array and pc.elements_changed == 16 and pc.elements_compared == 48
    assert "16 of 48 values" in pc.describe()


def test_record_saves_info(tmp_path):
    h = _harness(tmp_path, "def info(): return {'build': 'x'}\n"
                           "def cases(): return {'a': 1}\ndef run(x): return x\n")
    meta = record(h, tmp_path / "o.jsonl")
    assert meta["info"] == {"build": "x"}
