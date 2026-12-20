"""Per-case comparison rules (COMPARE in the test script / --rules file)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chola_swapsafe.agreement import OutputRecord, compare_outputs
from chola_swapsafe.cli import main
from chola_swapsafe.rules import load_rules_file, parse_rules
from chola_swapsafe.show import show_case
from chola_swapsafe.structdiff import diff_values

EX = Path(__file__).resolve().parents[1] / "examples" / "two_packages"


def R(cid, v):
    return OutputRecord(cid, v)


def test_parse_errors_are_helpful():
    with pytest.raises(ValueError, match="did you mean 'atol'"):
        parse_rules({"a/*": {"atoll": 1}})
    with pytest.raises(ValueError, match="must be a number"):
        parse_rules({"a/*": {"atol": "4"}})
    with pytest.raises(ValueError, match="atol / rtol only"):
        parse_rules({"a/*": {"fields": {"x": {"ignore": 1}}}})
    with pytest.raises(ValueError, match="must be a dict"):
        parse_rules(["atol", 4])


def test_case_patterns_and_merge_order():
    rules = parse_rules({"*": {"atol": 1}, "warp_*": {"atol": 4}})
    cr = rules.for_case("warp_affine/img0", 1e-4, 1e-5, False)
    assert cr.atol == 4 and [r.pattern for r in cr.rules] == ["*", "warp_*"]
    assert rules.for_case("resize/img0", 1e-4, 1e-5, False).atol == 1
    assert parse_rules({"x/*": {}}).for_case("y/1", 1e-4, 1e-5, False) is None


def test_field_rules_ignore_and_unordered():
    rules = parse_rules({"*": {"ignore": ["meta.time", "*.debug"], "unordered": ["tags"],
                               "fields": {"boxes[*][*]": {"atol": 2}}}})
    cr = rules.for_case("c", 1e-4, 1e-5, False)
    a = {"meta": {"time": 1, "ok": True}, "tags": ["b", "a"], "boxes": [[10, 20]], "x": {"debug": 1}}
    b = {"meta": {"time": 9, "ok": True}, "tags": ["a", "b"], "boxes": [[11.5, 20]], "x": {"debug": 2}}
    assert diff_values(a, b, rule=cr) == []
    assert len(diff_values(a, b)) >= 4
    b2 = dict(b, boxes=[[13, 20]])
    assert [d.path for d in diff_values(a, b2, rule=cr)] == ["boxes[0][0]"]


def test_unordered_array_rows():
    rows = {"__ndarray__": [[3, 4], [1, 2]], "shape": [2, 2], "dtype": "float32"}
    rows2 = {"__ndarray__": [[1, 2], [3, 4]], "shape": [2, 2], "dtype": "float32"}
    cr = parse_rules({"*": {"unordered": ["centers"]}}).for_case("k", 1e-4, 1e-5, False)
    assert diff_values({"centers": rows}, {"centers": rows2}, rule=cr) == []


def test_skip_and_accepted_are_reported():
    old = [R("warp/0", 100.0), R("warp/1", 50.0), R("legacy/0", 1), R("other/0", 1.0)]
    new = [R("warp/0", 103.0), R("warp/1", 50.0), R("legacy/0", 2), R("other/0", 1.0)]
    rules = parse_rules({"warp/*": {"atol": 4, "reason": "ok"}, "legacy/*": {"skip": True},
                         "nothere/*": {"atol": 1}})
    res = compare_outputs(old, new, 0.5, rules=rules)
    assert res.n_changed == 0 and res.n_cases == 3
    assert res.skipped_ids == ["legacy/0"] and res.accepted_by_rules == ["warp/0"]
    st = {r["pattern"]: r for r in res.rules_used}
    assert st["warp/*"]["accepted"] == 1 and st["warp/*"]["accepted_max"] == 3
    assert st["legacy/*"]["cases"] == 1 and st["nothere/*"]["cases"] == 0
    with pytest.raises(ValueError, match="need --mode structured"):
        compare_outputs(old, new, 0.5, mode="numeric", rules=rules)


def test_credit_goes_to_the_rule_that_accepts():
    old = [R("m/0", {"modes": [1, 2], "t": 1.0})]
    new = [R("m/0", {"modes": [2, 1], "t": 5.0})]
    rules = parse_rules({"*": {"ignore": ["t"]}, "m/*": {"unordered": ["modes"]},
                         "m/0": {"atol": 1e-9}})
    st = {r["pattern"]: r for r in compare_outputs(old, new, 0.5, rules=rules).rules_used}
    assert st["*"]["accepted"] == 1 and st["m/*"]["accepted"] == 1
    assert st["m/0"]["accepted"] == 0 and st["m/0"]["cases"] == 1


def test_rules_file_toml(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text('[rules."warp_*"]\natol = 4\nreason = "fine"\n', encoding="utf-8")
    rules = load_rules_file(p)
    assert rules.rules[0].atol == 4 and rules.rules[0].reason == "fine"


def test_show_says_accepted():
    rules = parse_rules({"w/*": {"atol": 4}})
    out = show_case([R("w/0", 100.0)], [R("w/0", 103.0)], "w/0", rules=rules)
    assert "ACCEPTED BY YOUR RULES" in out and "Rule 'w/*'" in out


def test_two_packages_example_end_to_end(tmp_path, capsys):
    """record (rules saved from COMPARE) -> diff applies them, finds the n-1 vs n stdev difference."""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    outs = {}
    for backend in ("stdlib", "numpy"):
        out = tmp_path / f"{backend}.jsonl"
        env["SWAPSAFE_BACKEND"] = backend
        subprocess.run([sys.executable, "-m", "chola_swapsafe.cli", "record", str(EX / "harness.py"),
                        "-o", str(out)], check=True, env=env, capture_output=True)
        outs[backend] = str(out)
    meta = json.loads(Path(outs["numpy"] + ".meta.json").read_text())
    assert "mode/*" in meta["compare_rules"]
    code = main(["diff", outs["stdlib"], outs["numpy"], "--max-change-rate", "0.01"])
    out = capsys.readouterr().out
    assert code == 1
    assert "Your comparison rules (test script COMPARE)" in out
    assert "a different formula or default setting (not rounding)" in out
    assert "stdev" in out and "mode" not in out.split("Findings")[1].split("Next steps")[0]
    main(["diff", outs["stdlib"], outs["numpy"], "--max-change-rate", "0.01", "--no-rules"])
    out2 = capsys.readouterr().out
    assert "mode" in out2.split("Findings")[1]


def test_bad_compare_in_harness_fails_before_running(tmp_path):
    h = tmp_path / "h.py"
    h.write_text("COMPARE = {'*': {'atoll': 1}}\ndef cases():\n    return {'a': 1}\n"
                 "def run(x):\n    return x\n", encoding="utf-8")
    code = main(["record", str(h), "-o", str(tmp_path / "o.jsonl")])
    assert code == 3
