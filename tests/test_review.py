"""Tests for the review summary, noise baseline and `swapsafe show`."""

import json

import numpy as np
import pytest

from chola_swapsafe.agreement import ChangedCase, OutputRecord, compare_outputs
from chola_swapsafe.cli import main
from chola_swapsafe.review import _nice_up, build_review, bump_kind, classify, environment_changes
from chola_swapsafe.serialize import to_jsonable
from chola_swapsafe.show import get_path, show_case
from chola_swapsafe.structdiff import diff_values


def test_bump_kind():
    assert bump_kind("2.2.3", "3.1.2") == "MAJOR"
    assert bump_kind("1.20.1", "1.21.0") == "minor"
    assert bump_kind("1.20.1", "1.20.2") == "patch"
    assert bump_kind("4.14.0.94", "4.14.0.95") == "build"
    assert bump_kind("4.14.0+abc", "4.14.0+def") == "build"
    assert bump_kind("1.0", "1.0") == "same"
    assert bump_kind(None, "1.0") == "added"


def test_nice_up():
    assert _nice_up(4.0) == "4"
    assert _nice_up(0.00231) == "0.0024"
    assert _nice_up(17.3) == "18"


def _cc(a, b, **kw):
    return ChangedCase("c", None, None, diffs=diff_values(a, b), **kw)


def test_classify_severities():
    assert classify(ChangedCase("c", "ok", "crash", summary="NEW CRASH ValueError: x")) == "BREAKING"
    assert classify(ChangedCase("c", "crash", "ok", summary="crash FIXED (was X)")) == "FIXED"
    assert classify(_cc({"a": 1}, {})) == "BREAKING"                      # removed field
    assert classify(_cc({"a": [1, 2]}, {"a": [1]})) == "BREAKING"         # list length
    assert classify(_cc({"dtype": "object"}, {"dtype": "str"})) == "TYPE"
    assert classify(_cc({"v": 100.0}, {"v": 100.5})) == "PRECISION"      # 0.5%
    assert classify(_cc({"v": 100.0}, {"v": 1.0})) == "BEHAVIOUR"
    assert classify(_cc({"a": 1}, {"a": 1, "b": 2})) == "ADDED"
    assert classify(ChangedCase("c", None, None, unstable=True)) == "NOISE"
    a = to_jsonable(np.full((4, 4), 200, np.uint8))
    b = to_jsonable(np.full((4, 4), 202, np.uint8))
    assert classify(_cc(a, b)) == "PRECISION"                             # 2/202 < 2%
    b2 = to_jsonable(np.full((4, 4), 20, np.uint8))
    assert classify(_cc(a, b2)) == "BEHAVIOUR"


def test_environment_changes_and_harness_warning():
    mo = {"harness_sha256": "a", "environment": {"python": "3.12", "packages": {"pandas": "2.2.3", "numpy": "2.0"},
                                                 "package_urls": {}}}
    mn = {"harness_sha256": "b", "environment": {"python": "3.12", "packages": {"pandas": "3.1.2", "numpy": "2.0"},
                                                 "package_urls": {"pandas": {"changelog": "https://x/whatsnew"}}}}
    env, notes = environment_changes(mo, mn)
    pd_change = next(c for c in env if c.what == "pandas")
    assert pd_change.kind == "MAJOR" and pd_change.link == "https://x/whatsnew"
    assert any("DIFFERENT" in n for n in notes)
    assert environment_changes(None, None)[1]


def test_baseline_marks_noise_and_excludes_from_verdict():
    old = [OutputRecord(f"op/c{i}", i) for i in range(300)]
    again = [OutputRecord(f"op/c{i}", i + (1 if i < 30 else 0)) for i in range(300)]   # 30 noisy
    new = [OutputRecord(f"op/c{i}", i + (1 if i < 30 else 0)) for i in range(300)]
    plain = compare_outputs(old, new, 0.05)
    assert plain.n_changed == 30
    r = compare_outputs(old, new, 0.05, baseline=again)
    assert r.n_changed == 0 and len(r.unstable_ids) == 30 and r.n_cases == 270
    rv = build_review(r, old)
    assert [f.severity for f in rv.findings] == ["NOISE"]
    assert any("non-deterministic" in s for s in rv.next_steps)


def test_review_findings_group_hints_and_warnings():
    old = [OutputRecord(f"warp/img{i}", {"v": 100.0}) for i in range(4)]
    old += [OutputRecord("freq/h", {"v": 1.0}, warnings=[{"category": "FutureWarning", "message": "'H' is deprecated"}])]
    new = [OutputRecord(f"warp/img{i}", {"v": 100.5}) for i in range(4)]
    new += [OutputRecord("freq/h", None, error={"type": "ValueError", "message": "Invalid frequency: H"})]
    r = compare_outputs(old, new, 0.05)
    rv = build_review(r, old, "o.jsonl", "n.jsonl")
    assert rv.findings[0].severity == "BREAKING"
    assert any("OLD version warned" in h for h in rv.findings[0].hints)
    warp = next(f for f in rv.findings if f.group == "warp")
    assert warp.severity == "PRECISION" and warp.group_total == 4
    assert any("systematic" in h for h in warp.hints)


def test_show_case_array_details():
    a = np.zeros((3, 4), np.uint8)
    b = a.copy()
    b[1, 2] = 3
    b[2, 0] = 1
    old = [OutputRecord("x", {"img": to_jsonable(a)})]
    new = [OutputRecord("x", {"img": to_jsonable(b)})]
    text = show_case(old, new, "x", atol=0)
    assert "img:" in text
    assert "at row 1, col 2: old 0 -> new 3" in text
    assert "1 level: 1" in text and "3 levels: 1" in text
    with pytest.raises(ValueError, match="did you mean"):
        show_case(old, new, "xx")
    assert get_path({"a": [{"b": 5}]}, "a[0].b") == 5


def test_cli_diff_review_and_show(tmp_path, capsys):
    rows_o = [{"case_id": f"g/c{i}", "output": {"v": i}} for i in range(50)]
    rows_n = [{"case_id": f"g/c{i}", "output": {"v": i + (100 if i == 3 else 0)}} for i in range(50)]
    (tmp_path / "o.jsonl").write_text("\n".join(json.dumps(r) for r in rows_o))
    (tmp_path / "n.jsonl").write_text("\n".join(json.dumps(r) for r in rows_n))
    main(["diff", str(tmp_path / "o.jsonl"), str(tmp_path / "n.jsonl"), "--max-change-rate", "0.5"])
    out = capsys.readouterr().out
    assert "REVIEW SUMMARY" in out and "[BEHAVIOUR]" in out and "Next steps:" in out
    out.encode("ascii")  # plain ASCII: safe on every Windows console
    main(["diff", str(tmp_path / "o.jsonl"), str(tmp_path / "n.jsonl"), "--max-change-rate", "0.5", "--no-review"])
    assert "REVIEW SUMMARY" not in capsys.readouterr().out
    assert main(["show", str(tmp_path / "o.jsonl"), str(tmp_path / "n.jsonl"), "--case", "g/c3"]) == 0
    assert "3 -> 103" in capsys.readouterr().out
    main(["diff", str(tmp_path / "o.jsonl"), str(tmp_path / "n.jsonl"), "--max-change-rate", "0.5",
          "--format", "json"])
    assert json.loads(capsys.readouterr().out)["review"]["findings"][0]["severity"] == "BEHAVIOUR"
