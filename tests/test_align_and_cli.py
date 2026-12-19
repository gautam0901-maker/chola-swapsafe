import json

import pytest

from chola_swapsafe.align import AlignmentError, Record, align
from chola_swapsafe.cli import main


def recs(pairs, run=0):
    return [Record(case_id=c, score=s, run=run) for c, s in pairs]


def test_align_pairs_by_case_id_not_order():
    old = recs([("a", 1), ("b", 0)])
    new = recs([("b", 1), ("a", 1)])
    d = align(old, new)
    assert d.case_ids == ["a", "b"]
    assert [x[0] for x in d.new] == [1, 1]


def test_missing_cases_are_an_error_by_default():
    with pytest.raises(AlignmentError):
        align(recs([("a", 1), ("b", 1)]), recs([("a", 1)]))
    d = align(recs([("a", 1), ("b", 1)]), recs([("a", 1)]), allow_missing=True)
    assert d.only_in_old == ["b"]


def test_duplicate_run_is_an_error():
    with pytest.raises(AlignmentError):
        align(recs([("a", 1), ("a", 0)]), recs([("a", 1)]))


def test_repeated_runs_are_grouped_per_case():
    old = recs([("a", 1)], 0) + recs([("a", 0)], 1)
    new = recs([("a", 1)], 0) + recs([("a", 1)], 1)
    d = align(old, new)
    assert not d.single_run
    assert d.case_means()[0][0] == 0.5


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_cli_end_to_end(tmp_path, capsys):
    old = [{"id": f"c{i}", "passed": i % 10 != 0} for i in range(400)]  # 90%
    new = [{"id": f"c{i}", "passed": i % 10 != 0 or i % 20 == 0} for i in range(400)]  # 95%
    _write_jsonl(tmp_path / "old.jsonl", old)
    _write_jsonl(tmp_path / "new.jsonl", new)
    code = main(["compare", str(tmp_path / "old.jsonl"), str(tmp_path / "new.jsonl"), "--margin", "0.02"])
    out = capsys.readouterr().out
    assert code == 0
    assert "SAFE TO SWITCH" in out


def test_cli_worse_returns_1(tmp_path, capsys):
    rows_old = "case_id,score\n" + "\n".join(f"c{i},1" for i in range(300))
    rows_new = "case_id,score\n" + "\n".join(f"c{i},{0 if i % 4 == 0 else 1}" for i in range(300))
    (tmp_path / "o.csv").write_text(rows_old)
    (tmp_path / "n.csv").write_text(rows_new)
    code = main(["compare", str(tmp_path / "o.csv"), str(tmp_path / "n.csv"), "--margin", "0.02", "--format", "json"])
    assert code == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "WORSE"


def test_cli_bad_input_returns_3(tmp_path, capsys):
    (tmp_path / "o.csv").write_text("foo,bar\n1,2\n")
    (tmp_path / "n.csv").write_text("foo,bar\n1,2\n")
    assert main(["compare", str(tmp_path / "o.csv"), str(tmp_path / "n.csv"), "--margin", "0.02"]) == 3
