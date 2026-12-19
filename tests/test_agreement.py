import json
import math

import numpy as np
import pytest

from chola_swapsafe.agreement import (
    OutputRecord,
    change_rate_ci,
    compare_outputs,
    plan_change_rate,
)
from chola_swapsafe.align import AlignmentError
from chola_swapsafe.cli import main
from chola_swapsafe.decision import Verdict
from chola_swapsafe.io import load_outputs


def recs(values, targets=None):
    return [
        OutputRecord(f"c{i:04d}", v, None if targets is None else targets[i])
        for i, v in enumerate(values)
    ]


# ------------------------------------------------------------------ statistics


@pytest.mark.parametrize("k,n", [(0, 10), (0, 1000), (3, 50), (17, 2000), (50, 50)])
def test_change_rate_ci_matches_statsmodels_clopper_pearson(k, n):
    ref = pytest.importorskip("statsmodels.stats.proportion").proportion_confint(k, n, method="beta")
    assert change_rate_ci(k, n) == pytest.approx(ref, abs=1e-9)


def test_plan_zero_changes_matches_closed_form():
    n = plan_change_rate(0.01)
    assert n == math.ceil(math.log(0.025) / math.log(0.99))
    # with exactly n cases and 0 changes, the upper bound is below 1%
    assert change_rate_ci(0, n)[1] < 0.01
    assert change_rate_ci(0, n - 1)[1] >= 0.01


def test_plan_with_expected_rate_and_impossible():
    n = plan_change_rate(0.02, expected_rate=0.01)
    assert change_rate_ci(round(0.01 * n), n)[1] < 0.02
    assert plan_change_rate(0.01, expected_rate=0.02) is None


def test_clopper_pearson_coverage_is_at_least_nominal():
    rng = np.random.default_rng(7)
    for n, p in [(100, 0.01), (500, 0.003), (2000, 0.02)]:
        ks = rng.binomial(n, p, 3000)
        cover = np.mean([lo <= p <= hi for lo, hi in (change_rate_ci(int(k), n) for k in ks)])
        assert cover >= 0.945, (n, p, cover)


# ------------------------------------------------------------------ verdicts


def test_identical_outputs_large_set_is_safe():
    labels = [i % 7 for i in range(1000)]
    r = compare_outputs(recs(labels), recs(labels), 0.01)
    assert r.mode == "numeric" and r.n_changed == 0 and r.verdict is Verdict.SAFE


def test_many_changes_is_worse():
    old = [i % 7 for i in range(2000)]
    new = [(v + 1) % 7 if i % 33 == 0 else v for i, v in enumerate(old)]  # ~3%
    r = compare_outputs(recs(old), recs(new), 0.01)
    assert r.verdict is Verdict.WORSE


def test_small_set_without_changes_is_not_enough_data():
    labels = list(range(50))
    r = compare_outputs(recs(labels), recs(labels), 0.01)
    assert r.verdict is Verdict.NOT_ENOUGH_DATA
    assert r.suggested_n == plan_change_rate(0.01)


# ------------------------------------------------------------------ modes


def test_numeric_tolerance_ignores_float_noise():
    rng = np.random.default_rng(0)
    old = [rng.normal(size=10).tolist() for _ in range(500)]
    noisy = [(np.array(v) + rng.normal(0, 1e-8, 10)).tolist() for v in old]
    r = compare_outputs(recs(old), recs(noisy), 0.01)
    assert r.n_changed == 0 and r.max_abs_diff < 1e-6
    big = [(np.array(v) + 0.1).tolist() for v in old]
    assert compare_outputs(recs(old), recs(big), 0.01).n_changed == 500


def test_argmax_only_counts_top1_flips():
    old = [[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]
    new = [[0.12, 0.68, 0.2], [0.3, 0.5, 0.2], [0.2, 0.2, 0.6]]
    r = compare_outputs(recs(old), recs(new), 0.5, mode="argmax")
    assert r.n_changed == 1
    assert r.changed[0].old == "class 0" and r.changed[0].new == "class 1"
    assert r.max_abs_diff == pytest.approx(0.2)


def test_shape_mismatch_counts_as_changed():
    r = compare_outputs(recs([[1.0, 2.0], [1.0]]), recs([[1.0, 2.0], [1.0, 0.0]]), 0.5)
    assert r.n_changed == 1 and r.shape_mismatches == 1


def test_nan_on_one_side_is_a_change_but_nan_on_both_is_not():
    r = compare_outputs(recs([[1.0, float("nan")], [2.0, 3.0]]),
                        recs([[1.0, float("nan")], [2.0, float("nan")]]), 0.5)
    assert [c.case_id for c in r.changed] == ["c0001"]


def test_text_exact_and_normalized():
    old = ["The cat  sat.", "Hello"]
    new = ["The cat sat.", "Hello"]
    assert compare_outputs(recs(old), recs(new), 0.5).n_changed == 1
    assert compare_outputs(recs(old), recs(new), 0.5, normalize_text=True).n_changed == 0


def test_numeric_mode_rejects_text():
    with pytest.raises(ValueError):
        compare_outputs(recs(["a"]), recs(["b"]), 0.5, mode="numeric")


def test_missing_and_duplicate_cases():
    with pytest.raises(AlignmentError):
        compare_outputs(recs([1, 2]), recs([1]), 0.5)
    r = compare_outputs(recs([1, 2]), recs([1]), 0.5, allow_missing=True)
    assert r.dropped_old == ["c0001"]
    dup = [OutputRecord("a", 1), OutputRecord("a", 2)]
    with pytest.raises(AlignmentError):
        compare_outputs(dup, [OutputRecord("a", 1)], 0.5)


def test_accuracy_with_targets():
    targets = [i % 5 for i in range(600)]
    old = list(targets)
    new = [t if i % 50 else (t + 1) % 5 for i, t in enumerate(targets)]  # 12 wrong
    r = compare_outputs(recs(old, targets), recs(new, targets), 0.05, accuracy_margin=0.03)
    assert r.accuracy is not None
    assert r.accuracy.stats.p_old == 1.0 and r.accuracy.stats.broke == 12


# ------------------------------------------------------------------ io + cli


def test_load_outputs_csv_parses_vectors_and_keeps_labels(tmp_path):
    p = tmp_path / "o.csv"
    p.write_text('id,logits,target\na,"[0.1, 0.9]",1\nb,"[0.8, 0.2]",0\n', encoding="utf-8")
    r = load_outputs(p)
    assert r[0].value == [0.1, 0.9] and r[0].target == 1
    p2 = tmp_path / "t.csv"
    p2.write_text("id,label\na,007\nb,cat\n", encoding="utf-8")
    assert [x.value for x in load_outputs(p2)] == ["007", "cat"]


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_cli_diff_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(3)
    old = [{"id": f"img{i}", "logits": rng.normal(size=5).round(6).tolist()} for i in range(1500)]
    new = [{"id": r["id"], "logits": (np.array(r["logits"]) + 1e-7).tolist()} for r in old]
    _jsonl(tmp_path / "old.jsonl", old)
    _jsonl(tmp_path / "new.jsonl", new)
    code = main(["diff", str(tmp_path / "old.jsonl"), str(tmp_path / "new.jsonl"),
                 "--max-change-rate", "0.01", "--mode", "argmax"])
    out = capsys.readouterr().out
    assert code == 0 and "SAFE - outputs are preserved" in out


def test_cli_plan_change_rate(capsys):
    assert main(["plan", "--max-change-rate", "0.01"]) == 0
    assert str(plan_change_rate(0.01)) in capsys.readouterr().out


def test_cli_plan_requires_margin_for_compare(capsys):
    assert main(["plan", "--discordance", "0.1"]) == 3
