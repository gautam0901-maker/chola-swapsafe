import numpy as np
import pytest

from chola_swapsafe.decision import Verdict, decide
from chola_swapsafe.planner import plan_binary, plan_continuous, simulate_power_binary
from chola_swapsafe.stats_binary import (
    mcnemar_exact,
    newcombe_paired_ci,
    paired_binary,
    wilson_interval,
)
from chola_swapsafe.stats_continuous import paired_continuous


@pytest.mark.parametrize("x,n", [(0, 10), (3, 10), (40, 50), (50, 50), (812, 1000)])
def test_wilson_matches_statsmodels(x, n):
    # statsmodels is optional (e.g. no Windows ARM64 wheel for Python 3.12)
    proportion_confint = pytest.importorskip("statsmodels.stats.proportion").proportion_confint
    ours = wilson_interval(x, n)
    ref = proportion_confint(x, n, method="wilson")
    assert ours == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("b,c", [(0, 0), (1, 0), (5, 9), (14, 9), (0, 12), (30, 31)])
def test_mcnemar_matches_statsmodels(b, c):
    mcnemar = pytest.importorskip("statsmodels.stats.contingency_tables").mcnemar
    table = [[10, b], [c, 10]]
    ref = mcnemar(table, exact=True).pvalue
    assert mcnemar_exact(b, c) == pytest.approx(ref, abs=1e-12)


def test_newcombe_contains_estimate_and_is_mirror_symmetric():
    a, b, c, d = 150, 14, 9, 27
    lo, hi = newcombe_paired_ci(a, b, c, d)
    diff = (b - c) / (a + b + c + d)
    assert lo < diff < hi
    lo2, hi2 = newcombe_paired_ci(a, c, b, d)  # swap old/new
    assert (lo2, hi2) == pytest.approx((-hi, -lo), abs=1e-12)


def test_newcombe_edge_cases_stay_in_range():
    for t in [(10, 0, 0, 0), (0, 0, 0, 10), (0, 10, 0, 0), (0, 0, 10, 0), (5, 0, 0, 5)]:
        lo, hi = newcombe_paired_ci(*t)
        assert -1 <= lo <= hi <= 1


def test_paired_binary_counts():
    old = [1, 1, 0, 0, 1]
    new = [1, 0, 1, 0, 1]
    r = paired_binary(old, new)
    assert (r.both_pass, r.fixed, r.broke, r.both_fail) == (2, 1, 1, 1)
    assert r.diff == 0


def test_paired_continuous_basic():
    rng = np.random.default_rng(1)
    old = rng.normal(0.7, 0.1, 200)
    new = old + rng.normal(0.01, 0.05, 200)
    r = paired_continuous(old, new)
    assert r.ci_low < r.diff < r.ci_high
    assert r.ci_low == pytest.approx(r.t_ci_low, abs=0.005)


def test_paired_continuous_identical():
    x = np.linspace(0, 1, 10)
    r = paired_continuous(x, x)
    assert r.ci_low == r.ci_high == 0


@pytest.mark.parametrize(
    "lo,hi,expected",
    [
        (0.01, 0.05, Verdict.BETTER),
        (-0.01, 0.05, Verdict.SAFE),
        (-0.10, -0.05, Verdict.WORSE),
        (-0.05, 0.01, Verdict.NOT_ENOUGH_DATA),
    ],
)
def test_decide(lo, hi, expected):
    assert decide(lo, hi, 0.02) is expected


def test_decide_rejects_bad_margin():
    with pytest.raises(ValueError):
        decide(-0.1, 0.1, 0)


def test_planner_close_to_simulation():
    n = plan_binary(margin=0.05, discordance=0.15, power=0.8)
    power = simulate_power_binary(n, margin=0.05, discordance=0.15, sims=3000)
    assert 0.72 <= power <= 0.90, (n, power)


def test_plan_continuous():
    assert plan_continuous(margin=0.1, sd_diff=0.3) == 71  # (1.96+0.8416)^2*0.09/0.01
