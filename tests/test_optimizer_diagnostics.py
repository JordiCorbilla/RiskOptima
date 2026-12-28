"""Independent checks for exposure limits, full turnover and active risk."""
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima import Constraints, optimize_max_sharpe, optimize_min_variance
from riskoptima.risk import tracking_error_contribution

COV = pd.DataFrame(np.diag([.04, .09]), index=["A", "B"], columns=["A", "B"])
MU = pd.Series({"A": .08, "B": .08})
OPTIMIZERS = [optimize_min_variance, optimize_max_sharpe]


@pytest.mark.parametrize("solve", OPTIMIZERS)
@pytest.mark.parametrize("kind", ["factor", "sector", "asset_class"])
def test_requested_limits_require_complete_support_and_bind(solve, kind):
    options = Constraints(**{kind + "_bounds": {"X": (0., .1)}})
    kwargs = dict(cov=COV, expected_returns=MU, constraints=options, return_result=True)
    key = "factor_exposures" if kind == "factor" else "metadata"
    with pytest.raises(ValueError, match=key):
        solve(**kwargs)
    frame = pd.DataFrame({"X": [0., 1.]} if kind == "factor" else {kind: ["Y", "X"]}, index=["B", "A"])
    result = solve(**kwargs, **{key: frame})
    np.testing.assert_allclose(result.weights, [.1, .9], rtol=0, atol=1e-9)
    check = result.diagnostics["constraint_checks"][0]
    assert check["status"] == "binding"
    assert abs(check["slack"]) < 1e-9
    frame.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="B"):
        solve(**kwargs, **{key: frame})


def test_opt_in_skipped_factor_is_reported():
    kwargs = dict(cov=COV, constraints=Constraints(factor_bounds={"X": (0., .1)}),
                  factor_exposures=pd.DataFrame(index=COV.index), return_result=True)
    with pytest.raises(ValueError, match="missing columns"):
        optimize_min_variance(**kwargs)
    with pytest.warns(UserWarning, match="X"):
        result = optimize_min_variance(**kwargs, allow_missing_factors=True)
    assert result.diagnostics["constraint_checks"][0]["status"] == "skipped"


@pytest.mark.parametrize("solve", OPTIMIZERS)
def test_exit_and_reinvestment_count_even_at_exact_limit(solve):
    kwargs = dict(cov=COV, expected_returns=MU, previous_weights={"C": .5, "A": .5}, return_result=True)
    with pytest.raises(ValueError, match="turnover_limit"):
        solve(**kwargs, constraints=Constraints(turnover_limit=.6))
    for limit in (1., None):
        result = solve(**kwargs, constraints=Constraints(turnover_limit=limit))
        assert result.active_constraints["liquidation_turnover"] == .5
        assert result.active_constraints["turnover"] == pytest.approx(1., abs=1e-10, rel=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_invalid_exit_and_benchmark_weights_raise(bad):
    with pytest.raises(ValueError, match="finite"):
        optimize_min_variance(COV, previous_weights={"A": .5, "C": bad})
    with pytest.raises(ValueError, match="finite"):
        tracking_error_contribution({"A": 1}, {"B": bad}, COV)


def test_tracking_error_requires_benchmark_covariance():
    with pytest.raises(ValueError, match="covariance"):
        tracking_error_contribution({"A": 1}, {"B": 1}, COV.iloc[:1, :1])


@given(st.integers(1, 100), st.integers(-50, 50), st.booleans())
@settings(max_examples=50, deadline=None)
def test_active_risk_matches_scalar_expansion(percent, correlation, reverse):
    a = percent / 100
    cross = .2 * .3 * correlation / 100
    cov = COV.copy()
    cov.loc["A", "B"] = cov.loc["B", "A"] = cross
    if reverse:
        cov = cov.iloc[::-1, ::-1]
    te = a * math.sqrt(.04 + .09 - 2 * cross)
    expected = [a**2 * (v - cross) / te for v in (.04, .09)]
    args = ({"A": a, "B": 1-a} if reverse else {"A": a}, {"B": 1. if reverse else a}, cov)
    parts = tracking_error_contribution(*args)
    np.testing.assert_allclose(parts.loc[["A", "B"]], expected, rtol=0, atol=1e-12)
    assert tracking_error_contribution(*args, percent=True).sum() == pytest.approx(1., rel=0, abs=1e-12)
