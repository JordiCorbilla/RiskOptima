"""Independent order, policy and two-asset covariance checks."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima.optim import compare_rebalance_options


def compare(cash=0., tolerance=.02, **kwargs):
    cov = pd.DataFrame([[.01, .006], [.006, .04]], index=["B", "A"], columns=["B", "A"])
    return compare_rebalance_options(
        {"A": 60, "B": 80}, cash, {"B": 50, "A": 100}, {"A": .5, "B": .5},
        trade_cost_bps=10, tolerance=tolerance, cov=kwargs.pop("cov", cov), **kwargs,
    )


def test_sell_funded_choice():
    report = compare()
    assert report.selected == "minimum_cost"
    assert report.selected_plan.orders.quantity.to_dict() == {"A": -9, "B": 16}
    assert report.summary.feasible.to_dict() == {"hold": False, "cash_only": False, "minimum_cost": True}
    assert "cash_only" not in report.plans
    assert np.isnan(report.summary.loc["cash_only", "total_cost"])
    row = report.summary.loc["minimum_cost"]
    np.testing.assert_allclose([row.total_cost, row.turnover, row.cash_after, row.value_after],
                               [1.70, .17, 98.30, 9998.30], rtol=0, atol=1e-10)
    assert row.max_abs_drift == pytest.approx(.5 - 4800 / 9998.3, rel=0, abs=1e-12)


def test_hold_and_buy_only_tie_breaks():
    keep = compare(tolerance=.1)
    assert keep.selected == "hold" and keep.selected_plan.orders.empty
    funded = compare(2000, cash_reserve=100)
    assert funded.selected == "cash_only"
    assert funded.selected_plan.orders.quantity.to_dict() == {"B": 36}
    assert funded.selected_plan.cash_after == pytest.approx(198.20)
    assert funded.summary.loc["cash_only", "volatility"] > funded.summary.loc["hold", "volatility"]
    assert funded.summary.loc["cash_only", "tracking_error"] < funded.summary.loc["hold", "tracking_error"]


def test_no_feasible_plan_is_distinct_from_hold():
    result = compare(cash_reserve=5000)
    assert result.selected is None and result.selected_plan is None
    assert not result.summary.feasible.any()
    assert result.plans["hold"].cash_after == 0
    assert "reserve" in result.summary.loc["hold", "reason"]


def test_invalid_inputs_are_not_infeasibility():
    with pytest.raises(ValueError, match="lot_size"):
        compare(lot_size=0)
    with pytest.raises(ValueError, match="cover"):
        compare(cov=pd.DataFrame({"A": [.04]}, index=["A"]))
    cov = pd.DataFrame(np.eye(2), index=list("AB"), columns=list("AB"))
    cov.attrs["covariance_unit"] = "per_period"
    with pytest.raises(ValueError, match="annualized"):
        compare(cov=cov)


@given(st.integers(1, 80), st.integers(1, 80), st.integers(0, 1000))
@settings(max_examples=25, deadline=None)
def test_risk_matches_scalar_quadratic_form(a, b, cash):
    cov = pd.DataFrame([[.01, .006], [.006, .04]], index=list("BA"), columns=list("BA"))
    report = compare_rebalance_options({"B": b, "A": a}, cash, {"A": 100, "B": 50},
                                       {"A": .5, "B": .5}, cov=cov, tolerance=1.)
    total = a * 100 + b * 50 + cash
    for column, offset in [("volatility", 0.), ("tracking_error", .5)]:
        x, y = a * 100 / total - offset, b * 50 / total - offset
        risk = math.sqrt(.04 * x*x + .012 * x*y + .01 * y*y)
        assert report.summary.loc["hold", column] == pytest.approx(risk, rel=0, abs=1e-12)
