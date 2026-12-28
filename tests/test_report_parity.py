"""Independent references for the two dashboard-facing performance views."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima.reporting import build_market_risk_report, build_portfolio_sophistication_report


def check_reports(values, frequency, hurdle):
    dates = pd.bdate_range("2025-01-01", periods=len(values))
    data = pd.DataFrame({"A": values, "B": values}, index=dates)
    kwargs = dict(periods_per_year=frequency, risk_free_rate=hurdle)
    market = build_market_risk_report(data, weights=pd.Series({"B": .5, "A": .5}), **kwargs).metrics
    result = build_portfolio_sophistication_report(data, methods=["1N"], **kwargs)
    table = result.metrics["performance_table"]["1N"]

    balance = peak = 1.
    declines = []
    for change in values:
        balance *= 1 + change
        peak = max(peak, balance)
        declines.append(balance / peak - 1.)
    vol = statistics.pstdev(values) * math.sqrt(frequency)
    rate = (1 + hurdle) ** (1 / frequency) - 1
    excess = [r - rate for r in values]
    numerator = statistics.mean(excess) * frequency
    downside = math.sqrt(sum(min(x, 0)**2 for x in excess) * frequency / len(values))
    reference = [
        balance ** (frequency / len(values)) - 1., vol, min(declines),
        numerator / vol if vol else np.nan, numerator / downside if downside else np.nan,
    ]
    keys = ["annualized_return", "annualized_volatility", "max_drawdown", "sharpe", "sortino"]
    converted = [
        table["Annualized Return [%]"] / 100., table["Annualized Volatility [%]"] / 100.,
        -table["Max Drawdown [%]"] / 100., table["Sharpe Ratio"], table["Sortino Ratio"],
    ]
    for observed in ([market[k] for k in keys], converted):
        np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-12, equal_nan=True)
    assert market["rolling_drawdown"].index.equals(dates)
    np.testing.assert_allclose(market["rolling_drawdown"], declines, rtol=0, atol=1e-12)


@pytest.mark.parametrize("values", [
    [.02, -.01, .02, -.01], [-1., .1, .2, .1], [0.] * 4, [.125] * 4, [-.2, .05, .1, .1],
])
def test_platform_units_and_boundaries(values):
    check_reports(values, 4, 0.)


@given(st.lists(st.integers(-30, 30), min_size=4, max_size=20), st.sampled_from([4, 12]))
@settings(max_examples=35, deadline=None)
def test_shared_reports_match_scalar_reference(changes, frequency):
    check_reports([-.1, .05, *(x / 100 for x in changes)], frequency, .04)
