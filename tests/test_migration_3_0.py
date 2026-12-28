"""Executable migration examples with independent price and accounting checks."""

from math import exp
from statistics import NormalDist

import pytest

from riskoptima import DiscountCurve, black_scholes_price, implied_volatility, price_fixed_rate_bond
from riskoptima.optim import plan_rebalance


def test_migration_call_price_and_iv_status():
    normal = NormalDist()
    expected = 100 * (normal.cdf(.35) - exp(-.05) * normal.cdf(.15))
    actual = black_scholes_price(100, 100, 1, .05, .2, "call")
    assert actual == pytest.approx(expected, rel=0, abs=1e-12)
    result = implied_volatility(expected, 100, 100, 1, .05, return_result=True)
    assert result.converged
    assert result.volatility == pytest.approx(.2, rel=0, abs=1e-9)


def test_migration_coupon_and_principal():
    curve = DiscountCurve.from_zero_rates([.5, 1, 2], [.04] * 3)
    expected = sum(2.5 * exp(-.02 * n) for n in range(1, 5)) + 100 * exp(-.08)
    actual = price_fixed_rate_bond(curve, 2, .05, face_value=100, payment_frequency=2)
    assert actual == pytest.approx(expected, rel=0, abs=1e-12)


def test_migration_labelled_orders():
    plan = plan_rebalance({"A": 60, "B": 80}, 0, {"B": 50, "A": 100},
                          {"A": .5, "B": .5}, tolerance=0)
    # GBP 10,000 divided equally buys 50 A and 100 B in total.
    assert plan.orders["quantity"].to_dict() == {"A": -10, "B": 20}
    assert plan.cash_after == pytest.approx(0, rel=0, abs=1e-12)
