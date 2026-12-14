"""Independent order and cash references for portfolio rebalancing."""

from decimal import Decimal
from itertools import product

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima.optim import plan_rebalance


def test_minimum_cost_orders_reconcile_to_post_cost_weight_bands():
    plan = plan_rebalance(
        {"A": 60, "B": 80}, 0, {"B": 50, "A": 100}, {"B": .5, "A": .5},
        trade_cost_bps=10, tolerance=.02,
    )
    assert plan.orders["side"].to_dict() == {"A": "SELL", "B": "BUY"}
    assert plan.orders["quantity"].to_dict() == {"A": -9, "B": 16}
    assert plan.total_cost == pytest.approx(1.70, abs=1e-12)
    assert plan.cash_after == pytest.approx(98.30, abs=1e-12)
    assert plan.turnover == pytest.approx(.17, abs=1e-12)
    assert plan.value_after == pytest.approx(9_998.30, abs=1e-12)
    assert plan.positions["weight_after"].to_dict() == pytest.approx({"A": 5100 / 9998.3, "B": 4800 / 9998.3}, abs=1e-12)
    permuted = plan_rebalance(
        {"B": 80, "A": 60}, 0, {"A": 100, "B": 50}, {"A": .5, "B": .5},
        trade_cost_bps={"B": 10, "A": 10}, tolerance={"A": .02, "B": .02},
    )
    pd.testing.assert_frame_equal(plan.positions.sort_index(), permuted.positions.sort_index())


def test_hold_and_cash_funded_purchases():
    holdings, prices, target = {"A": 60, "B": 80}, {"A": 100, "B": 50}, {"A": .5, "B": .5}
    hold = plan_rebalance(holdings, 0, prices, target, tolerance=.10, trade_cost_bps=10)
    assert hold.orders.empty and hold.cash_after == 0 and hold.total_cost == 0
    deposit = plan_rebalance(holdings, 2000, prices, target, tolerance=.02, trade_cost_bps=10, allow_sells=False)
    assert deposit.orders["quantity"].to_dict() == {"B": 36}
    assert deposit.cash_after == pytest.approx(198.2, abs=1e-12)
    with pytest.raises(ValueError, match="No rebalance satisfies"):
        plan_rebalance(holdings, 0, prices, target, tolerance=.02, allow_sells=False)


def test_mixed_fees_preserve_feasible_whole_lot_purchase():
    # One A is below 35% of post-fee NAV. Two cost 6.006 and leave B in band.
    args = ({"A": 0, "B": 2}, 7, {"A": 3, "B": 2}, {"A": .5, "B": .5})
    fees = dict(tolerance=.15, trade_cost_bps={"A": 10, "B": 0}, fixed_fee={"A": 0, "B": 1})
    plan = plan_rebalance(*args, **fees)
    assert plan.orders["quantity"].to_dict() == {"A": 2}
    assert plan.total_cost == pytest.approx(.006, abs=1e-12, rel=0)
    assert plan.cash_after == pytest.approx(.994, abs=1e-12, rel=0)
    assert plan.turnover == pytest.approx(6 / 11, abs=1e-12, rel=0)
    with pytest.raises(ValueError, match="No rebalance satisfies"):
        plan_rebalance(*args, **fees, cash_reserve=1)


def test_small_costs_are_funded_at_a_cash_boundary():
    plan = plan_rebalance(
        {"A": 60, "B": 80}, 0, {"A": 100, "B": 50}, {"A": .5, "B": .5},
        tolerance=.02, trade_cost_bps=1e-6,
    )
    # Net-zero $800 trade pairs are infeasible even at this fee rate.
    assert plan.orders["quantity"].to_dict() == {"A": -9, "B": 16}
    assert plan.total_cost == pytest.approx(1.7e-7, rel=0, abs=1e-16)
    assert plan.cash_after == pytest.approx(100 - 1.7e-7, rel=0, abs=1e-12)


def test_fractional_trade_rules_and_cash_reserve():
    plan = plan_rebalance(
        {}, 1000, {"A": 100}, {"A": .35}, tolerance=.02,
        lot_size=.5, min_trade_value=340, cash_reserve=645, fixed_fee=2,
    )
    assert plan.orders.loc["A", "quantity"] == 3.5
    assert plan.orders.loc["A", "fixed_fee"] == 2
    assert plan.cash_after == 648
    with pytest.raises(ValueError, match="No rebalance satisfies"):
        plan_rebalance({}, 100, {"A": 100}, {"A": 1}, tolerance=0, fixed_fee=1)
    with pytest.raises(ValueError, match="No rebalance satisfies"):
        plan_rebalance({"A": 1}, 0, {"A": 100}, {"A": 0}, tolerance=0, fixed_fee=100)


def test_odd_lot_holdings_can_remain_after_a_lot_sized_sale():
    plan = plan_rebalance({"A": .3}, 50, {"A": 100}, {"A": 0}, tolerance=.14, lot_size=.2)
    assert plan.orders.loc["A", "quantity"] == -.2
    assert plan.positions.loc["A", "shares_after"] == pytest.approx(.1, abs=1e-12)
    assert plan.cash_after == 70


@pytest.mark.parametrize("holdings, cash, prices, target, settings, message", [
    (pd.Series([1, 2], index=["A", "A"]), 100, {"A": 100}, {"A": 1}, {}, "unique"),
    ({"A": -1}, 100, {"A": 100}, {"A": 1}, {}, "holdings"),
    ({"A": 1}, 0, {"B": 100}, {"A": 1}, {}, "prices"),
    ({"A": 1}, 0, {"A": 100}, {"A": 1.01}, {}, "target_weights"),
    ({"A": 1}, -1, {"A": 100}, {"A": 1}, {}, "cash"),
    ({"A": 1}, 0, {"A": 100}, {"A": 1}, {"lot_size": 0}, "lot_size"),
    ({"A": 1}, 0, {"A": 100}, {"A": 1}, {"trade_cost_bps": {"B": 2}}, "trade_cost_bps"),
])
def test_invalid_inputs_are_rejected(holdings, cash, prices, target, settings, message):
    with pytest.raises(ValueError, match=message):
        plan_rebalance(holdings, cash, prices, target, **settings)


@given(
    a=st.integers(min_value=0, max_value=5), b=st.integers(min_value=0, max_value=5),
    cash=st.integers(min_value=1, max_value=8),
    fee_a=st.sampled_from([0, 1, 2]), fee_b=st.sampled_from([0, 1, 2]),
    bps_a=st.sampled_from([0, 10, 20]), bps_b=st.sampled_from([0, 10, 20]),
)
@settings(max_examples=35, deadline=None)
def test_minimum_cost_and_turnover_match_exhaustive_integer_oracle(a, b, cash, fee_a, fee_b, bps_a, bps_b):
    nav = a * 3 + b * 2 + cash
    feasible = []
    for final_a, final_b in product(range(nav // 3 + 1), range(nav // 2 + 1)):
        first, second = (final_a - a) * 3, (final_b - b) * 2
        fees = Decimal(abs(first) * bps_a + abs(second) * bps_b) / 10_000
        fees += int(first != 0) * fee_a + int(second != 0) * fee_b
        value = nav - fees
        remaining_cash = cash - first - second - fees
        if value <= 0 or remaining_cash < 0:
            continue
        if all(Decimal(".35") * value <= asset <= Decimal(".65") * value for asset in (final_a * 3, final_b * 2)):
            feasible.append((fees, abs(first) + abs(second)))

    arguments = ({"A": a, "B": b}, cash, {"A": 3, "B": 2}, {"A": .5, "B": .5})
    settings_ = dict(tolerance=.15, trade_cost_bps={"A": bps_a, "B": bps_b}, fixed_fee={"A": fee_a, "B": fee_b})
    if not feasible:
        with pytest.raises(ValueError, match="No rebalance satisfies"):
            plan_rebalance(*arguments, **settings_)
        return
    expected_fee, expected_traded = min(feasible)
    plan = plan_rebalance(*arguments, **settings_)
    assert plan.total_cost == pytest.approx(float(expected_fee), abs=1e-10, rel=0)
    assert plan.turnover == pytest.approx(expected_traded / nav, abs=1e-10, rel=0)
    assert plan.cash_after >= 0
    assert plan.cash_after + (plan.positions["shares_after"] * plan.positions["price"]).sum() == pytest.approx(plan.value_after)
