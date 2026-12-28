"""Reference cash flows for cross-currency rebalances and actual executions."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima.optim import plan_lot_rebalance, reconcile_fills


def inputs():
    lots = pd.DataFrame({
        "asset": ["A", "A", "B"], "quantity": [54, 6, 80], "unit_basis": [70, 110, 45],
        "acquired": ["2022-01-03", "2025-01-03", "2023-06-15"],
    }, index=["early", "recent", "b1"])
    quotes = pd.DataFrame({"currency": ["EUR", "USD"], "local_price": [80, 50],
                           "fx_rate": [1.25, 1.]}, index=["A", "B"])
    policy = dict(cash=0., quotes=quotes, target_weights={"A": .5, "B": .5}, base_currency="USD",
                  tolerance=.02, fixed_fee=1., trade_cost_bps=10., fx_cost_bps=20.)
    fills = pd.DataFrame({
        "asset": ["A", "A", "B"], "quantity": [-4, -5, 15],
        "local_price": [80., 80., 50.2], "fx_rate": [1.25, 1.24, 1.],
        "commission": [.5, .5, 1.], "fx_fee": [1., 1., 0.],
        "executed_at": ["2026-01-05", "2026-01-05", "2026-01-05"],
    }, index=["sell1", "sell2", "buy1"])
    return lots, policy, fills


def test_lot_order_fees_and_partial_execution():
    lots, policy, fills = inputs()
    original = lots.copy()
    fifo = plan_lot_rebalance(lots.iloc[::-1], **policy)
    book = plan_lot_rebalance(lots, method="highest_cost", **policy)
    assert book.orders.quantity.to_dict() == fifo.orders.quantity.to_dict() == {"A": -9, "B": 16}
    assert book.disposals.lot_id.tolist() == ["recent", "early"]
    assert fifo.disposals.lot_id.tolist() == ["early"]
    np.testing.assert_allclose([book.plan.cash_after, book.orders.commission.sum(), book.orders.fx_fee.sum(),
                                book.disposals.gain.sum(), fifo.disposals.gain.sum()],
                               [94.5, 3.7, 1.8, 26.30, 266.30], rtol=0, atol=1e-10)
    report = reconcile_fills(book, fills.iloc[::-1])
    assert report.positions.remaining.to_dict() == {"A": 0, "B": 1}
    assert report.lots.quantity.to_dict() == {"early": 51, "b1": 80, "buy1": 15}
    np.testing.assert_allclose([report.value_after, report.cash_after, report.cash_difference,
                                report.lots.loc["buy1", "unit_basis"], report.disposals.gain.sum()],
                               [9989, 139, 44.5, 754/15, 23], rtol=0, atol=1e-10)
    pd.testing.assert_frame_equal(lots, original)


def test_unfilled_order_and_cash_shortfall():
    lots, policy, fills = inputs()
    book = plan_lot_rebalance(lots, **policy)
    empty = reconcile_fills(book, fills.head(0))
    assert empty.cash_after == 0 and empty.value_after == 10000
    assert empty.disposals.empty
    purchase = reconcile_fills(book, fills.loc[["buy1"]])
    assert purchase.reserve_shortfall == 754
    assert purchase.cash_after == -754


def test_all_cash_and_no_trade():
    lots, policy, _ = inputs()
    assert plan_lot_rebalance(lots, **dict(policy, tolerance=.1)).orders.empty
    cash = plan_lot_rebalance(lots.head(0), **dict(policy, cash=10000))
    assert (cash.orders.quantity > 0).all()
    assert cash.disposals.empty


@pytest.mark.parametrize("key,bad", [("asset", "C"), ("quantity", 1), ("quantity", -7),
                                     ("quantity", 0), ("fx_rate", np.inf), ("local_price", -2),
                                     ("commission", -1.), ("fx_fee", np.nan), ("executed_at", "2001-01-01")])
def test_bad_fills(key, bad):
    lots, policy, fills = inputs()
    fills.at["sell1", key] = bad
    with pytest.raises(ValueError):
        reconcile_fills(plan_lot_rebalance(lots, **policy), fills)


def test_ambiguous_ids_and_invalid_currency():
    lots, policy, fills = inputs()
    book = plan_lot_rebalance(lots, **policy)
    with pytest.raises(ValueError, match="unique"):
        reconcile_fills(book, pd.concat([fills, fills]))
    with pytest.raises(ValueError, match="distinct"):
        reconcile_fills(book, fills.rename(index={"buy1": "early"}))
    with pytest.raises(ValueError, match="unique"):
        plan_lot_rebalance(pd.concat([lots, lots]), **policy)
    policy["quotes"].at["B", "fx_rate"] = .9
    with pytest.raises(ValueError, match="base currency"):
        plan_lot_rebalance(lots, **policy)


@given(st.integers(1, 9), st.integers(1, 16), st.integers(90, 150))
@settings(max_examples=30, deadline=None)
def test_base_cash_matches_decimal_ledger(sold, bought, cents):
    lots, policy, fills = inputs()
    book = plan_lot_rebalance(lots, method="highest_cost", **policy)
    trades = fills.loc[["sell1", "buy1"]].copy()
    trades["quantity"] = [-sold, bought]
    trades.at["sell1", "fx_rate"] = cents / 100
    report = reconcile_fills(book, trades)
    cash = Decimal(sold * 80 * cents) / 100 - Decimal("50.2") * bought - Decimal("2.5")
    assert report.cash_after == pytest.approx(float(cash), rel=0, abs=1e-10)
    assert report.value_after == pytest.approx(float(cash + (60-sold)*100 + (80+bought)*50), rel=0, abs=1e-10)
    assert report.lots.groupby("asset").quantity.sum().to_dict() == {"A": 60-sold, "B": 80+bought}
