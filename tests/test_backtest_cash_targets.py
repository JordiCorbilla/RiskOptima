"""Target allocation and SMA reporting references."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima import RiskOptima
from riskoptima.backtest import Strategy, plot_sma_strategy_cumulative_return, run_backtest
from riskoptima.core import BacktestConfig
from riskoptima.optim import SimpleCostModel


class FixedTargets(Strategy):
    def __init__(self, targets):
        self.targets = targets

    def generate_target_weights(self, date, prices, state=None):
        return self.targets


def test_facade_preserves_normalized_default_and_supports_absolute_weights():
    prices = pd.DataFrame({"A": [100.0, 120.0]}, index=pd.bdate_range("2026-01-05", periods=2))
    strategy = FixedTargets(pd.Series({"A": 0.25}))
    old, old_weights = RiskOptima.run_backtest_daily(prices, strategy, 1000, "once", 0)
    np.testing.assert_allclose(old["PortfolioValue"], [1000, 1200], rtol=0, atol=1e-10)
    np.testing.assert_allclose(old_weights["A"], 1.0, rtol=0, atol=1e-12)

    equity, weights = RiskOptima.run_backtest_daily(
        prices, strategy, 1000, "once", 100, target_weight_mode="absolute",
    )
    np.testing.assert_allclose(equity["Cash"], [747.50, 747.50], rtol=0, atol=1e-10)
    np.testing.assert_allclose(equity["Costs"], [2.50, 0.0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(equity["PortfolioValue"], [997.50, 1047.50], rtol=0, atol=1e-10)
    np.testing.assert_allclose(weights["A"], [250 / 997.5, 300 / 1047.5], rtol=0, atol=1e-12)


def test_missing_quote_freezes_holdings_and_bounds_other_buys_before_cash_target():
    class Switch(Strategy):
        def generate_target_weights(self, date, prices, state=None):
            return pd.Series({"A": 0.4} if prices.empty else {"B": 0.8})

    prices = pd.DataFrame(
        {"B": [50.0, 50.0, 50.0], "A": [100.0, np.nan, 100.0]},
        index=pd.bdate_range("2026-01-05", periods=3),
    )
    equity, weights = run_backtest(
        prices, Switch(), BacktestConfig(initial_cash=1000, target_weight_mode="absolute"), SimpleCostModel(0),
    )
    np.testing.assert_allclose(equity["Cash"], [600, 200, 200], rtol=0, atol=1e-10)
    np.testing.assert_allclose(equity["Turnover"], [.4, .4, .8], rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights["A"], [.4, .4, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights["B"], [0, .4, .8], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("targets", "error"),
    [
        (pd.Series({"A": -0.1}), "non-negative"),
        (pd.Series({"A": 1.01}), "sum to at most one"),
        (pd.Series({"A": np.nan}), "finite"),
        (pd.Series({"A": np.inf}), "finite"),
        (pd.Series({"A": 0.25 + 1j}), "real"),
        (pd.Series({"B": 0.25}), "unknown asset"),
        (pd.Series([0.2, 0.2], index=["A", "A"]), "unique"),
    ],
)
def test_invalid_absolute_targets_raise_at_execution(targets, error):
    prices = pd.DataFrame({"A": [10.0]}, index=pd.bdate_range("2026-01-05", periods=1))
    with pytest.raises(ValueError, match=error):
        run_backtest(prices, FixedTargets(targets), BacktestConfig(target_weight_mode="absolute"))


def test_unknown_target_mode_raises():
    prices = pd.DataFrame({"A": [10.0]}, index=pd.bdate_range("2026-01-05", periods=1))
    with pytest.raises(ValueError, match="target_weight_mode"):
        run_backtest(prices, FixedTargets(pd.Series({"A": 0.5})), BacktestConfig(target_weight_mode="other"))


@given(
    target=st.integers(min_value=0, max_value=100),
    final_a=st.integers(min_value=1, max_value=200),
    final_b=st.integers(min_value=1, max_value=200),
)
@settings(max_examples=40, deadline=None)
def test_absolute_weights_match_cash_and_shares_oracle_under_asset_permutations(target, final_a, final_b):
    total = 1000
    targets = pd.Series({"A": target / 100, "B": (100 - target) / 200})
    prices = pd.DataFrame(
        {"B": [100, final_b], "A": [100, final_a]},
        index=pd.bdate_range("2026-01-05", periods=2),
    )
    config = BacktestConfig(initial_cash=total, rebalance_rule="once", target_weight_mode="absolute")
    equity, weights = run_backtest(prices, FixedTargets(targets), config, SimpleCostModel(0))
    value_a, value_b = (target * final_a / 10, (100 - target) * final_b / 20)
    expected_cash = 500 - target * 5
    expected_nav = expected_cash + value_a + value_b
    assert equity.iloc[-1]["Cash"] == pytest.approx(expected_cash, abs=1e-10, rel=0)
    assert equity.iloc[-1]["PortfolioValue"] == pytest.approx(expected_nav, abs=1e-10, rel=0)
    assert weights.iloc[-1].to_dict() == pytest.approx(
        {"B": value_b / expected_nav, "A": value_a / expected_nav}, abs=1e-12, rel=0,
    )


def test_overlapping_trade_index_is_labeled_and_funded_equity_matches_two_cash_sleeves(monkeypatch):
    dates = pd.bdate_range("2026-01-05", periods=2)
    prices = pd.DataFrame({"A": [100, 120], "B": [200, 240]}, index=dates)
    equity, _ = run_backtest(
        prices, FixedTargets(pd.Series({"A": .5, "B": .5})),
        BacktestConfig(initial_cash=1000, rebalance_rule="once", target_weight_mode="absolute"),
        SimpleCostModel(0),
    )
    assert equity.iloc[-1]["PortfolioValue"] == 5 * 120 + 2.5 * 240 == 1200
    trades = pd.DataFrame({"Entry Date": [dates[0]] * 2, "Exit Date": [dates[1]] * 2, "Weighted Return": [.1, .1]})
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_sma_strategy_cumulative_return(trades)
    fig = plt.gcf()
    try:
        [ax] = fig.axes
        assert ax.get_ylabel() == "Closed-trade index (base 1)"
        assert ax.get_title() == "SMA Closed-Trade Index"
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.1, 1.21], rtol=0, atol=1e-12)
    finally:
        plt.close(fig)
