###############################################################################
#                           test_backtest_engine.py                            
###############################################################################
# Product: RiskOptima
# Author: Jordi Corbilla
# Description: RiskOptima module
###############################################################################

import unittest
import numpy as np
import pandas as pd

from riskoptima.backtest import SMACrossStrategy, Strategy, run_backtest
from riskoptima.core import BacktestConfig
from riskoptima.optim import SimpleCostModel


class TestBacktestEngine(unittest.TestCase):
    def test_run_backtest_smoke(self):
        dates = pd.date_range("2023-01-02", periods=120, freq="B")
        prices = pd.DataFrame(
            {
                "A": np.linspace(100, 130, len(dates)),
                "B": np.linspace(90, 120, len(dates)),
            },
            index=dates,
        )

        strategy = SMACrossStrategy(short_window=5, long_window=20)
        config = BacktestConfig(initial_cash=100_000, rebalance_rule="D")
        cost_model = SimpleCostModel(spread_bps=1.0, impact_coeff=0.0)

        equity_curve, weights_history = run_backtest(
            prices=prices, strategy=strategy, config=config, cost_model=cost_model
        )

        self.assertFalse(equity_curve.empty)
        self.assertIn("PortfolioValue", equity_curve.columns)
        self.assertEqual(weights_history.shape[1], prices.shape[1])

        last_weights = weights_history.iloc[-1].fillna(0.0)
        self.assertLessEqual(float(last_weights.sum()), 1.0 + 1e-6)

    def test_costs_are_reflected_immediately_and_monthly_rebalance_executes(self):
        class AlwaysLong(Strategy):
            def generate_target_weights(self, date, prices, state=None):
                return pd.Series({"A": 1.0})

        dates = pd.to_datetime(["2026-01-02", "2026-02-02"])
        prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates)
        equity, weights = run_backtest(
            prices,
            AlwaysLong(),
            BacktestConfig(initial_cash=1_000.0, rebalance_rule="M"),
            SimpleCostModel(spread_bps=100.0),
        )

        # At 1% per traded dollar, affordable notional is 1,000 / 1.01.
        affordable_notional = 1_000 / 1.01
        self.assertAlmostEqual(equity.iloc[0]["PortfolioValue"], affordable_notional)
        self.assertAlmostEqual(equity.iloc[0]["Costs"], affordable_notional * 0.01)
        self.assertGreaterEqual(equity.iloc[0]["Cash"], 0.0)
        self.assertAlmostEqual(weights.iloc[0]["A"], 1.0)
        self.assertAlmostEqual(weights.iloc[1]["A"], 1.0)
        self.assertAlmostEqual(equity.iloc[1]["Costs"], 0.0)

    def test_missing_quote_uses_last_finite_price(self):
        class AlwaysLong(Strategy):
            def generate_target_weights(self, date, prices, state=None):
                return pd.Series({"A": 1.0})

        dates = pd.bdate_range("2026-01-01", periods=3)
        prices = pd.DataFrame({"A": [100.0, np.nan, 105.0]}, index=dates)
        equity, _ = run_backtest(
            prices,
            AlwaysLong(),
            BacktestConfig(initial_cash=1_000.0, rebalance_rule="once"),
            SimpleCostModel(spread_bps=0.0),
        )

        self.assertAlmostEqual(equity.iloc[1]["PortfolioValue"], 1_000.0)
        self.assertAlmostEqual(equity.iloc[2]["PortfolioValue"], 1_050.0)

    def test_sale_proceeds_cover_spread_impact_and_slippage(self):
        class Switch(Strategy):
            def generate_target_weights(self, date, prices, state=None):
                return pd.Series({"A": float(prices.empty), "B": float(not prices.empty)})

        dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
        prices = pd.DataFrame({"A": [100., 100.], "B": [50., 50.]}, index=dates)
        adv = pd.DataFrame({"A": [1000., 2.], "B": [1000., 2.]}, index=dates)
        spread_rate = .01
        slippage_rate = .005
        impact = .1
        settings = BacktestConfig(initial_cash=1000, slippage_bps=50.)
        equity, weights = run_backtest(prices, Switch(), settings, SimpleCostModel(100, impact), adv)
        first_value = 1000 / (1 + spread_rate + slippage_rate)
        self.assertAlmostEqual(equity.iloc[0]["PortfolioValue"], first_value)
        self.assertGreaterEqual(equity.iloc[1]["Cash"], 0.0)
        bought = equity.iloc[1]["PortfolioValue"] - equity.iloc[1]["Cash"]
        independent_cost = ((first_value + bought) * (spread_rate + slippage_rate)
                            + impact * (first_value ** 1.5 + bought ** 1.5) / np.sqrt(1000))
        self.assertAlmostEqual(equity.iloc[1]["Costs"], independent_cost)
        self.assertAlmostEqual(equity.iloc[1]["PortfolioValue"], first_value - independent_cost)
        self.assertAlmostEqual(bought, 790.5095617442194, places=10)
        self.assertAlmostEqual(weights.iloc[1]["B"], 1.0)


if __name__ == "__main__":
    unittest.main()
