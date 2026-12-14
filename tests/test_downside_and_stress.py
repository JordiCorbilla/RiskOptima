"""Independent wealth, tail selection, downside risk and stress references."""

import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima import RiskOptima, build_market_risk_report, build_portfolio_sophistication_report
from riskoptima.risk import StressScenario, run_scenario_set, run_stress_scenario


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("loss_day", [0, 1])
def test_drawdown_objectives_prefer_flat_path_to_persistent_loss(reverse, loss_day):
    returns = pd.DataFrame({"flat": np.zeros(40), "loss": np.zeros(40)})
    returns.loc[loss_day, "loss"] = -.2
    if reverse:
        returns = returns.iloc[:, ::-1]
    report = build_portfolio_sophistication_report(returns, methods=["CDaR", "EDaR", "RLDaR", "MDD", "1N"])
    weights = report.metrics["weights"]
    np.testing.assert_allclose(weights.loc["loss"].to_numpy(), [0, 0, 0, 0, .5], rtol=0, atol=1e-10)
    np.testing.assert_allclose(report.metrics["wealth"].iloc[-1], [100, 100, 100, 100, 90], rtol=0, atol=1e-8)


def test_return_tail_objectives_still_minimize_losses():
    returns = pd.DataFrame({"flat": np.zeros(40), "loss": np.full(40, -.01)})
    report = build_portfolio_sophistication_report(returns, methods=["CVaR", "EVaR", "RLVaR"])
    np.testing.assert_allclose(report.metrics["weights"].loc["flat"], 1, rtol=0, atol=1e-10)


@pytest.mark.parametrize("first", [-.2, -1.0])
def test_opening_drawdown_and_total_loss(first):
    returns = pd.Series([first, .05, .10])
    market = build_market_risk_report(returns).metrics
    table = build_portfolio_sophistication_report(
        pd.DataFrame({"A": returns, "B": returns}), methods=["1N"], initial_value=257,
    ).metrics["performance_table"]
    expected = [-.2, -.16, -.076] if first == -.2 else [-1.] * 3
    np.testing.assert_allclose(market["rolling_drawdown"], expected, rtol=0, atol=1e-12)
    assert market["max_drawdown"] == pytest.approx(first, abs=1e-12, rel=0)
    assert table.loc["Max Drawdown [%]", "1N"] == pytest.approx(-100 * first, abs=1e-12, rel=0)
    legacy = RiskOptima.drawdown(returns)
    np.testing.assert_allclose(legacy["Previous Peak"], 1000, rtol=0, atol=1e-12)
    np.testing.assert_allclose(legacy["Drawdown"], expected, rtol=0, atol=1e-12)


@given(st.lists(st.integers(min_value=-100, max_value=70), min_size=2, max_size=30))
@settings(max_examples=40, deadline=None)
def test_drawdowns_match_decimal_high_water_marks(changes):
    wealth = peak = Decimal(100)
    expected = []
    for percent in changes:
        wealth *= 1 + Decimal(percent) / 100
        peak = max(peak, wealth)
        expected.append(float(wealth / peak - 1))
    actual = RiskOptima.drawdown(pd.Series(changes) / 100)
    np.testing.assert_allclose(actual["Drawdown"], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("annual_rate", [0., .04])
def test_sortino_matches_full_sample_downside_deviation(annual_rate):
    periods = RiskOptima.get_trading_days()
    data = pd.Series([.02, -.01, .02, -.01])
    excess = [r - ((1 + annual_rate) ** (1 / periods) - 1) for r in data]
    rms = math.sqrt(sum(x ** 2 for x in excess if x < 0) / len(data))
    expected = math.sqrt(periods) * sum(excess) / len(data) / rms
    config = {"risk_free_rate": annual_rate, "periods_per_year": periods}
    market = build_market_risk_report(data, **config)
    table = build_portfolio_sophistication_report(pd.DataFrame({"A": data, "B": data}), methods=["1N"], **config)
    values = [market.metrics["sortino"], table.metrics["performance_table"].loc["Sortino Ratio", "1N"],
              RiskOptima.sortino_ratio(data, annual_rate)]
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)


def test_no_downside_retains_legacy_zero_and_report_undefined():
    data = pd.Series([.01, .02])
    assert RiskOptima.sortino_ratio(data, 0.) == 0.
    assert np.isnan(build_market_risk_report(data).metrics["sortino"])
    report = build_portfolio_sophistication_report(pd.DataFrame({"A": data, "B": data}), methods=["1N"])
    assert np.isnan(report.metrics["performance_table"].loc["Sortino Ratio", "1N"])


@pytest.mark.parametrize("bad", [None, np.inf, -np.inf])
def test_missing_exposure_cannot_erase_a_holding(bad):
    scenario = StressScenario("market", factor_shocks={"M": -.1})
    exposures = pd.DataFrame({"M": [1., bad]}, index=["A", "B"])
    if bad is None:
        exposures = exposures.drop("B")
    with pytest.raises(ValueError, match="exposures.*M.*B"):
        run_scenario_set({"A": 1, "B": 1}, {"A": 100, "B": 100}, [scenario], exposures)


def test_zero_exposure_is_distinct_from_missing():
    exposures = pd.DataFrame({"M": [0., 1.], "unused": [np.nan, np.nan]}, index=["B", "A"])
    scenario = StressScenario("market", factor_shocks={"M": -.1})
    result = run_stress_scenario({"A": 1, "B": 1}, {"B": 100, "A": 100}, scenario, exposures)
    assert (result.base_value, result.stressed_value, result.pnl) == (200, 190, -10)
    assert result.asset_pnl.to_dict() == {"A": -10., "B": 0.}


@given(st.integers(-100, 100), st.integers(-50, 50), st.integers(-30, 30))
@settings(max_examples=35, deadline=None)
def test_combined_shocks_reconcile_under_permutations(quantity, direct, factor):
    scenario = StressScenario("combined", price_shocks={"A": direct / 100}, factor_shocks={"M": factor / 100})
    exposures = pd.DataFrame({"M": [-.5, 1.]}, index=["B", "A"])
    result = run_stress_scenario({"A": quantity, "B": 10}, {"B": 25, "A": 100}, scenario, exposures)
    first = Decimal(quantity) * ((100 + direct) * (1 + Decimal(factor) / 100) - 100)
    second = -Decimal(250) * factor / 200
    np.testing.assert_allclose(result.asset_pnl, [float(first), float(second)], rtol=0, atol=1e-10)
    assert result.pnl == pytest.approx(float(first + second), rel=0, abs=1e-10)
    assert result.stressed_value - result.base_value == pytest.approx(result.pnl, rel=0, abs=1e-10)


@pytest.mark.parametrize("holdings, prices, scenario", [
    ({"A": np.nan}, {"A": 100}, StressScenario("bad")),
    ({"A": 1}, {"A": np.inf}, StressScenario("bad")),
    ({"A": 1}, {"A": 100}, StressScenario("bad", price_shocks={"A": np.nan})),
    ({"A": 1}, {"A": 100}, StressScenario("bad", factor_shocks={"M": np.inf})),
    (pd.Series([1., 2.], index=["A", "A"]), {"A": 100}, StressScenario("bad")),
])
def test_invalid_scenario_inputs_raise(holdings, prices, scenario):
    with pytest.raises(ValueError, match="finite|unique"):
        run_stress_scenario(holdings, prices, scenario, pd.DataFrame({"M": [1.]}, index=["A"]))
