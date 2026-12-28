from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskoptima.risk import (
    StressScenario,
    component_volatility_contribution,
    factor_risk_contribution,
    run_stress_scenario,
)


def main():
    weights = pd.Series({"Equity": 0.55, "Duration": 0.25, "Gold": 0.20})
    cov = pd.DataFrame(
        [[0.040, -0.006, 0.004], [-0.006, 0.012, 0.002], [0.004, 0.002, 0.030]],
        index=weights.index,
        columns=weights.index,
    )
    exposures = pd.DataFrame({"equity": [1.0, -0.2, 0.1], "duration": [0.0, 1.0, 0.1]}, index=weights.index)
    factor_cov = pd.DataFrame([[0.035, -0.005], [-0.005, 0.010]], index=["equity", "duration"], columns=["equity", "duration"])

    print(component_volatility_contribution(weights, cov))
    print(factor_risk_contribution(weights, exposures, factor_cov))

    holdings = pd.Series({"Equity": 100.0, "Duration": 80.0, "Gold": 50.0})
    prices = pd.Series({"Equity": 100.0, "Duration": 95.0, "Gold": 120.0})
    # Apply the direct gold move first, then the equity shock to all three positions.
    scenario = StressScenario("risk_off", price_shocks={"Gold": 0.06}, factor_shocks={"equity": -0.15})
    result = run_stress_scenario(holdings, prices, scenario, exposures)
    values = holdings * prices
    print(pd.DataFrame({"Base (USD)": values, "P&L (USD)": result.asset_pnl,
                        "Stressed (USD)": values + result.asset_pnl}).round(2))
    print(f"Portfolio change {result.pnl:,.2f} USD ({result.pnl_pct:.2%})")
    # Equity loses 1,500, duration gains 228 and gold gains 264.60.
    assert abs(result.pnl - (-1500 + 228 + 264.60)) < 1e-10
    assert abs(result.stressed_value - result.base_value - result.asset_pnl.sum()) < 1e-10


if __name__ == "__main__":
    if __package__:
        from .fund_portfolio import print_case
    else:
        from fund_portfolio import print_case

    print_case(13)

    main()
