# RiskOptima 2.9.2

The market risk dashboard and portfolio comparison now share one calculation for annual growth, population volatility, Sharpe, Sortino and drawdown. Existing result fields and units remain stable. A 1% drawdown appears as -0.01 in market risk and 1 in the comparison table.

Platform integration tests exercise labelled weights, the opening wealth peak, tail losses and singular regressions against the pinned wheel. Invalid data no longer selects a different market risk calculation in the Platform adapter.

## Try the GBP examples

Run the notebooks from the repository. Each ends with an eleven-fund case using two common simulated shocks and fund-specific residuals. The shared [scenario](../examples/fund_portfolio.py) uses equal initial weights and GBP 100,000 by default. The 2045 equity fraction is an assumption. No live prices or account data are required.

For a local allocation, create Personal-Portfolio/weights.csv with columns fund,snapshot_weight,allocation_pct. Use each label from FUNDS once. Supply non-negative relative weights or fill every percentage with a total of 100. Blank percentages select the historical snapshot. Run the following from the repository root.

```python
from examples.fund_portfolio import case_study
print(case_study(16, "Personal-Portfolio/weights.csv", gbp=100_000))
```

For scripts, set RISKOPTIMA_WEIGHTS to the CSV path and RISKOPTIMA_GBP to the scenario amount. The Streamlit dashboard accepts the CSV directly. Keep personal notebook outputs in the ignored folder. The drift example restores the starting mix, assumes fractional trading and reserves costs separately. Actual orders need confirmed positions, policy targets, prices and dealing terms.
