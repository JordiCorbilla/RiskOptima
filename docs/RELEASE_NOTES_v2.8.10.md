# RiskOptima 2.8.10

## Results that can change

- CDaR, EDaR and RLDaR now minimize positive drawdown losses. In a 40-session example, each method chooses a flat asset over one that loses 20% and stays underwater.
- The starting balance counts as a peak in legacy and modular drawdowns. A 20% opening decline shows a 20% drawdown immediately. Total capital loss produces a 100% drawdown.
- Sortino uses root mean squared shortfall across the full sample. The reporting default is 252 periods per year. The legacy method uses its configured trading-day count, initially 260, and retains its zero result when no downside occurs.
- Scenario analysis rejects missing or non-finite exposures for shocked factors, ambiguous labels and non-finite position inputs. Supply a zero loading for a position known to be neutral. An absent loading requires review.
- Rebalancing retries infeasible solves without HiGHS presolve. Mixed fixed and proportional fees could otherwise cause a valid whole-share trade to be rejected. The constraints and tolerances are unchanged. [Notebook 15](../15-cash_aware_portfolio_rebalancing.ipynb) demonstrates the cash boundary.

## Reproducing the changes

[Notebook 09](../09-portfolio_sophistication_report_demo.ipynb) compares drawdown paths and verifies the Sortino denominator. [Notebook 13](../13-institutional_risk_engine_demo.ipynb) demonstrates simultaneous direct and factor shocks with a reconciliation to portfolio P&L. Both use synthetic data and can run offline.

Run `python examples/example_risk_attribution_scenarios.py` for a standalone stress example. See [ADR 0010](adr/0010-downside-and-stress-accounting.md) for mathematical conventions and [the validation ledger](NUMERICAL_VALIDATION_LEDGER.md) for reference results.
