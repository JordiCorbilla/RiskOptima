# RiskOptima 2.8.11

[Notebook 19](../19-portfolio_optimization_diagnostics.ipynb) demonstrates all three changes with synthetic data.

- Minimum variance and maximum Sharpe now require the factor exposures and metadata needed to enforce requested limits. Missing or blank classifications and nonfinite loadings raise errors. Explicitly opting into missing factor columns with `allow_missing_factors=True` issues a warning and records skipped limits. A factor table is still required.
- With `return_result=True`, inspect `result.diagnostics["constraint_checks"]` for factor, sector, asset-class and turnover checks. Slack is the distance to the nearer bound. A distance within 1e-8 is reported as binding.
- Gross turnover counts purchases and sales on the union of previous and current holdings. Supply a complete account snapshot. An absent previous weight means zero, and removed positions close in full. The liquidation component is available as `result.active_constraints["liquidation_turnover"]`.
- Tracking error contributions include benchmark-only assets. Supply covariance covering both portfolios. Identical portfolios still have undefined marginal volatility and raise an error.

The [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md) records the analytical examples. Factor date cutoffs, backtest metadata and credit migration validation remain under review.
