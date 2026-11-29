# RiskOptima v2.8.8

## Portfolio rebalancing

`riskoptima.optim.plan_rebalance` converts a holdings and cash snapshot into signed buy and sell quantities. It minimizes estimated fixed and proportional fees inside post-cost allocation bands while respecting lot sizes, minimum order values and a cash reserve. Pass `allow_sells=False` to use available cash for buys only. The result includes orders, fees, allocation drift, turnover and remaining cash. Infeasible requests raise `ValueError`.

The [cash-aware rebalancing notebook](../15-cash_aware_portfolio_rebalancing.ipynb) demonstrates three choices using synthetic data. It reconciles orders, costs, closing positions and cash.

## Backtest accounting

The event backtest now scales long-only buys when the full size would overdraw cash after costs and slippage. Filled sizes, turnover and NAV can change for affected runs. Output schemas and strategy signatures are preserved.

See the [rebalancing decision](adr/0008-cash-aware-rebalancing.md) and [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md) for model limits and reference calculations.
