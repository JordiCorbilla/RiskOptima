# RiskOptima v2.8.9

## Explicit cash allocations in backtests

Pass `BacktestConfig(target_weight_mode="absolute")` to size positions against pre-trade portfolio value. For example, a strategy that returns `{"A": 0.25}` as a pandas Series allocates 25% to A and leaves 75% for cash before transaction costs. The mode is available from `run_backtest` and as a keyword on `RiskOptima.run_backtest_daily`. Absolute targets accept nonnegative, finite weights with a sum at most one and labels present in the price table.

The default `"normalize"` retains relative allocation semantics. With missing execution quotes, frozen holdings can limit purchases and prevent a cash target from being reached. Fees are deducted from cash. The resulting post-cost weights can differ from the input weights.

## SMA reporting

The legacy SMA plot labels its cumulative weighted trade measure as a closed-trade index. It still compounds the same closed-trade returns. Use the `PortfolioValue` series from the funded backtest to measure portfolio equity. [Notebook 05](../05-portfolio_sma_strategy.ipynb) compares the two on synthetic closes and passes `execution="next_close"` in the live examples. Existing SMA method defaults continue to use `"same_close"`.

See [the execution decision](adr/0009-backtest-cash-targets.md) and [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md) for the accounting conventions and tests.
