# RiskOptima v2.8.6 release notes

- The earnings straddle example aligns timezone-aware earnings dates to the provider's exchange-local price sessions. It keeps exact calendar-day offsets and skips unavailable target quotes and windows that cross a reported stock split.
- `RiskOptima.straddle_backtester()` retains its plotting workflow and default return value. Pass `return_trades=True` to inspect the dated estimates. Set `premium_fraction` to change the assumed entry premium from the 5% default. The chart reports net payoff per share under an expiry-at-exit assumption.
- Notebook 02 enforces its stated limits on both sets of optimized weights. Notebook 06 explains the earnings payoff estimate and displays its dated table.

The historical earnings calendar supplies event dates. Verification of when those dates became public, historical option premiums and contract-level execution remains outside this example. [Straddle conventions](adr/0006-earnings-straddle-estimate.md) · [Numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md)
