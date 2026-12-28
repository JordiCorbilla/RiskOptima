# RiskOptima 3.0 roadmap

## Phase 1 — numerical integrity

v2.8.2 corrects Merton pricing, event-time access, financial ML validation, covariance and optimization contracts, implied-volatility diagnostics, Markov posteriors, and empirical expected shortfall. The regression suite uses analytical fixtures, QuantLib and Hypothesis. The ledger and coverage floors provide acceptance criteria for future changes. Phase 1 keeps existing entry points and the MIT licence.

| Evidence | Purpose |
| --- | --- |
| [Numerical audit](audit/NUMERICAL_AUDIT.md) | Financial contracts, fixes and remaining validation gaps |
| [Architecture audit](audit/ARCHITECTURE_AUDIT.md) | API inventory, ownership, notebook runs and Platform compatibility |
| [Coverage baseline](audit/COVERAGE_BASELINE.md) | Exact baseline counts, warnings, CI floors and performance |
| [Validation ledger](audit/VALIDATION_LEDGER.md) | Independently reproduced prices, probabilities, weights, and risk measures |
| [v2.8.2 release notes](RELEASE_NOTES_v2.8.2.md) | Upgrading and reading corrected outputs |

## Phase 2 — consolidate with compatibility tests

1. Add representative legacy and Platform caller fixtures. Audit scalar versus array option inputs, rate and Greek reporting units, and the 260 versus 252 trading-day convention.
2. Make legacy quantitative methods delegate to validated modular kernels where contracts agree. Use explicit deprecations and migration examples where callers rely on differences. Replace legacy normalized sampling bounds only after specifying the intended portfolio constraints and testing callers.
3. Separate package imports from vendor adapters and plotting. Introduce timestamp and data provenance at the input boundary. Test the legacy SMA and event backtest together for signal time, next executable quote, and intrabar behavior.
4. Fixed-parameter HMM inference, extreme emission and Merton tail checks, and Heston and SABR reference validation are complete. See the numerical validation ledger for remaining approximation limits.
5. Increase legacy branch coverage based on decision impact. The legacy portfolio Monte Carlo and earnings straddle workflows have offline payoff and data-handling regressions. Raise coverage floors only after new coverage is reproducible across supported Python versions.


[v2.8.3](RELEASE_NOTES_v2.8.3.md) ships the completed compatibility, backtesting and filtering work.
[v2.8.4](RELEASE_NOTES_v2.8.4.md) contains the HMM, Merton, Heston and SABR numerical fixes.
[v2.8.5](RELEASE_NOTES_v2.8.5.md) contains the VIX timing and portfolio Monte Carlo fixes.
[v2.8.6](RELEASE_NOTES_v2.8.6.md) covers the legacy earnings straddle estimate.
[v2.8.7](RELEASE_NOTES_v2.8.7.md) covers legacy allocation alignment and period-start timing.
[v2.8.8](RELEASE_NOTES_v2.8.8.md) adds cash-aware rebalancing and reconciles backtest trades with fees and slippage.
[v2.8.9](RELEASE_NOTES_v2.8.9.md) adds explicit backtest cash allocations and distinguishes the legacy SMA trade index from funded portfolio equity.
[v2.8.10](RELEASE_NOTES_v2.8.10.md) corrects drawdown objectives, opening losses, downside deviation and stress aggregation.

The [development ledger](DEVELOPMENT_LEDGER.md) tracks the current checkpoint.
The [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md) records new
reference results after v2.8.2.

## Proposed checkpoints before 3.0

| Target | Acceptance example |
| --- | --- |
| [2.8.11](RELEASE_NOTES_v2.8.11.md) completed | Reject requested factor, sector and asset-class limits when required inputs are missing. Include liquidated and benchmark-only holdings in turnover and tracking error. Show binding limits and independently calculated exposures in Notebook 19. |
| [2.8.12](RELEASE_NOTES_v2.8.12.md) implemented | Append future factor observations and verify that historical estimates stay unchanged. Show how publication delays and metadata affect walk-forward evaluation in Notebook 18. |
| [2.9.0](RELEASE_NOTES_v2.9.0.md) implemented | Compare no trade, cash-only and cost-constrained orders using the same prices, cash and reserve. Show changes in drift, risk and cost in Notebook 16. |
| [2.9.1](RELEASE_NOTES_v2.9.1.md) implemented | Reconcile lots, FX, commissions and executed trades to ending holdings and cash in Notebook 17. |
| 2.9.2 | [Shared report calculations and Platform contract checks](RELEASE_NOTES_v2.9.2.md) completed. |
| [3.0.0rc1](RELEASE_NOTES_v3.0.0rc1.md) | Local candidate and Platform checks complete. RC1 passed CI and was published as a pre-release. |
| [3.0.0](RELEASE_NOTES_v3.0.0.md) | Installed wheel verification, [portfolio decision report](../20-portfolio_decision_report.ipynb) and explicit [example inputs](PORTFOLIO_EXAMPLES.md). |

[Notebook 19](../19-portfolio_optimization_diagnostics.ipynb) and [Notebook 18](../18-point_in_time_walk_forward.ipynb) are available. [Notebook 16](../16-portfolio_rebalance_decision.ipynb) covers the rebalancing comparison. [Notebook 17](../17-tax_lots_fx_and_execution.ipynb) covers lot instructions, currency conversion and partial fills.

## Phase 3 — release readiness

- Confirm the compatibility matrix against the supported Python versions and the 3.0 release candidate wheel installed in RiskOptima Platform. Compare Portfolio, options, regime, curve, and risk outputs at the interface boundaries.
- Verify pinned examples, offline data fixtures, notebook execution and published documentation. Record any intentional numerical differences in the ledger and migration guide.
- Review public deprecations and hold a separate release decision after the correctness and downstream gates pass.
