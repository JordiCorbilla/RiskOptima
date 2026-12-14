# ADR 0010 — Downside risk and stress accounting

## Context

The portfolio comparison passed positive drawdown losses into functions that negated their inputs. A losing asset could receive the highest allocation even when a flat alternative was available. Three paths also disagreed about downside deviation. Missing factor rows could become missing stressed values and disappear from the aggregate.

## Decision

Use a common wealth path with the starting balance included in the running peak. Preserve the original dates. A loss of all capital leaves wealth at zero and drawdown at −100%. Market and legacy drawdown paths show negative declines. Portfolio comparison tables show their positive magnitudes in percent.

Tail functions consume positive losses. Negate simple returns once at the return objective boundary. Use peak-relative drawdown magnitudes directly for CDaR, EDaR and the drawdown term of RLDaR. EDaR retains the existing finite entropic grid. RLDaR remains a proxy combining tail drawdown and one quarter of maximum drawdown.

Convert the annual risk-free rate to a compounded per-period hurdle. Compute Sortino as the mean excess return divided by the root mean square of negative excess returns, with above-target periods contributing zeros, then scale by the square root of the annual frequency. The reports return NaN at zero downside. The legacy method preserves its documented zero and configured trading-day count.

Apply direct shocks first. Multiply each resulting value by one plus the sum of its factor exposures times the corresponding factor shocks. Require finite, uniquely labeled inputs for held assets and every shocked factor. An explicit zero loading indicates neutrality. Sum P&L across individual positions.

## Consequences

Historical allocations and performance summaries can change. Existing public signatures and output schemas are preserved. Missing exposure errors identify the affected factor and assets. Numerical examples and tolerances appear in the [validation ledger](../NUMERICAL_VALIDATION_LEDGER.md).
