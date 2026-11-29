# ADR 0009 — Absolute backtest weights and SMA reporting

## Context

The event engine normalizes nonzero weights to express relative allocations. A long-only strategy using those weights to represent fractions of NAV could unintentionally deploy the full balance. The legacy SMA plot compounds weighted returns from individual closed trades. Overlapping exposures can cause that index to diverge from funded equity.

## Decision

Keep normalized targets as the default. In absolute mode, validate labels and long-only weights, treat omitted assets as zero, and allocate the residual pre-cost value to cash. On a missing quote, freeze the affected holding and scale tradable targets down if necessary to leave room for the intended cash allocation. The existing funding check sizes affordable long-only purchases after costs and slippage. Post-cost cash and weights follow from executed trades.

Label the recursive legacy statistic as a closed-trade index. Existing trade columns, compound arithmetic, and callable names are preserved. Document the chart's replacement for equity analysis and use next-close fills in the notebook. The SMA examples operate on daily closes. A closing observation provides no ordering for intraday stop and profit touches.

## Consequences

Absolute targets can retain cash for portfolio weights below one, including a full cash position. The engine assumes cash earns zero interest. Fees and unavailable prices can prevent exact post-trade allocations. The legacy weighted trade log remains suitable for inspecting each completed trade, and the funded engine provides daily mark-to-market equity.
