# ADR 0008 — Cash-aware rebalancing

## Context

Portfolio optimizers return target weights. Turning them into trades requires a holdings and cash snapshot, prices, lot sizes, trade thresholds and fees. In the event backtest, orders previously consumed target cash before fees and slippage were deducted.

## Decision

`riskoptima.optim.plan_rebalance` accepts labeled positions, prices and targets for a long-only portfolio in one currency. It uses integer buy and sell lots and per-side order indicators. Constraints enforce long-only holdings, a minimum order value, cash after fees, and each asset's weight band on post-cost NAV. Per-order fixed fees and proportional costs are minimized first. Traded notional breaks fee ties. Exact targets with discrete lots can be infeasible.

The event backtest keeps fractional fills and its existing scheduled rebalance API. For a nonnegative cash and holdings state targeting nonnegative positions, sells fund buys, and buys are proportionally reduced when necessary. The model recalculates spread, impact and slippage on the filled orders using prior ADV. The engine defers a rebalance if even the sell orders would exceed available cash after their own proceeds. Strategies with short positions retain signed accounting.

## Consequences

Executable orders depend on the supplied snapshot and modeled costs. The planner models fixed and proportional fees. Taxes, market impact, FX, settlement delays and broker routing are outside this contract. The backtest models spread, impact and slippage separately since its existing cost function need not be linear in traded notional.
