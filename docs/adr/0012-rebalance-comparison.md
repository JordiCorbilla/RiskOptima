# ADR 0012 — Comparing rebalancing policies

Use the same account, reserve, cost schedule and target bands for all
alternatives. Keep a marked hold baseline even when it breaches policy.
An infeasible trade has no orders or estimated metrics. Invalid inputs
and optimization failures propagate to the caller.

Rank compliant alternatives by modeled fees, then gross turnover, then
hold, buys only and unrestricted long-only trading. Report volatility and
tracking error separately. There is no assumed monetary value for risk
reduction. Cash has zero variance and the remaining unallocated target
weight is cash. Both risk measures use annual decimal return covariance.
This single-currency snapshot excludes tax lots, execution timing and FX.
