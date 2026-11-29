# ADR 0007 — Portfolio allocation alignment and timing

**Status** Accepted for 2.8.7

## Decision

- Require unique, matching period and scenario labels. Align companion data and allocator outputs to the reference axes before arithmetic. Chronologically sort datetime and period indexes. Other indexes follow the reference input's declared row order.
- Calculate CPPI exposure from the existing wealth and floor before applying the current risky and safe returns. Update a running peak for the next period. Keep the legacy monthly cash fallback and return fields. Wealth at zero stays zero.
- Share the period-start calculation with the floor and drawdown allocators. Treat each dated zero-coupon quote as an input available at that period's start. A loss between rebalances can leave wealth below the floor.
- Preserve the batch allocator interface. Offer a point-in-time callback through `bt_mix(..., point_in_time=True)`, with completed rows only and the current period label as `date`. The callback receives caller settings unchanged. Callers control the provenance of settings and external state.

[Perold and Sharpe, Dynamic Strategies for Asset Allocation](https://www.tandfonline.com/doi/abs/10.2469/faj.v51.n1.1871)
