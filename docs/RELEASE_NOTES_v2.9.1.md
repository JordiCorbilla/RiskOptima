# RiskOptima 2.9.1

[Notebook 17](../17-tax_lots_fx_and_execution.ipynb) follows a two-currency
rebalance through partial execution. The existing planner and policy
comparison retain their signatures.

- Use `riskoptima.optim.plan_lot_rebalance` to size orders with commissions,
  FX conversion costs and explicit acquisition lots. Supply base-currency
  unit basis, local price and base currency per unit of local currency.
- Pick `fifo` or `highest_cost`. Check the proposed lot IDs before trading.
  A difference in estimated gain does not measure tax savings.
- Use `riskoptima.optim.reconcile_fills` with all executions since the plan.
  Each execution has a unique index, signed quantity and actual fees in base
  currency. Use the original plan for each update. Review remaining quantities,
  closing lots, cash, reserve shortfall and value at the original marks.

See [ADR 0013](adr/0013-lots-and-execution.md) for assumptions. Platform
tests pinned to a 2.8 version prefix still need a downstream update.
