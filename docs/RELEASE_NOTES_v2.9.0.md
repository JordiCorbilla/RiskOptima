# RiskOptima 2.9.0

Use `riskoptima.optim.compare_rebalance_options` with the same positions,
prices and trading assumptions as `plan_rebalance`, plus labeled annual
covariance. The original planner remains available.

[Notebook 16](../16-portfolio_rebalance_decision.ipynb) walks through
sale-funded and contribution-funded trades. Read `summary` for feasibility,
fees, turnover, drift and risk. Inspect `selected_plan.orders` only after
checking that `selected_plan` is present. A compliant hold has an empty
order list. No feasible alternative returns `None` for the selection.

Selection minimizes modeled fees within policy. Compare risk separately.
Taxes, FX, execution prices and market impact are outside this model.

Platform integrations that check for the literal 2.8 version prefix will
need to recognize 2.9.0. The downstream test at 4c30d162 still enforces
that prefix. See the [development ledger](DEVELOPMENT_LEDGER.md).
