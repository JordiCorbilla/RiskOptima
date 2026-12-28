# ADR 0013 — Lot matching and execution accounting

Use one base-currency cash balance. Quote exchange rates as base units per
local currency unit. Convert each price at the supplied snapshot rate and
apply proportional FX charges only to foreign notional. Add these charges
to the existing cost objective before whole-lot optimization. Charge the
fixed commission once per planned order.

Choose lots after sizing. FIFO uses acquisition time. Highest cost uses
descending historical base-currency unit basis, then acquisition time.
Input order breaks remaining ties. Sales use the asset's average net
execution price. Each purchase creates a new lot with actual fees in basis.
The caller must confirm the broker followed the selected lot instructions.

Recompute each report from the opening account and cumulative executions.
Use the initial marks to separate trading effects from revaluation. Keep
negative cash visible and report reserve shortfalls. The model excludes
settlement timing, multiple cash balances, taxes and jurisdictional rules.
