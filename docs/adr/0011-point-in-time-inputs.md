# ADR 0011 — Use availability at the decision boundary

## Decision

For a single published series, retain one row per observation, using the latest
revision available strictly before the decision. A tie at the decision time
waits until the next decision, consistent with price history. Reject ambiguous
duplicate releases. Preserve source fields and missing revised values. Keep
time zones consistent. Remove DataFrame attributes from strategy histories
because they can describe the entire sample.

Use the latest date with a finite asset return as the factor sample ceiling.
Keep earlier factor history for compatibility and fit each regression on
complete overlapping observations.

## Limits

Observation dates alone cannot establish publication time. Callers supply
timestamped vintages and must select them before fitting. For separate series
select each independently. Use a common date convention for both return frames.
The engine cannot control information a strategy imports from external sources.
