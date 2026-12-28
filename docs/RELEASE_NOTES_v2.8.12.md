# RiskOptima 2.8.12

- Use `riskoptima.backtest.as_of_observations(releases, decision_time)` to
  reconstruct a single series with `observed_at` and `available_at` timestamps.
  [Notebook 18](../18-point_in_time_walk_forward.ipynb) demonstrates publication
  delays and revisions. The helper requires a real release history.
- Strategy price histories drop arbitrary DataFrame attributes. Move any
  required static configuration into the strategy constructor.
- Factor covariance excludes dates beyond the last nonempty asset date.
  Earlier factor observations remain eligible. Estimates may change when
  callers supply extended histories.
- Credit transition rows must sum to one within 1e-8 absolute error. Review
  rounded input probabilities if validation fails. No automatic normalization
  is applied by the validator.

See the [validation ledger](NUMERICAL_VALIDATION_LEDGER.md) for numerical checks.
