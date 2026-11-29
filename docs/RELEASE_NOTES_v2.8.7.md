# RiskOptima v2.8.7 release notes

- `run_cppi`, `bt_mix`, `floor_allocator`, and `drawdown_allocator` match periods and scenario columns by label. Permuted inputs align automatically. Missing, extra, and duplicate labels raise explicit errors. Datetime and period-indexed histories run chronologically.
- CPPI preserves its period-start allocation and period-end wealth convention. A safe-return Series supplies one return per period across scenarios. The default cash return remains the nominal annual rate divided by 12. Provide safe returns directly when using other frequencies.
- `bt_mix(..., point_in_time=True)` calls a custom allocator with copies of the completed returns and the current period label as `date`. The callback returns a Series of scenario weights. The default batch interface continues to pass complete return frames to the allocator.
- Protection allocations use prior wealth. A floor allocator's zero-coupon quotes must also be available before the corresponding period's return. Notebook 09 demonstrates date alignment and period-start allocation with synthetic returns.

[Backtest conventions](adr/0007-allocation-backtest-timing.md) · [Numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md)
