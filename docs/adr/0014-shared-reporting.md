# 0014 Shared report calculations

Accepted for 2.9.2.

Both reporting interfaces require the same return path statistics but expose different units. Use one internal summary in risk/_performance.py with effective periodic hurdles, population volatility, full-sample downside RMS and an opening wealth peak. Convert units only at the reporting boundary. Preserve legacy conventions outside these reports.

Platform consumes the pinned package and propagates invalid inputs. A fallback with different conventions could turn a validation error into a plausible number. Keep independent scalar references and downstream contract tests to detect drift.
