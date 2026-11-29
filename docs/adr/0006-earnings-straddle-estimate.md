# ADR 0006 — Earnings straddle payoff estimate

**Status** Accepted for 2.8.6

## Decision

- Preserve the four positional inputs, calendar-day windows and plotting workflow. Keep the default `None` return and offer the dated result table with `return_trades=True`.
- Use exchange-local session dates. Convert aware earnings timestamps to the price index's timezone before selecting the event date, and apply calendar offsets to date labels. Deduplicate earnings events on the same date. Require a valid positive close on each target date and skip reported splits after entry through exit. A zero offset selects the event-day close as a daily proxy.
- Request the provider's `Close` with automatic dividend adjustment disabled. Use the entry close as the strike and the exit close as hypothetical expiry settlement. The two intrinsic legs sum to the absolute price move. Subtract the assumed entry premium per share, which defaults to 5% of the entry close.

## Scope

Historical option quotes, contract expiration calendars, deliverable adjustments, and provider announcement and revision times are outside the estimate. A zero offset has no intraday ordering guarantee.

[Options Industry Council long straddle payoff](https://www.optionseducation.org/strategies/all-strategies/long-straddle)
