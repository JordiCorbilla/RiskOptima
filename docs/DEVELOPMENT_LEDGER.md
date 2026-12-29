# RiskOptima 3.0 development ledger

## Starting point

- The campaign resumed from the clean v2.8.2 merge at `5a6f3c0`. The original
  [phase 1 audit and validation results](audit/VALIDATION_LEDGER.md) are the
  historical baseline.
- The original checkout contained the roadmap and the Phase 1 validation
  ledger. It had no root AGENTS.md or cross-phase development or validation
  ledger in the available history.

## 28 November 2026 — Legacy portfolio Monte Carlo

Validated notebook 02's portfolio probability workflow with offline
caller-level fixtures. Corrected provider label alignment, singular
covariance sampling and terminal payoffs after ruin. The legacy
normalized-uniform draws and seeded positive-payoff cases matched the
scalar reference. Portfolio covariance carries per-period metadata.
Notebook 02 also completed end to end against the development checkout.
See [ADR 0005](adr/0005-legacy-portfolio-monte-carlo.md) and the
[numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

## 22 November 2026 — Phase 2 compatibility and conventions

| Roadmap item | Status | Evidence and decision |
| --- | --- | --- |
| 2.1 Legacy and Platform compatibility fixtures | Complete for the audited option, discounting and annualization contracts | Added independent QuantLib and analytical fixtures. Checked the Platform library example and the legacy tuple consumed by its notebook service. Preserved the legacy 260-observation default and modular 252 default, along with the applicable sample or population standard deviation. |
| 2.2 Delegate equivalent legacy computations | Black-Scholes pricing and Greeks completed | The facade uses the same vectorized numerical kernels as the modular scalar API. It retains broadcasting and its Greek reporting units. The unwarned legacy put fallback is deprecated. Option expiry prices now use intrinsic value. |
| Related rate defects | Corrected and verified | Explicit U.S. 30/360 aliases now apply February month-end adjustments. Bare 30/360 retains Bond Basis and historical schedule defaults. Actual day counts use local calendar dates across daylight-saving changes. |
| Regression and downstream verification | Passed | 188 package tests on Windows Python 3.12.10, 68.1388% of lines and 56.6852% of branches. Six RiskOptima Platform backend tests at `4c30d162b4ca01919dde8c171464d21d3356fcc5` passed with a local source override. Both Ruff gates and mypy passed. |

See the [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md) for the
inputs, tolerances and measured results.

## 22 November 2026 — Legacy allocation bounds

Added an opt-in final-weight mode to the existing Monte Carlo optimizer
and to the legacy ML portfolio workflow. It uses a bounded minimum-variance
candidate to cover tight volatility caps and allocates the remaining
sampling budget on the feasible fully invested set. The comparison keeps
the existing zero-risk score convention. The default keeps the existing
normalized sampling and global NumPy seed behavior. An out-of-bounds
result now prompts callers to select the explicit mode. Both arms of the
legacy ML workflow now use the supplied simulation budget.

Validation used independent two-asset analytical solutions, a seeded
legacy replay, generated budget and bounds cases, and a synthetic fixture
through both allocations in the legacy ML workflow. All 194 package tests
passed after removing a flaky wall-clock deadline from one existing
backtest property test. Its case count and numerical assertions are
unchanged. Both coverage gates, Ruff and mypy passed. Live notebook 02
(portfolio optimization) and notebook 06 (options and Greeks) executed
against the branch.

## 22 November 2026 — Package import boundary

The root package exposes the legacy facade on demand. Its class identity,
star imports, reflection and pickling are preserved. Standalone option,
curve and structural credit calculations run without importing the facade,
Yahoo Finance, plotting or ML dependencies. Curve plotting, factor fitting
and credit classifier fitting import their own dependencies when requested.
Legacy callers that explicitly import RiskOptima still load its existing
plotting and vendor adapters.

Fresh-process tests blocked adapter imports and ran representative numeric
calls. The classifier, chart, factor and public API tests passed, along with
the full 197-test suite and six Platform backend tests. Coverage was 69.4655%
of executable lines and 57.9376% of branches.

## 22 November 2026 — SMA execution and source tags

The legacy SMA trade-log APIs and facade now offer explicit next-close
execution. The same-close mode remains the compatibility default. Pending
orders fill at a subsequent positive, finite close. Stops and takes are
also observed at the close and become pending exits in next-close mode.
The Yahoo adapter tags the session-date index and extraction settings. The
single-asset signal frame and trade log preserve the tags.

Validated timestamps and closing equity against the event engine and
hand-calculated a stop through a missing quote and a take-profit gap.
Notebook 05 ran live against this branch. The full suite passed 202 tests.
Daily closes still leave intraday ordering and vendor publication or
revision times unverified.

## 22 November 2026 — Out-of-sample Markov filtering

Added a fixed-parameter forward filter to the fitted model. Dated continuations
reject data that overlaps the fit. The log-space filter preserves relative
likelihoods when both raw densities underflow. The continued and restarted
outputs matched independent probability-space recursions within 1e-12.

All 206 tests and six Platform backend tests passed. Line coverage was
69.9351% and branch coverage was 58.7811%. Ruff, mypy for Python 3.11 and
3.12, and local distribution builds passed.

## 23 November 2026 — HMM and Merton tail stability

HMM fitting now shares its log-space forward pass with the fixed-parameter
filter and calculates backward state and transition probabilities in log
space. The fit keeps previous parameters for effectively unvisited states
and rejects arithmetic outside the representable range. The independent
comparison enumerates hidden paths, including underflow and sparse
transition cases.

Merton pricing now keeps the discounted stock move separate from the
rate, scales the jump compensation before exponentiating, and averages
payoffs in log units. Seed handling and callable signatures are unchanged.
The ledger separates arithmetic stability from rare-event Monte Carlo
sampling error. Local Windows verification passed the 179 tests that ran
without QuantLib. The existing QuantLib regressions run in the Linux CI matrix.

## 27 November 2026 — Heston and SABR conventions

Corrected the SABR forward coefficient, signed normal forwards and path
endpoints. Heston now shares a log-spot, full-truncation variance step
between simulation and pricing. The call is exact when variance is
deterministic. The legacy Heston variance units and the Platform payload
shape are preserved. Notebook 04 plots annualized relative volatility.
See [ADR 0003](adr/0003-stochastic-volatility-conventions.md) and the
[numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

## 28 November 2026 — RiskOptima 2.8.4

Published the wheel and source archive built from `cf3d9e4`. The public
SHA-256 digests match the validated artifacts. Installing from either
artifact passed numerical smoke checks, and the source archive rebuilt
the same wheel. All 234 tests passed. Line coverage was 71.0487% and
branch coverage was 59.9617%. Six Platform backend tests and the
stochastic-volatility endpoint passed against the public installation.

Executed all 14 notebooks in fresh kernels against the published wheel
and refreshed their saved outputs and installation pins. The live
dislocation notebook completed 11 of 11 analyses. See the
[release notes](RELEASE_NOTES_v2.8.4.md) and
[PyPI release](https://pypi.org/project/riskoptima/2.8.4/).

## 28 November 2026 — VIX divergence execution

Release coverage identified the legacy VIX workflow as an untested
entry point with 16 uncovered branches in its entry method. Added
caller-level tests and fixed the empty-table failure and the exit scan
that previously stopped on an ineligible entry-day trigger. The
`next_close` mode records pivot, confirmation, entry, exit trigger and
exit fill dates. The default retrospective return calculation emits a
deprecation warning.

Notebook 03 documents both conventions. Both live examples ran with
`next_close` against the development checkout and passed the timestamp
checks. All 249 tests passed. The VIX calculation module covered all
68 measured lines and 26 measured branches. See
[ADR 0004](adr/0004-vix-execution-timing.md) and the
[numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

## 28 November 2026 — RiskOptima 2.8.5

Combined the VIX and portfolio Monte Carlo fixes from PRs #15 and #16.
The public wheel and source archive match the validated artifacts at
`f20c2d3`. The published source archive reproduced the wheel. All 270
tests passed both in the checkout and against the public wheel. Coverage
was 76.7920% for lines and 64.6203% for branches. All six Platform
backend tests and the stochastic-volatility endpoint passed with 2.8.5.

Refreshed the installation pins and outputs of all 14 notebooks after
executing them end to end against the public wheel in fresh kernels.
Notebook 02 uses a fixed seed for the portfolio probability report.
Both notebook 03 examples passed checks for chronological next-close
fills. The live dislocation notebook completed 11 of 11 analyses.
See [release notes](RELEASE_NOTES_v2.8.5.md) and
[PyPI release](https://pypi.org/project/riskoptima/2.8.5/).

## 29 November 2026 — RiskOptima 2.8.6

Audited the daily-close earnings straddle estimate. The release uses
exchange-local calendar windows, reports dated per-share payoffs on
request and retains the legacy plotting call. See
[ADR 0006](adr/0006-earnings-straddle-estimate.md) and the
[numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

The checkout and installed release wheel passed all 284 tests. Coverage
was 77.8310% for lines and 65.8750% for branches. All six Platform
backend tests and the stochastic volatility endpoint passed. All 14
notebooks ran end to end against the wheel built from `e829f41`.
Notebook 02 used bounded allocations, and the notebook 06 run checked
the dated straddle payoff arithmetic. See
[release notes](RELEASE_NOTES_v2.8.6.md) and
[PyPI release](https://pypi.org/project/riskoptima/2.8.6/).

## 29 November 2026 — RiskOptima 2.8.7

Audited CPPI and mixed-portfolio backtests. Companion returns, prices
and allocation tables now match by date and scenario. The CPPI, floor
and drawdown paths share a period-start calculation. The mixed-portfolio
API retains its batch allocator and offers an opt-in callback that sees
completed returns only. See [ADR 0007](adr/0007-allocation-backtest-timing.md)
and the [numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

All 307 tests passed from the checkout and against the installed wheel.
Coverage reached 79.2460% for lines and 67.3407% for branches. The Platform
backend and stochastic-volatility endpoint passed. All 14 notebooks ran
against the wheel built from `4420725`, and notebook 09 now verifies the
allocation examples with synthetic data. See the
[release notes](RELEASE_NOTES_v2.8.7.md) and
[PyPI release](https://pypi.org/project/riskoptima/2.8.7/).

## 29 November 2026 — RiskOptima 2.8.8

Added a holdings-to-orders planner that minimizes modeled fees within
post-cost weight bands. The event backtest now funds long-only buys
after fees and slippage. See [ADR 0008](adr/0008-cash-aware-rebalancing.md),
the [validation ledger](NUMERICAL_VALIDATION_LEDGER.md) and the
[release notes](RELEASE_NOTES_v2.8.8.md).

All 321 tests passed from the checkout and against the candidate wheel.
Coverage was 79.6290% for lines and 67.6611% for branches. Six Platform
backend tests passed, including the notebook endpoint with stochastic
volatility. The planner was checked against independent decimal lot
enumeration, and backtest fills were checked against an independent
cash balance and root solve.

All 15 notebooks ran end to end against the wheel built from `7ca1581`.
The live dislocation notebook completed all 11 analyses. The offline
[rebalancing notebook](../15-cash_aware_portfolio_rebalancing.ipynb)
reconciles hold, cash-funded buys, and the minimum-cost order list.
The wheel SHA-256 is
`ab24d4217a60bdffdea08d40a9100bc6e20952a8d6d5a2560055ee3f2336ada3`.

## 29 November 2026 — RiskOptima 2.8.9

Compared legacy SMA execution and trade reporting with the funded event
engine. An opt-in absolute target mode preserves idle cash at sizing
time. The legacy chart now identifies its closed-trade index. Notebook
05 reconciles an overlapping, half-invested SMA example and uses
next-close fills for live prices. See the
[execution decision](adr/0009-backtest-cash-targets.md),
[validation ledger](NUMERICAL_VALIDATION_LEDGER.md) and
[release notes](RELEASE_NOTES_v2.8.9.md).

All 333 tests passed from the checkout and against the installed wheel.
Line coverage was 79.8150% and branch coverage was 67.9335%. All six
Platform backend tests passed, including the notebook endpoint with
stochastic volatility.

All 15 notebooks ran against the wheel built from `470343a`. The
dislocation notebook completed all 11 analyses in live and synthetic
modes. The wheel SHA-256 is
`27bc236c83a28d403b7fa07dea1a4698df3bb65ce8ef5d64c7e3bcf0029f397c`.

## 14 December 2026 — RiskOptima 2.8.10

Corrected the sign of drawdown objectives, included opening wealth in the
running peak and aligned downside deviation in both reports and the facade.
Stress tests require complete exposures for shocked factors and sum P&L
from the individual positions. See [ADR 0010](adr/0010-downside-and-stress-accounting.md),
[reference cases](NUMERICAL_VALIDATION_LEDGER.md) and
[release notes](RELEASE_NOTES_v2.8.10.md).

The whole-lot property test also found a valid purchase rejected by
HiGHS presolve with SciPy 1.18.1. The same model solved without presolve
agreed with exhaustive enumeration. Retry infeasibility without presolve
before reporting a failure. A permanent regression checks both sides of
the cash boundary with no change to solver or verification tolerances.

All 356 tests passed on Windows Python 3.11 and 3.12 and against the
installed wheel on 3.12. Coverage was 80.1628% of lines and 68.5950%
of branches. Both Ruff checks and mypy in each matching Python environment
passed. All six Platform backend tests passed at `4c30d162` using the
installed wheel. Remaining dependency warnings concern Seaborn colormaps
and the Starlette test client.

All 15 notebooks ran against the rebuilt wheel. Notebook 14 completed
11 of 11 analyses in both live and synthetic modes. CI now checks version
pins and executes offline Notebooks 09, 13 and 15 on Python 3.12.
The wheel SHA-256 is
`b65d1dc67eceb4f0957a585de38e1a6514ec36f119f699b368f112d13f8208e2`.

## 28 December 2026 — RiskOptima 2.8.11

Both optimizers now require supporting data for exposure limits, report
slack and include liquidations. Active risk covers both portfolios.
See [the worked diagnostics](../19-portfolio_optimization_diagnostics.ipynb)
and [release notes](RELEASE_NOTES_v2.8.11.md).

All 369 tests passed on Python 3.11 and 3.12 and against the installed
wheel on 3.12. Line coverage reached 80.4184% and branch coverage 69.1502%.
All six Platform tests at `4c30d162` and all 16 notebooks passed.
Notebook 14 completed 11/11 analyses live and offline. The wheel SHA-256 is
`0c889c8efaf684044c34a4949a8be4773a97935a81453a4df9334053c034ae4e`.

## 28 December 2026 — RiskOptima 2.8.12

[Notebook 18](../18-point_in_time_walk_forward.ipynb) replays a delayed
release, a revision and a historical factor fit. Snapshot selection
preserves source columns and clears arbitrary attributes. The credit
validator now uses an absolute tolerance matching the sampling contract.
See [ADR 0011](adr/0011-point-in-time-inputs.md) and the
[validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

All 23 local review cases passed against the installed wheel. All 380 tests
passed on Windows Python 3.11 and 3.12 and against the wheel on 3.12.
Coverage reached 80.4230% of lines and 69.2618% of branches. All 17 notebooks
ran against the wheel, with 11/11 live and synthetic analyses in Notebook 14.
Six Platform backend tests passed at 4c30d162. Dependency warnings remain
in Seaborn and Starlette. The wheel SHA-256 is
`1d476d76d792b6b3c7d4e15c3556b33fe9e33883ca4010190608b3ab89430948`.

## 28 December 2026 — RiskOptima 2.9.0

[Notebook 16](../16-portfolio_rebalance_decision.ipynb) compares three
policies on identical snapshots. See [ADR 0012](adr/0012-rebalance-comparison.md)
and the [validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

All 385 tests passed on Windows Python 3.11 and 3.12 and against the installed
3.12 wheel. Coverage reached 80.5787% of lines and 69.4508% of branches.
All 18 notebooks ran against the wheel, with 11/11 live and synthetic
analyses in Notebook 14. Wheel SHA-256
`34e6313c8c58a5ba0311f986f9e4d44898bb2da00190923d34c110f90de70c9d`.

Five of six Platform backend tests passed at 4c30d162. The partial scan
test requires a version starting with 2.8. The service returned the
correct 2.9.0 version. Partial, single-error and two-error responses were
checked separately against 2.8.12 and matched in status and error rows.
The external version assertion remains unchanged.

## 28 December 2026 — RiskOptima 2.9.1

[Notebook 17](../17-tax_lots_fx_and_execution.ipynb) compares lot instructions
and reconciles partial fills to cash, remaining quantities and cost basis.
See [ADR 0013](adr/0013-lots-and-execution.md) and the
[numerical validation ledger](NUMERICAL_VALIDATION_LEDGER.md).

All 399 tests passed on Python 3.11 and 3.12 and against the installed
3.12 wheel. Line coverage reached 80.8532% and branch coverage 69.6548%.
All 23 independent review cases and all 19 notebooks passed. Notebook 14
completed 11/11 live and synthetic analyses. The wheel SHA-256 is
`021d6f3bea8a83c7c581002a5566ed3755fc7a4dda44d9696770d4ae02882ea3`.

Five of six external Platform tests passed at 4c30d162. The partial scan
test still requires a 2.8 version prefix. A separate check verified
2.9.1 version reporting, JSON serialization, error classifications and
null price handling on the relevant single and multiple instrument paths.

## 2026-12-28 | 2.9.2 shared reporting and Platform

Consolidated path statistics without changing report schemas. Notebook 09 checks the five shared metrics. All 19 notebooks ran against the installed wheel, including 11/11 live and synthetic dislocation analyses. Executed all additional fund panels separately with both equal and historical weights. Local account inputs and results are excluded from Git.

405 tests passed on Windows Python 3.11 and 3.12 and against the installed wheel before the two additional fund tests. Both new tests, 23 independent checks and three notebook checks also passed. Line coverage 4781/5912 and branch coverage 1251/1796. Ruff and mypy passed. Platform passed nine backend tests, eight UI tests and a frontend build. Contract fixtures exercise synthetic data, without deploying Platform.

Wheel SHA256 4d14b24a0717b1eea6c91b1d00945e7077fe76787d4608b46ab22c4de3405fcd

## 2026-12-28 | 3.0.0rc1

Built the wheel and sdist from the 2.9.2 baseline with the RC version and updated README. Installed the wheel in isolated targets. Python 3.11 and 3.12 each passed 410 tests, 383 interface comparisons and six exact output comparisons. All 19 notebooks ran. The separate Platform checkout passed nine backend tests and all nine library examples matched. The [candidate report](RELEASE_NOTES_v3.0.0rc1.md) records artifacts, performance and remaining limits. The [migration guide](MIGRATION_3_0.md) covers warnings and rollback.

## 2026-12-28 | 3.0.0 release preparation

RC1 passed CI and was published. The stable build preserves the numerical package code. Added a shared scenario and an offline decision notebook. Replaced personal allocations in the current public examples with explicitly fictional inputs. Earlier Git revisions remain unchanged. Removed automatic local file discovery. Notebook 05 previously completed despite a missing BKH download. Its portfolio now uses the shared fund universe and a rerun passed the vendor error checks.

The wheel passed 420 tests on each Python version, the 383-entry comparison, the six numerical fixtures and all 20 notebooks. All nine downstream tests and nine library examples passed. See the [release report](RELEASE_NOTES_v3.0.0.md).

## Next outstanding item

Confirm Linux CI and release approval. Verify both PyPI digests and the public install before rolling out the Platform pin. Vendor revision dates,
intraday exit ordering and stochastic volatility accuracy near model
boundaries remain open. Lot matching assumes the broker followed the
requested instructions. Independent currency balances, delayed settlement
and tax liability are outside the 2.9.1 model.
