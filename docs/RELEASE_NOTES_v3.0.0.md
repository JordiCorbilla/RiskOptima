# RiskOptima 3.0.0

## What changed

- [Notebook 20](../20-portfolio_decision_report.ipynb) connects allocation, stress, correlation, risk contribution and order planning. It compares three policies using the same holdings, cash, reserve and fee schedule.
- A [shared GBP example](PORTFOLIO_EXAMPLES.md) supplies explicit illustrative inputs. Public notebooks do not search local directories for an investor's holdings. Existing private CSV use remains available through the example helper.
- The [migration guide](MIGRATION_3_0.md) covers rollback, pre-existing warnings and numerical conventions. The distribution retains the MIT licence and existing public signatures. The installed package matches RC1 except for the version module.

## Validation on Windows

The installed wheel passed 420 tests under each of Python 3.11 and 3.12, including analytical, QuantLib and Hypothesis checks. Seaborn emitted one pending deprecation warning. Measured line coverage was 80.8694% and branch coverage was 69.6548%. The comparison script matched 383 API entries and six numerical groups against 2.9.2 on both interpreters. All 20 notebooks executed. Live market examples remain vendor dependent.

In a separate Platform checkout based on 9bfb639, the backend passed nine tests with the 3.0.0 pin. Results from all nine library example workflows matched 2.9.2 as sorted JSON. This is an integration check with synthetic fixtures. Deployment requires the published wheel.

| Local benchmark, median milliseconds | 2.9.2 | 3.0.0 |
| --- | ---: | ---: |
| Merton call, 10,000 paths | 1.174 | 0.890 |
| SMA, five assets and 1,000 bars | 3986.348 | 2625.492 |
| HMM, 600 observations and 25 iterations | 361.545 | 275.108 |

The seeded scripts/benchmark_phase1.py workloads used Python 3.12 and one OpenBLAS and OpenMP thread. Other release checks ran concurrently. The timings are diagnostic only. Identical numerical code and variable machine load preclude a speedup claim.

## Tested files

- Wheel SHA256 0f19ec9ed0c6f970b1d6eeffe33401814cf21e77ad9fb76ad835961fe88fba95
- Source SHA256 f9e8ca935a3db886accc420213be13ac973cf75d53249e2debaee16f0b31c0d3

## Limits

Daily bars do not resolve intraday exit ordering. Vendor revision history and extreme stochastic volatility parameters still need independent evidence. The trading examples assume settlement and requested lot matching. They do not maintain independent currency balances or compute tax liability. The portfolio report uses synthetic returns and hypothetical shocks. See the [validation ledger](NUMERICAL_VALIDATION_LEDGER.md).
