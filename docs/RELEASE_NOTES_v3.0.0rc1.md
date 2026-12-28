# RiskOptima 3.0.0rc1 | Candidate evidence

28 December 2026. Based on 2.9.2 at 2634f2b. [Migration and rollback](MIGRATION_3_0.md)

RC1 preserves 2.9.2 behaviour. The release adds a wheel comparison in CI, independent migration examples, an isolated Windows launcher option and refreshed notebook outputs. All 61 package files besides the version module match the stable wheel byte for byte. Distribution metadata differs.

## Acceptance checks

- Windows Python 3.11 and 3.12 each passed 410 tests against the installed candidate. The suite includes QuantLib, analytical references and Hypothesis. One Seaborn pending deprecation warning remains. The measured coverage run before the three extra migration tests covered 4781/5912 lines and 1251/1796 branches.
- Both interpreters matched 383 API entries and six result groups exactly. These cover a labelled rebalance, option and IV, a coupon bond, filtered and smoothed state paths, and portfolio risk metrics.
- All 19 notebooks ran against the wheel. Live vendor responses remain time dependent. A separate Python 3.12 environment installed the wheel and JupyterLab and passed pip check. Notebooks 09 and 13 through 19 also ran in that environment with 11/11 synthetic dislocation analyses.
- RiskOptima Platform 9bfb639 passed nine backend tests in an isolated checkout with only the two dependency pins adjusted. All nine library example results matched the stable build as sorted JSON. The main Platform dependency remains on 2.9.2. No production deployment was performed.

## Timings

Windows Python 3.12 with BLAS, MKL and OpenMP thread counts set to one. Run scripts/benchmark_phase1.py with each isolated installation. Values are milliseconds per invocation, median of five warmed samples.

| Workload | 2.9.2 | RC1 |
| --- | ---: | ---: |
| Merton call, 10,000 paths | 0.880 | 1.342 |
| SMA, 1,000 daily bars and five assets | 2326.922 | 2334.976 |
| HMM, 600 observations and 25 iterations | 275.701 | 282.109 |

Rechecking Merton in persistent processes with alternating order over 16 paired batches of 100 calls yielded medians of 0.907 and 0.916 ms. Interquartile ranges were 0.891 to 0.929 and 0.896 to 0.927 ms. The first timing gap did not reproduce. These are local observations, with no speed guarantee.

## Tested artifact SHA256 digests

- Wheel 064da127b0e001409d6a08edd7ab7e130dada90b46458c9356e6463864d93721
- Source 53623c050f2dc77dfd3c8b6f926ec7b248aa2b7c7202943c71b14f12ff62ea7b

## Before stable release

Review CI and downstream acceptance, then make a separate stable release decision. The tested Python matrix covers 3.11 and 3.12 only. Vendor revision timestamps, intraday exit ordering and stochastic volatility accuracy at extreme boundaries still need independent evidence. Rebalancing assumes the requested tax lots are honoured. Independent currency balances, delayed settlement and tax liability are outside the model.
