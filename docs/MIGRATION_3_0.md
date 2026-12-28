# Moving from 2.9.2 to 3.0.0rc1

RC1 is an evaluation build. Keep production and the stable Platform dependency on 2.9.2. The only changed file inside the installed riskoptima package is _version.py. No numerical defaults or public entry points were intentionally changed. The existing MIT licence applies.

## Run the candidate

From the candidate checkout, create a separate Python 3.11 or 3.12 environment. On Windows the launcher does this with Python 3.12.

```powershell
.\Start-RiskOptimaNotebooks.ps1 -Candidate
```

The default launcher continues to install the stable release. For a manual wheel installation use a fresh virtual environment and run these commands from the repository root.

```shell
python -m pip install build
python -m build
python -m pip install dist/riskoptima-3.0.0rc1-py3-none-any.whl jupyterlab
python -I -c "import riskoptima as r; print(r.__version__, r.__file__)"
```

Run the notebooks from the checkout for access to examples. A checkout can shadow an installed package. Verify the import path before comparing results. Return to the original environment to roll back.

## Reproduce the release comparison

Use a fresh directory for each target. The comparison runs two isolated interpreters sharing the same third-party dependencies. It requires trusted local package directories and rejects incorrect versions. It compares package exports, signatures, public methods and six deterministic results. It does not certify all possible inputs.

```shell
python -m pip install --no-deps --only-binary=:all: --target .venv/stable riskoptima==2.9.2
python -m pip install --no-deps --target .venv/candidate dist/riskoptima-3.0.0rc1-py3-none-any.whl
python scripts/compare_rc1.py .venv/stable .venv/candidate
python -m pip install pytest
python -m pytest tests/test_migration_3_0.py
```

## Read the results

The [executable examples](../tests/test_migration_3_0.py) independently check a call and its implied volatility, a coupon bond, and a share rebalance. In the zero-fee example, 60 shares of A at GBP 100 and 80 of B at GBP 50 give GBP 10,000. A 50/50 target requires selling 10 A and buying 20 B regardless of price label order. For costs and execution see notebooks 15 through 17.

| Existing behaviour | Recommended migration |
| --- | --- |
| Legacy Monte Carlo allocation limits can apply before normalization | Pass enforce_allocation_bounds=True for bounds on final weights. Check feasibility first. |
| The retrospective VIX default uses information unavailable at trade time | Select execution="next_close" and compare signal and fill dates. |
| Unknown legacy option types may fall through to put pricing | Pass "call" or "put" explicitly. |
| A failed implied volatility solve can still return a scalar | Set return_result=True, inspect converged and reject failed estimates. |
| Regime probabilities can use future observations | Use filtered probabilities with parameters fitted only on the available history. |
| Reports differ in units | Market drawdowns are signed decimals. The comparison table shows positive percentage losses. Keep 252 and legacy 260 annualization bases explicit. |

Existing warnings remain active. No removal date has been set. See the [release evidence](RELEASE_NOTES_v3.0.0rc1.md) before rollout.
