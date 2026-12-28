"""Compare installed distributions in isolated processes. See docs/MIGRATION_3_0.md."""

import argparse
import inspect
import json
import subprocess
import sys
import tempfile
from importlib import import_module, metadata
from pathlib import Path


def signature(obj):
    """Preserve callable defaults without process-specific function addresses."""
    sig = inspect.signature(obj)
    params = []
    for param in sig.parameters.values():
        default = param.default
        if inspect.isfunction(default) or isinstance(default, staticmethod):
            func = getattr(default, "__func__", default)
            param = param.replace(default=(type(default).__name__, func.__module__, func.__qualname__))
        params.append(param)
    return str(sig.replace(parameters=params))


def snapshot(target):
    sys.path.insert(0, str(target))
    import numpy as np
    import pandas as pd

    import riskoptima as ro
    from riskoptima.optim import plan_rebalance
    from riskoptima.risk import fit_markov_regime_model

    if not Path(ro.__file__).resolve().is_relative_to(target):
        raise RuntimeError("Expected an installed wheel under the specified directory")
    if metadata.version("riskoptima") != ro.__version__ or ro.RiskOptima.VERSION != ro.__version__:
        raise RuntimeError("Inconsistent installed versions")

    api = {}
    packages = [ro] + [
        import_module(f"riskoptima.{p.parent.name}")
        for p in sorted(Path(ro.__file__).parent.glob("*/__init__.py"))
    ]
    for module in packages:
        for name in module.__all__:
            obj = getattr(module, name)
            key = f"{module.__name__}.{name}"
            api[key] = signature(obj) if callable(obj) else type(obj).__name__
            if inspect.isclass(obj):
                for method, member in inspect.getmembers(obj):
                    if not method.startswith("_") and (inspect.isfunction(member) or inspect.ismethod(member)):
                        api[f"{key}.{method}"] = signature(member)

    series = pd.Series(np.random.default_rng(312).normal(.0002, .01, 120),
                       index=pd.bdate_range("2025-01-01", periods=120))
    model = fit_markov_regime_model(series, n_regimes=2, n_iter=10, random_state=7)
    report = ro.build_market_risk_report(
        pd.DataFrame({"A": series, "B": series * -.2}),
        weights=pd.Series({"B": .25, "A": .75}),
    ).metrics
    plan = plan_rebalance({"A": 60, "B": 80}, 0, {"B": 50, "A": 100},
                          {"A": .5, "B": .5}, tolerance=0)
    call = ro.black_scholes_price(100, 100, 1, .05, .2, "call")
    iv = ro.implied_volatility(call, 100, 100, 1, .05, return_result=True)
    curve = ro.DiscountCurve.from_zero_rates([.5, 1, 2], [.04] * 3)
    results = {
        "orders": plan.orders["quantity"].to_dict(),
        "option": [call, iv.volatility, iv.converged],
        "bond": ro.price_fixed_rate_bond(curve, 2, .05, face_value=100, payment_frequency=2),
        "filtered": model.filtered_regime_probabilities.to_numpy().tolist(),
        "smoothed": model.smoothed_regime_probabilities.to_numpy().tolist(),
        "risk": {k: report[k] for k in ("annualized_return", "annualized_volatility", "max_drawdown")},
    }
    return {"version": ro.__version__, "api": api, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    results = []
    for path, expected in zip((args.baseline, args.candidate), ("2.9.2", "3.0.0rc1"), strict=True):
        with tempfile.TemporaryDirectory() as work:
            raw = subprocess.check_output(
                [sys.executable, "-I", str(Path(__file__).resolve()), "--snapshot", str(path.resolve())],
                cwd=work, text=True,
            )
        result = json.loads(raw)
        if result["version"] != expected:
            raise SystemExit(f"Expected {expected}, got {result['version']}")
        results.append(result)
    old, new = results
    for section in ("api", "results"):
        a, b = old[section], new[section]
        changes = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
        if changes:
            raise SystemExit(f"Unexpected {section} changes: {changes}")
        print(f"Matched {len(a)} {section} entries")
    print({k: v for k, v in new["results"].items() if k not in ("filtered", "smoothed")})


if __name__ == "__main__":
    if sys.argv[1:2] == ["--snapshot"]:
        print(json.dumps(snapshot(Path(sys.argv[2])), allow_nan=False))
    else:
        main()
