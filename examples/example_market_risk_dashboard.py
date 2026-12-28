###############################################################################
#                     example_market_risk_dashboard.py
###############################################################################
# Product: RiskOptima
# Author: Jordi Corbilla
# Description: Market risk dashboard example
###############################################################################

import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riskoptima.reporting import (
    build_market_risk_report,
    plot_correlation_heatmap,
    plot_drawdown_curve,
    plot_rolling_volatility,
    plot_var_cvar_distribution,
)
from riskoptima.branding import add_riskoptima_signature
from examples.fund_portfolio import allocation, scenario
import os


if __name__ == "__main__":
    returns = scenario()
    weights, label = allocation(os.getenv("RISKOPTIMA_WEIGHTS"))
    print(label, "| synthetic GBP returns | equal-weight benchmark")
    benchmark = returns.mean(axis=1)

    report = build_market_risk_report(returns, weights=weights, benchmark_returns=benchmark)
    metrics = report.metrics
    print("Annualized return:", round(metrics["annualized_return"], 4))
    print("Annualized volatility:", round(metrics["annualized_volatility"], 4))
    print("VaR 99%:", round(metrics["historical_var"][0.99], 4))
    print("CVaR 99%:", round(metrics["cvar"][0.99], 4))

    portfolio_returns = metrics["portfolio_returns"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    plot_drawdown_curve(portfolio_returns, ax=axes[0, 0], add_signature=False)
    plot_rolling_volatility(portfolio_returns, ax=axes[0, 1], add_signature=False)
    plot_var_cvar_distribution(portfolio_returns, confidence=0.99, ax=axes[1, 0], add_signature=False)
    plot_correlation_heatmap(returns, ax=axes[1, 1], add_signature=False)
    fig.suptitle("RiskOptima | Synthetic GBP fund portfolio")
    add_riskoptima_signature(fig, y=0.01)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    plt.show()
