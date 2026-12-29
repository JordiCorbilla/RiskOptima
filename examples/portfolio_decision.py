"""Explicit inputs for the offline portfolio decision notebook."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from examples.fund_portfolio import FUND_BY_TICKER, FUNDS, scenario
from riskoptima.optim import compare_rebalance_options


def load_portfolio(path=None):
    """Read the public example or an explicitly selected GBP portfolio."""
    source = Path(__file__).with_name("portfolio.json") if path is None else Path(path)
    config = json.loads(source.read_text(encoding="utf-8-sig"))
    if config["currency"] != "GBP":
        raise ValueError("All amounts must be in GBP.")
    date.fromisoformat(config["valuation_date"])
    for key in ("invested", "contribution", "reserve", "fee_bps", "tolerance_pct"):
        value = config[key]
        if type(value) not in (float, int) or not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if not config["invested"] or config["tolerance_pct"] > 100:
        raise ValueError("Use positive invested capital and a tolerance of at most 100%.")
    frame = pd.DataFrame(config.pop("assets")).set_index("fund")
    if not frame.index.is_unique:
        raise ValueError("Duplicate fund labels.")
    if set(frame.index) != set(FUNDS) or frame.ticker.to_dict() != {v: k for k, v in FUND_BY_TICKER.items()}:
        raise ValueError("Supply all eleven funds with their matching tickers.")
    frame = frame.loc[list(FUNDS)]
    for col in ("price", "weight_pct", "target_pct", "market_cap", "equity_fraction"):
        values = pd.to_numeric(frame[col], errors="raise").astype(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {col}")
        if col.endswith("_pct") and not np.isclose(values.sum(), 100, atol=1e-8, rtol=0):
            raise ValueError(f"{col} must total 100.")
        frame[col] = values
    if (frame.price <= 0).any() or (frame.market_cap <= 0).any() or (frame.equity_fraction > 1).any():
        raise ValueError("Use positive prices and capitalisations and equity fractions between 0 and 1.")
    return config, frame


def asset_table(frame):
    return pd.DataFrame({
        "Asset": frame.ticker, "Label": frame.index, "Weight": frame.weight_pct / 100,
        "MarketCap": frame.market_cap, "EquityFraction": frame.equity_fraction,
    }).reset_index(drop=True)


def decision_report(config, frame):
    panel = scenario(frame.equity_fraction)
    weights = frame.weight_pct / 100
    holdings = weights * config["invested"] / frame.price
    cov = panel.cov() * 252
    volatility = np.sqrt(weights @ cov @ weights)
    stress = -.10 * frame.equity_fraction - .03 * (1 - frame.equity_fraction)
    exposures = pd.DataFrame({
        "Current %": frame.weight_pct, "Target %": frame.target_pct,
        "Volatility (pp)": weights * (cov @ weights) * 100 / volatility,
        "Stress P&L (GBP)": config["invested"] * weights * stress,
    })
    comparison = compare_rebalance_options(
        holdings, config["contribution"], frame.price, frame.target_pct / 100,
        cov=cov, tolerance=config["tolerance_pct"] / 100, trade_cost_bps=config["fee_bps"],
        cash_reserve=config["reserve"],
    )
    return exposures, panel.corr(), comparison
