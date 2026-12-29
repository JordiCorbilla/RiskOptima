"""Shared offline GBP fund scenario. No account data or market downloads."""


import numpy as np
import pandas as pd

from riskoptima.reporting import build_market_risk_report

# Equity fractions are illustrative modelling assumptions, particularly for 2045.
FUNDS = {
    "Global Bond GBP Hedged": 0.0,
    "LifeStrategy 40": .4,
    "LifeStrategy 80": .8,
    "LifeStrategy 100": 1.,
    "Target Retirement 2045": .7,
    "ESG Developed World": 1.,
    "ESG Developed Europe": 1.,
    "Emerging Markets": 1.,
    "Pacific ex-Japan": 1.,
    "FTSE 100": 1.,
    "US Equity": 1.,
}


FUND_BY_TICKER = {
    "0P0000KM24.L": "Global Bond GBP Hedged",
    "0P0000TKZI.L": "LifeStrategy 40",
    "0P0000TKZM.L": "LifeStrategy 80",
    "0P0000TKZO.L": "LifeStrategy 100",
    "0P00017UWT.L": "Target Retirement 2045",
    "0P0000UGLG.L": "ESG Developed World",
    "0P0000UGLE.L": "ESG Developed Europe",
    "0P0000KM22.L": "Emerging Markets",
    "0P0000KM20.L": "Pacific ex-Japan",
    "0P00018XAP.L": "FTSE 100",
    "0P0000KSPA.L": "US Equity",
}


def fund_weights(asset_table):
    """Map decimal allocations by ticker, independent of the input row order."""
    values = asset_table.set_index("Asset")["Weight"]
    if not values.index.is_unique or set(values.index) != set(FUND_BY_TICKER):
        raise ValueError("Expected one row for each of the eleven fund tickers in FUND_BY_TICKER.")
    return values.rename(index=FUND_BY_TICKER)


def allocation(path=None):
    """Read a complete labelled snapshot or a complete percentage override."""
    if path is None:
        return pd.Series(1 / len(FUNDS), index=list(FUNDS)), "Illustrative equal weights"
    data = pd.read_csv(path, index_col="fund", keep_default_na=False)
    if not data.index.is_unique or set(data.index) != set(FUNDS):
        raise ValueError("Supply exactly one row per fund.")
    override = data["allocation_pct"].astype(str).str.strip().ne("")
    if override.any() and not override.all():
        raise ValueError("Complete all percentages or leave all blank.")
    col = "allocation_pct" if override.all() else "snapshot_weight"
    values = pd.to_numeric(data.loc[list(FUNDS), col], errors="raise").astype(float)
    total = values.sum()
    if not np.isfinite(total) or not np.isfinite(values).all() or (values < 0).any() or total <= 0:
        raise ValueError("Weights must be finite and non-negative with a positive total.")
    if override.all() and abs(total - 100) > 1e-8:
        raise ValueError("Percentages must sum to 100.")
    return values / total, "User percentages" if override.all() else "Historical dashboard proportions"


def scenario(equity_fractions=None):
    """Two common shocks and independent residual risk, all in GBP return units."""
    rng = np.random.default_rng(292)
    equity, bonds = rng.normal(size=(2, 504))
    mix = pd.Series(FUNDS if equity_fractions is None else equity_fractions).loc[list(FUNDS)].to_numpy()
    returns = np.outer(.00025 + .011 * equity, mix)
    returns += np.outer(.00008 + .0035 * bonds, 1 - mix)
    returns += rng.normal(0, .0015, size=returns.shape)
    return pd.DataFrame(returns, columns=list(FUNDS), index=pd.bdate_range("2024-01-01", periods=504))


def case_study(topic, path=None, gbp=100_000, *, weights=None, equity_fractions=None):
    """Compare fund contributions using a fixed initial mix and hypothetical NAV."""
    if weights is None:
        weights, source = allocation(path)
    else:
        if path is not None:
            raise ValueError("Supply either a weights file or a labelled allocation.")
        weights = pd.Series(weights, dtype=float)
        if not weights.index.is_unique or set(weights.index) != set(FUNDS):
            raise ValueError("Supply exactly one weight per fund.")
        if not weights.between(0, 1).all() or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-6):
            raise ValueError("Decimal weights must be non-negative and sum to 1.")
        weights = weights.reindex(list(FUNDS)) / weights.sum()
        source = "Input portfolio weights"
    panel = scenario(equity_fractions)
    portfolio = panel.dot(weights)
    print(f"{source} | GBP {gbp:,.0f} scenario | synthetic returns only")
    frame = pd.DataFrame({"Weight %": weights * 100, "Scenario GBP": weights * gbp})
    equity = pd.Series(FUNDS if equity_fractions is None else equity_fractions)
    if topic in (1, 8, 13):
        frame["Bond sleeve GBP"] = gbp * weights * (1 - equity)
        frame["Bonds -3%, equity -10% GBP"] = gbp * weights * (-.03 - .07 * equity)
    elif topic in (2, 9, 19):
        frame["Volatility contribution (pp)"] = (
            panel.cov().dot(weights) / portfolio.std() * np.sqrt(252) * 100
        )
        print(f"Annual sample volatility {portfolio.std() * np.sqrt(252):.2%}")
    elif topic in (3, 4, 6, 12):
        frame["Annual volatility %"] = panel.std() * np.sqrt(252) * 100
        frame["Worst portfolio day GBP"] = panel.loc[portfolio.idxmin()] * weights * gbp
    elif topic in (5, 18):
        signal = panel.rolling(20).mean().shift(1).iloc[-1] > 0
        frame["Prior 20-day mean positive"] = signal
        frame["Active sleeve GBP"] = gbp * weights * signal
    elif topic in (10, 11, 14):
        tail = portfolio <= portfolio.quantile(.05)
        frame["Mean P&L on bottom 5% days GBP"] = gbp * panel.loc[tail].mean() * weights
    elif topic in (15, 16, 17):
        growth = (1 + panel.tail(21)).prod()
        ending = weights * gbp * growth
        delta = weights * ending.sum() - ending
        frame["After 21 days GBP"] = ending
        frame["Restore mix (+buy / -sell) GBP"] = delta
        frame["10 bp cost GBP"] = delta.abs() * .001
        print(f"Gross orders GBP {delta.abs().sum():,.2f}, separate fee reserve GBP {delta.abs().sum() * .001:,.2f}")
    else:
        metrics = build_market_risk_report(panel, weights=weights).metrics
        print(f"Annual return {metrics['annualized_return']:.2%}, drawdown {metrics['max_drawdown']:.2%}")
        frame["Mean daily P&L GBP"] = gbp * panel.mean() * weights
    return frame.round(2)


def print_case(topic):
    """Optional local scenario inputs are explicit and never auto-discovered."""
    import os

    print(case_study(topic, os.getenv("RISKOPTIMA_WEIGHTS"), float(os.getenv("RISKOPTIMA_GBP", "100000"))))
