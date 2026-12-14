"""Shared performance measures for simple returns in chronological order."""

import numpy as np
import pandas as pd


def _wealth_path(returns: pd.Series, initial: float = 1.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Include starting capital in the high-water mark without adding a dated observation."""
    wealth = initial * (1.0 + returns).cumprod()
    peaks = wealth.cummax().clip(lower=initial)
    return wealth, peaks, wealth / peaks - 1.0


def _period_rate(annual_rate: float, periods_per_year: int) -> float:
    if not np.isfinite(annual_rate) or annual_rate <= -1:
        raise ValueError("risk_free_rate must be finite and greater than -1")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive and finite")
    return float(np.expm1(np.log1p(annual_rate) / periods_per_year))


def _sortino(excess, periods_per_year: int, *, zero_downside: float = np.nan) -> float:
    """Annualize the mean excess return divided by RMS shortfall across all observations."""
    values = np.asarray(excess, dtype=float)
    downside = np.sqrt(np.mean(np.minimum(values, 0.0) ** 2))
    if downside == 0:
        return zero_downside
    return float(np.mean(values) * np.sqrt(periods_per_year) / downside)
