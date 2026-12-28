###############################################################################
#                                constraints.py                                
###############################################################################
# Product: RiskOptima
# Author: Jordi Corbilla
# Description: RiskOptima module
###############################################################################

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Constraints:
    weight_bounds: Tuple[float, float] = (0.0, 1.0)
    leverage_limit: Optional[float] = 1.0
    turnover_limit: Optional[float] = None
    factor_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    sector_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    asset_class_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def bounds(self, n_assets: int):
        return (self.weight_bounds,) * n_assets


def enforce_turnover(prev_weights: np.ndarray, new_weights: np.ndarray, limit: Optional[float]) -> bool:
    if limit is None:
        return True
    turnover = np.sum(np.abs(new_weights - prev_weights))
    return turnover <= limit


def factor_constraint_func(weights: np.ndarray, exposures: pd.DataFrame, bounds: Dict[str, Tuple[float, float]]):
    """Legacy entry point using the same checks as both optimizers."""
    return exposure_constraint_func(exposures, bounds)


def _exposure_limits(values, lower, upper, label):
    if not np.isfinite([lower, upper]).all() or lower > upper:
        raise ValueError(f"{label} bounds must be finite and ordered")
    return [
        {"type": "ineq", "fun": lambda w: np.dot(w, values) - lower},
        {"type": "ineq", "fun": lambda w: upper - np.dot(w, values)},
    ]


def exposure_constraint_func(
    exposures: pd.DataFrame,
    bounds: Dict[str, Tuple[float, float]],
    allow_missing_factors: bool = False,
):
    if not bounds:
        return []
    if exposures is None:
        raise ValueError("factor_exposures is required when factor_bounds are set")
    if not exposures.columns.is_unique or not exposures.index.is_unique:
        raise ValueError("factor_exposures must have unique asset and factor labels")
    constraints = []
    missing = [factor for factor in bounds if factor not in exposures.columns]
    if missing and not allow_missing_factors:
        raise ValueError(f"factor exposures are missing columns: {missing}")
    if missing:
        warnings.warn(f"Skipping missing factors under allow_missing_factors=True: {missing}", UserWarning, stacklevel=3)
    for factor, (lower, upper) in bounds.items():
        if factor not in exposures.columns:
            continue
        f_exp = exposures[factor].to_numpy(dtype=float, na_value=np.nan)
        invalid = ~np.isfinite(f_exp)
        if invalid.any():
            raise ValueError(f"factor {factor!r} requires finite exposures for {exposures.index[invalid].tolist()}")
        constraints.extend(_exposure_limits(f_exp, lower, upper, factor))
    return constraints


def category_constraint_func(metadata: pd.DataFrame, column: str, bounds: Dict[str, Tuple[float, float]]):
    if not bounds:
        return []
    if metadata is None:
        raise ValueError(f"metadata is required when {column}_bounds are set")
    if not metadata.columns.is_unique or not metadata.index.is_unique:
        raise ValueError("metadata must have unique asset and column labels")
    if column not in metadata.columns:
        raise ValueError(f"metadata is missing required column: {column}")
    constraints = []
    values = metadata[column]
    invalid = values.isna() | values.astype(str).str.strip().eq("")
    if invalid.any():
        raise ValueError(f"metadata is missing {column} for {metadata.index[invalid].tolist()}")
    for category, (lower, upper) in bounds.items():
        mask = (values == category).astype(float).values
        if mask.sum() == 0:
            raise ValueError(f"metadata does not contain {column} category: {category}")
        constraints.extend(_exposure_limits(mask, lower, upper, category))
    return constraints
