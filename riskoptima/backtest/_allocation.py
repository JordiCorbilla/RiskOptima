"""Alignment and period-start state for the legacy allocation simulations."""

import numpy as np
import pandas as pd


def _check_labels(labels, name):
    missing = any((codes < 0).any() for codes in labels.codes) if isinstance(labels, pd.MultiIndex) else labels.hasnans
    if not labels.is_unique or missing:
        raise ValueError(f"{name} must have unique, non-missing labels")


def _align_index(value, labels, name):
    _check_labels(value.index, name)
    if len(value.index) != len(labels) or not labels.isin(value.index).all():
        raise ValueError(f"{name} must match the reference labels")
    return value.reindex(labels)


def _ordered_returns(returns):
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("returns must be a pandas DataFrame")
    _check_labels(returns.index, "return period labels")
    _check_labels(returns.columns, "return scenario labels")
    if isinstance(returns.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        return returns.sort_index()
    return returns


def _aligned_frame(other, reference, name):
    if not isinstance(other, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas DataFrame")
    _check_labels(other.columns, f"{name} scenario labels")
    if len(other.columns) != len(reference.columns) or not reference.columns.isin(other.columns).all():
        raise ValueError(f"{name} scenario labels must match the reference labels")
    return _align_index(other, reference.index, f"{name} period labels").reindex(columns=reference.columns)


def mix_returns(first, second, allocator, point_in_time, settings):
    first = _ordered_returns(first)
    second = _aligned_frame(second, first, "second returns")
    if point_in_time:
        rows = []
        for offset, date in enumerate(first.index):
            weights = allocator(first.iloc[:offset].copy(), second.iloc[:offset].copy(), date=date, **settings)
            if not isinstance(weights, pd.Series):
                raise ValueError("point-in-time allocator must return a pandas Series of scenario weights")
            row = _align_index(weights, first.columns, "allocator scenario labels").to_numpy(dtype=float)
            if not np.isfinite(row).all():
                raise ValueError("point-in-time allocator weights must be finite")
            rows.append(row)
        weights = pd.DataFrame(rows, index=first.index, columns=first.columns)
    else:
        weights = _aligned_frame(allocator(first.copy(), second.copy(), **settings), first, "allocator weights")
    return weights * first + (1 - weights) * second


def _scenario_returns(returns):
    values = returns.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError("protection simulations require finite simple returns at or above -100%")
    return values


def _protection_path(risky, safe, multiplier, start, floor, drawdown):
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("m must be finite and non-negative")
    if not np.isfinite(start) or start <= 0:
        raise ValueError("start must be finite and positive")
    if drawdown is not None and not 0 <= drawdown <= 1:
        raise ValueError("drawdown must lie in [0, 1]")
    risky_values, safe_values = _scenario_returns(risky), _scenario_returns(safe)
    floors = np.broadcast_to(floor, risky_values.shape)
    if not np.isfinite(floors).all() or (floors < 0).any():
        raise ValueError("floor values must be finite and non-negative")

    wealth = peak = np.full(risky_values.shape[1], start, dtype=float)
    for step in range(len(risky_values)):
        floor_value = floors[step] if drawdown is None else (1 - drawdown) * peak
        cushion = np.divide(wealth - floor_value, wealth, out=np.zeros_like(wealth), where=wealth > 0)
        weight = np.clip(multiplier * cushion, 0, 1)
        wealth = (wealth * weight * (1 + risky_values[step])
                  + wealth * (1 - weight) * (1 + safe_values[step]))
        yield wealth, cushion, weight, peak, floor_value
        if drawdown is not None:
            peak = np.maximum(peak, wealth)


def cppi_backtest(risky_returns, safe_returns, m, start, floor, riskfree_rate, drawdown):
    if isinstance(risky_returns, pd.Series):
        risky_returns = risky_returns.to_frame(name="R")
    risky = _ordered_returns(risky_returns)
    if safe_returns is None:
        safe_returns = pd.DataFrame(riskfree_rate / 12, index=risky.index, columns=risky.columns)
        safe = safe_returns
    elif isinstance(safe_returns, pd.Series):
        safe_returns = _align_index(safe_returns, risky.index, "safe return period labels")
        shared = np.broadcast_to(safe_returns.to_numpy()[:, None], risky.shape)
        safe = pd.DataFrame(shared, index=risky.index, columns=risky.columns)
    else:
        safe_returns = _aligned_frame(safe_returns, risky, "safe returns")
        safe = safe_returns

    keys = ("Wealth", "Risk Budget", "Risky Allocation", "peak", "floorval_history")
    histories: dict[str, list] = {key: [] for key in keys}
    for step in _protection_path(risky, safe, m, start, start * floor, drawdown):
        for key, values in zip(keys, step, strict=True):
            histories[key].append(values)
    results = {
        key: pd.DataFrame(values, index=risky.index, columns=risky.columns)
        for key, values in histories.items()
    }
    return {
        "Wealth": results["Wealth"],
        "Risky Wealth": start * (1 + risky.astype(float)).cumprod(),
        "Risk Budget": results["Risk Budget"],
        "Risky Allocation": results["Risky Allocation"],
        "m": m, "start": start, "floor": floor,
        "risky_returns": risky, "safe_returns": safe_returns, "drawdown": drawdown,
        "peak": results["peak"], "floorval_history": results["floorval_history"],
    }


def protection_weights(risky, safe, m, floor=0, zero_coupon=None, drawdown=None):
    risky = _ordered_returns(risky)
    safe = _aligned_frame(safe, risky, "safe returns")
    if zero_coupon is not None:
        zc = _aligned_frame(zero_coupon, risky, "zero-coupon prices").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(zc).all() or (zc <= 0).any():
            raise ValueError("zero-coupon prices must be finite and positive")
        floor = floor * zc
    path = _protection_path(risky, safe, m, 1.0, floor, drawdown)
    return pd.DataFrame([step[2] for step in path], index=risky.index, columns=risky.columns)
