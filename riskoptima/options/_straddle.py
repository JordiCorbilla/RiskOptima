"""Calendar-window earnings straddle estimates from daily closes."""

from datetime import timedelta
from numbers import Real

import numpy as np
import pandas as pd

STRADDLE_COLUMNS = [
    "earnings_date", "entry_date", "exit_date", "entry_price", "exit_price",
    "abs_move", "straddle_cost", "profit",
]


def validate_straddle_inputs(window_before, window_after, premium_fraction):
    for name, value in (("window_before", window_before), ("window_after", window_after)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer number of calendar days")
    if window_before == window_after == 0:
        raise ValueError("entry and exit windows must span at least one calendar day")
    if not isinstance(premium_fraction, Real) or not np.isfinite(premium_fraction) or premium_fraction < 0:
        raise ValueError("premium_fraction must be finite and non-negative")


def straddle_trades(earnings, history, window_before, window_after, premium_fraction):
    if history.empty:
        return pd.DataFrame(columns=STRADDLE_COLUMNS)

    close = pd.to_numeric(history["Close"], errors="coerce")
    sessions = pd.DatetimeIndex(close.index)
    dates = pd.Index(sessions.date)
    if dates.hasnans or not dates.is_unique:
        raise ValueError("daily price history must have unique, non-missing session dates")
    closes = dict(zip(dates, close.to_numpy(dtype=float, na_value=np.nan), strict=True))
    split_dates = []
    if "Stock Splits" in history:
        splits = pd.to_numeric(history["Stock Splits"], errors="coerce").fillna(0)
        split_dates = dates[splits.to_numpy() != 0].tolist()

    events = set()
    for value in earnings:
        event = pd.to_datetime(value, errors="coerce")
        if pd.isna(event):
            continue
        if event.tzinfo is not None and sessions.tz is not None:
            event = event.tz_convert(sessions.tz)
        events.add(event.date())

    rows = []
    for event in sorted(events):
        entry = event - timedelta(days=int(window_before))
        exit_ = event + timedelta(days=int(window_after))
        entry_price, exit_price = closes.get(entry, np.nan), closes.get(exit_, np.nan)
        if not (np.isfinite([entry_price, exit_price]).all() and min(entry_price, exit_price) > 0):
            continue
        if any(entry < day <= exit_ for day in split_dates):
            continue
        intrinsic = abs(exit_price - entry_price)
        premium = premium_fraction * entry_price
        rows.append((pd.Timestamp(event), pd.Timestamp(entry), pd.Timestamp(exit_), entry_price, exit_price,
                     intrinsic, premium, intrinsic - premium))
    return pd.DataFrame.from_records(rows, columns=STRADDLE_COLUMNS)
