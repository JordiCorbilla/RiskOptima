"""Point-in-time selection for a single series of published observations."""

import pandas as pd


def as_of_observations(releases: pd.DataFrame, decision_time) -> pd.DataFrame:
    """Return the latest available revision per observation, ordered by observation.

    Supply one series with timestamp columns observed_at and available_at.
    Both must precede decision_time. Use consistently timezone-aware or naive
    timestamps. Additional columns such as value and source travel with each
    selected row. A missing revised value supersedes the earlier value.
    """
    keys = ["observed_at", "available_at"]
    if not isinstance(releases, pd.DataFrame) or not releases.columns.is_unique or not set(keys) <= set(releases):
        raise ValueError("releases must have unique columns including observed_at and available_at")
    frame = releases.copy()
    frame.attrs.clear()
    cutoff = pd.Timestamp(decision_time)
    if pd.isna(cutoff):
        raise ValueError("decision_time must be a valid timestamp")
    for key in keys:
        if frame.empty:
            return frame.reset_index(drop=True)
        dates = pd.DatetimeIndex(frame[key])
        if dates.hasnans or (dates.tz is None) != (cutoff.tz is None):
            raise ValueError(f"{key} must have valid timestamps compatible with decision_time")
        frame[key] = dates
    if (frame.available_at < frame.observed_at).any():
        raise ValueError("available_at cannot precede observed_at")
    if frame.duplicated(keys).any():
        raise ValueError("duplicate observation and availability timestamps are ambiguous")
    visible = frame.loc[frame.available_at < cutoff].sort_values(keys)
    return visible.drop_duplicates("observed_at", keep="last").reset_index(drop=True)
