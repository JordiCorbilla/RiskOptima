"""Offline regressions for the legacy earnings straddle adapter."""

import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima import RiskOptima
from riskoptima.options._straddle import STRADDLE_COLUMNS, straddle_trades


def _history(values=(100, 105, 112)):
    return pd.DataFrame({"Close": values}, index=pd.to_datetime(["2025-03-07", "2025-03-10", "2025-03-11"]))


@pytest.fixture
def provider(monkeypatch, tmp_path):
    module = importlib.import_module("riskoptima.riskoptima")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module.plt, "show", lambda: None)
    monkeypatch.setattr(module.plt, "savefig", lambda *args, **kwargs: None)

    def configure(earnings, history):
        def get_history(*, start, auto_adjust):
            assert start == "2022-01-01"
            assert auto_adjust is False
            return history

        get_ticker = SimpleNamespace(earnings_dates=earnings, history=get_history)
        monkeypatch.setattr(module.yf, "Ticker", lambda symbol: get_ticker)

    yield configure
    module.plt.close("all")


def test_legacy_entry_point_uses_local_calendar_dates_and_preserves_default_return(provider):
    events = pd.to_datetime(["2025-03-11T00:30:00Z", "2025-03-10T18:00:00Z"])
    history = _history().tz_localize("America/New_York").iloc[::-1]
    provider(pd.DataFrame({"EPS Estimate": [1.0, 1.0]}, index=events), history)
    assert RiskOptima.straddle_backtester("AMZN", "2022-01-01", 3, 1) is None
    trades = RiskOptima.straddle_backtester("AMZN", "2022-01-01", 3, 1, return_trades=True)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert (trade.entry_date, trade.earnings_date, trade.exit_date) == tuple(pd.to_datetime([
        "2025-03-07", "2025-03-10", "2025-03-11",
    ]))
    assert (trade.entry_price, trade.exit_price, trade.abs_move, trade.straddle_cost, trade.profit) == (100, 112, 12, 5, 7)


@pytest.mark.parametrize("missing", ["prices", "session", "invalid quote", "split"])
def test_missing_or_incompatible_sessions_produce_no_trade(provider, missing):
    history = _history()
    if missing == "prices":
        history = history.iloc[:0]
    elif missing == "session":
        history = history.iloc[1:]
    elif missing == "invalid quote":
        history["Close"] = pd.array([pd.NA, 105, 112], dtype="Float64")
    else:
        history["Stock Splits"] = [0, 0, 2]
    provider(pd.DataFrame({"Earnings Date": ["invalid", "2025-03-10"]}), history)
    trades = RiskOptima.straddle_backtester(window_before=3, return_trades=True)
    assert trades.empty and list(trades) == STRADDLE_COLUMNS


def test_empty_earnings_keeps_the_table_schema(provider):
    provider(None, _history())
    assert RiskOptima.straddle_backtester() is None
    trades = RiskOptima.straddle_backtester(return_trades=True)
    assert trades.empty and list(trades) == STRADDLE_COLUMNS


def test_zero_offset_can_use_the_event_day_close(provider):
    provider(pd.DataFrame({"Date": ["2025-03-10"]}), _history(values=(100, 80, 75)))
    trade = RiskOptima.straddle_backtester(window_before=0, premium_fraction=0.1, return_trades=True).iloc[0]
    assert trade.earnings_date == trade.entry_date
    assert (trade.straddle_cost, trade.abs_move, trade.profit) == (8, 5, -3)


def test_daily_history_rejects_duplicate_sessions(provider):
    history = _history().set_axis(pd.to_datetime(["2025-03-07", "2025-03-07 16:00", "2025-03-11"], format="mixed"))
    provider(pd.DataFrame({"date": ["2025-03-10"]}), history)
    with pytest.raises(ValueError, match="unique, non-missing"):
        RiskOptima.straddle_backtester(window_before=3)


@pytest.mark.parametrize("kwargs, message", [
    ({"window_before": -1}, "window_before"),
    ({"window_after": True}, "window_after"),
    ({"window_after": 0, "window_before": 0}, "span at least one"),
    ({"premium_fraction": np.inf}, "premium_fraction"),
    ({"premium_fraction": -0.05}, "premium_fraction"),
])
def test_invalid_arguments_rejected_before_fetch(monkeypatch, kwargs, message):
    module = importlib.import_module("riskoptima.riskoptima")
    monkeypatch.setattr(module.yf, "Ticker", lambda *args: pytest.fail("invalid arguments reached the provider"))
    with pytest.raises(ValueError, match=message):
        RiskOptima.straddle_backtester(**kwargs)


@given(entry=st.integers(min_value=1, max_value=1000), exit_=st.integers(min_value=1, max_value=1000),
       basis_points=st.integers(min_value=0, max_value=5000))
@settings(max_examples=45, deadline=None)
def test_payoff_equals_the_two_independent_intrinsic_legs(entry, exit_, basis_points):
    fraction = basis_points / 10_000
    result = straddle_trades(["2025-03-10"], _history((entry, 100, exit_)), 3, 1, fraction).iloc[0]
    call = max(0, exit_ - entry)
    put = max(0, entry - exit_)
    premium = entry * basis_points / 10_000
    assert result.abs_move == call + put
    assert result.profit == pytest.approx(call + put - premium, abs=1e-12, rel=0)
