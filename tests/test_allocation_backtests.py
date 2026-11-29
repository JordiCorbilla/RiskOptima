"""Offline regressions for dated legacy allocation simulations."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima import RiskOptima

DATES = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])


def _returns():
    risky = pd.DataFrame({"A": [.10, -.50, .10], "B": [-.20, .05, .10]}, index=DATES)
    safe = pd.DataFrame({"A": [0, .01, 0], "B": [.01, 0, .01]}, index=DATES)
    return risky, safe


def _reference(risky, safe, floors, multiplier=3, start=1, max_drawdown=None):
    wealth = peak = start
    rows = []
    for r1, r2, fixed_floor in zip(risky, safe, floors, strict=True):
        floor = fixed_floor if max_drawdown is None else peak * (1 - max_drawdown)
        cushion = (wealth - floor) / wealth if wealth else 0
        weight = min(1, max(0, multiplier * cushion))
        wealth *= 1 + weight * r1 + (1 - weight) * r2
        rows.append((wealth, cushion, weight, peak, floor))
        if max_drawdown is not None:
            peak = max(peak, wealth)
    return np.asarray(rows)


@pytest.mark.parametrize("drawdown", [None, .2])
def test_cppi_aligns_returns_and_matches_scalar_wealth_reference(drawdown):
    risky, safe = _returns()
    result = RiskOptima.run_cppi(risky.iloc[::-1], safe.iloc[::-1, ::-1], start=100, drawdown=drawdown)
    pd.testing.assert_frame_equal(result["safe_returns"], safe)
    for asset in risky:
        expected = _reference(risky[asset], safe[asset], [80] * 3, start=100, max_drawdown=drawdown)
        for i, name in enumerate(("Wealth", "Risk Budget", "Risky Allocation", "peak", "floorval_history")):
            assert result[name].index.equals(DATES)
            np.testing.assert_allclose(result[name][asset], expected[:, i], atol=1e-12, rtol=0)


def test_cppi_keeps_named_series_and_accepts_one_common_safe_series():
    risky, _ = _returns()
    safe = pd.Series([0., .1, 0.], index=DATES, name="cash")
    result = RiskOptima.run_cppi(risky.iloc[::-1], safe.iloc[::-1], m=0, start=100)
    pd.testing.assert_series_equal(result["safe_returns"], safe)
    np.testing.assert_allclose(result["Wealth"], [[100, 100], [110, 110], [110, 110]], atol=1e-12, rtol=0)
    single = RiskOptima.run_cppi(risky["A"], m=0, start=100, riskfree_rate=.12)
    assert list(single["Wealth"]) == ["R"]
    np.testing.assert_allclose(single["Wealth"]["R"], [101, 102.01, 103.0301], atol=1e-12, rtol=0)


def test_cppi_zero_wealth_is_absorbing():
    risky = pd.Series([-1.0, .1, .5], index=DATES)
    result = RiskOptima.run_cppi(risky, floor=0, start=100)
    np.testing.assert_array_equal(result["Wealth"].to_numpy().ravel(), [0, 0, 0])
    np.testing.assert_array_equal(result["Risky Allocation"].to_numpy().ravel(), [1, 0, 0])
    np.testing.assert_array_equal(result["Risk Budget"].to_numpy().ravel(), [1, 0, 0])


def test_empty_histories_preserve_the_declared_axes():
    risky, safe = (frame.iloc[:0] for frame in _returns())
    mixed = RiskOptima.bt_mix(risky, safe, RiskOptima.fixedmix_allocator, w1=.5)
    wealth = RiskOptima.run_cppi(risky, safe)["Wealth"]
    for frame in (mixed, wealth):
        assert frame.empty and frame.index.equals(risky.index) and frame.columns.equals(risky.columns)


def test_cppi_aligns_multilevel_scenarios_and_broadcasts_safe_returns():
    risky, _ = _returns()
    risky.columns = pd.MultiIndex.from_tuples([("region", "A"), ("region", "B")], names=["label", "label"])
    result = RiskOptima.run_cppi(risky, pd.Series([.01, 0., 0.], index=DATES), m=0, start=100)
    pd.testing.assert_index_equal(result["Wealth"].columns, risky.columns)
    np.testing.assert_allclose(result["Wealth"], 101, atol=1e-12, rtol=0)


def test_floor_and_drawdown_allocators_use_period_start_state():
    risky, safe = _returns()
    zc = pd.DataFrame({"A": [.94, .97, 1.], "B": [.96, .98, 1.]}, index=DATES)
    floor = RiskOptima.floor_allocator(risky, safe.iloc[::-1, ::-1], .8, zc.iloc[::-1, ::-1])
    drawdown = RiskOptima.drawdown_allocator(risky, safe.iloc[::-1, ::-1], .2)
    for asset in risky:
        expected = _reference(risky[asset], safe[asset], .8 * zc[asset])
        np.testing.assert_allclose(floor[asset], expected[:, 2], atol=1e-12, rtol=0)
        expected_dd = _reference(risky[asset], safe[asset], [0] * 3, max_drawdown=.2)
        np.testing.assert_allclose(drawdown[asset], expected_dd[:, 2], atol=1e-12, rtol=0)
    mixed = RiskOptima.bt_mix(risky, safe, RiskOptima.drawdown_allocator, maxdd=.2)
    np.testing.assert_allclose(mixed, risky * drawdown + safe * (1 - drawdown), atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["shift dates", "replace scenario", "duplicate dates"])
def test_shape_alone_cannot_match_return_labels(mode):
    risky, safe = _returns()
    if mode == "shift dates":
        safe.index = safe.index + pd.Timedelta(days=1)
    elif mode == "replace scenario":
        safe = safe.rename(columns={"B": "C"})
    else:
        safe.index = pd.DatetimeIndex([DATES[0], DATES[0], DATES[-1]])
    with pytest.raises(ValueError, match="labels"):
        RiskOptima.run_cppi(risky, safe)
    with pytest.raises(ValueError, match="labels"):
        RiskOptima.bt_mix(risky, safe, RiskOptima.fixedmix_allocator, w1=.5)
    with pytest.raises(ValueError, match="labels"):
        RiskOptima.floor_allocator(risky, risky, .8, safe)


def test_batch_mix_aligns_labeled_allocator_weights_and_isolates_inputs():
    risky, safe = _returns()

    def allocator(first, second):
        first.iloc[0] = 9
        second.iloc[0] = 9
        return pd.DataFrame(.4, index=DATES[::-1], columns=["B", "A"])

    mixed = RiskOptima.bt_mix(risky, safe.iloc[::-1, ::-1], allocator)
    pd.testing.assert_frame_equal(mixed, .4 * risky + .6 * safe)
    with pytest.raises(ValueError, match="weights.*labels"):
        RiskOptima.bt_mix(risky, safe, lambda a, b: pd.DataFrame(.5, index=DATES, columns=["B", "C"]))


def test_point_in_time_allocator_receives_only_completed_periods():
    risky, safe = _returns()
    seen = []

    def allocate(first, second, *, date, threshold):
        assert all(first.index < date)
        pd.testing.assert_index_equal(first.index, second.index)
        seen.append((date, list(first.index)))
        weights = pd.Series(.5, index=first.columns) if first.empty else (first.iloc[-1] > threshold).astype(float)
        first.loc[date] = 99
        return weights.iloc[::-1]

    result = RiskOptima.bt_mix(risky, safe.iloc[::-1], allocate, point_in_time=True, threshold=0)
    np.testing.assert_allclose(result.to_numpy(), [[.05, -.095], [-.50, 0.], [0., .10]], atol=1e-12, rtol=0)
    assert seen == [(date, list(DATES[:i])) for i, date in enumerate(DATES)]


@pytest.mark.parametrize("weights", [pd.Series([.5, .5], index=["A", "other"]), pd.Series([np.nan, .5], index=["A", "B"]), [.5, .5]])
def test_point_in_time_allocator_validates_result(weights):
    risky, safe = _returns()
    with pytest.raises(ValueError, match="allocator"):
        RiskOptima.bt_mix(risky, safe, lambda *_args, **_kwargs: weights, point_in_time=True)


@pytest.mark.parametrize("kwargs, message", [({"m": -1}, "m must"), ({"start": 0}, "start must"), ({"drawdown": 1.1}, "drawdown"), ({"floor": -1}, "floor values")])
def test_cppi_validates_protection_inputs(kwargs, message):
    risky, safe = _returns()
    with pytest.raises(ValueError, match=message):
        RiskOptima.run_cppi(risky, safe, **kwargs)


@pytest.mark.parametrize("bad_return", [-1.01, np.nan, np.inf])
def test_cppi_rejects_invalid_simple_returns(bad_return):
    risky, safe = _returns()
    risky.iloc[1, 0] = bad_return
    with pytest.raises(ValueError, match="finite simple returns"):
        RiskOptima.run_cppi(risky, safe)


@given(current=st.floats(min_value=-1, max_value=2), future=st.floats(min_value=-1, max_value=2))
@settings(max_examples=30, deadline=None)
def test_current_and_future_returns_cannot_change_current_protection_weights(current, future):
    risky, safe = _returns()
    changed = risky.copy()
    changed.iloc[1, :] = current
    changed.iloc[2, :] = future
    for method in (RiskOptima.drawdown_allocator, RiskOptima.floor_allocator):
        args = (.2,) if method == RiskOptima.drawdown_allocator else (.8, safe * 0 + .95)
        expected = method(risky, safe, *args)
        actual = method(changed, safe, *args)
        pd.testing.assert_frame_equal(actual.iloc[:2], expected.iloc[:2])
