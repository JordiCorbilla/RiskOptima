"""Historical information boundaries and credit probability validation."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskoptima.backtest import Strategy, as_of_observations, run_backtest
from riskoptima.credit import simulate_rating_migration, validate_transition_matrix
from riskoptima.risk import FactorRiskModel

DATES = pd.date_range("2025-01-01", periods=8, tz="UTC")


def test_future_factors_and_trailing_empty_assets_do_not_change_fit():
    factors = pd.DataFrame({"F": [-.01, .01, -.01, .01, .1, -.1]}, index=DATES[:6])
    assets = factors.iloc[:4].rename(columns={"F": "A"}).reindex(DATES)
    fit = FactorRiskModel(factors.iloc[::-1]).fit(assets.iloc[::-1])
    np.testing.assert_allclose(fit.covariance_matrix(), .0004 / 3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fit.covariance_matrix(periods_per_year=252), .0336, rtol=0, atol=1e-12)


def test_preserve_earlier_factor_window():
    f = pd.DataFrame({"F": [.04, -.01, .02, -.02, .01, .7]}, index=DATES[:6])
    model = FactorRiskModel(f).fit(f.iloc[1:5].rename(columns={"F": "A"}))
    assert model.factor_cov.iloc[0, 0] == pytest.approx(f.F.iloc[:5].var(), rel=0, abs=1e-12)


def test_strategy_cannot_read_future_attributes_or_mutate_inputs():
    frame = pd.DataFrame({"A": [100., 105., 110.]}, index=DATES[:3])
    frame.attrs["full_history"] = frame.A.tolist()
    seen = []

    class Inspect(Strategy):
        def generate_target_weights(self, date, prices, state=None):
            assert not prices.attrs and (prices.index < date).all()
            seen.append(prices.A.tolist())
            prices.attrs["leak"] = 1
            prices.iloc[:] = -1
            return pd.Series({"A": 0.})

    run_backtest(frame, Inspect())
    assert seen == [[], [100.], [100., 105.]]
    assert frame.attrs["full_history"] == frame.A.tolist() == [100., 105., 110.]


def feed():
    return pd.DataFrame({"observed_at": DATES[[0, 1, 0]], "available_at": DATES[[2, 3, 4]],
                         "value": [1., 2., np.nan], "source": ["first", "other", "withdrawn"]})


def test_vintages_strict_cutoff_provenance_and_missing_revision():
    releases = feed().iloc[::-1]
    releases.attrs["future"] = 1
    assert as_of_observations(releases, DATES[2]).empty
    before = as_of_observations(releases, DATES[4].tz_convert("US/Eastern"))
    assert before.source.tolist() == ["first", "other"]
    assert not before.attrs
    after = as_of_observations(releases, DATES[5])
    assert after.source.tolist() == ["withdrawn", "other"]
    assert pd.isna(after.value.iloc[0])
    assert releases.attrs["future"] == 1


@given(st.lists(st.integers(-100, 100), min_size=1, max_size=7), st.integers(0, 7))
@settings(max_examples=35, deadline=None)
def test_revision_selection_matches_scalar_scan(values, cutoff):
    rows = [{"observed_at": DATES[i % 2], "available_at": DATES[i + 1], "value": value}
            for i, value in enumerate(values)]
    expected = {row["observed_at"]: row["value"] for row in rows if row["available_at"] < DATES[cutoff]}
    selected = as_of_observations(pd.DataFrame(rows[::-1]), DATES[cutoff])
    assert selected.set_index("observed_at").value.to_dict() == expected


def test_invalid_release_timestamps():
    with pytest.raises(ValueError, match="duplicate"):
        as_of_observations(pd.concat([feed(), feed()]), DATES[5])
    with pytest.raises(ValueError, match="precede"):
        as_of_observations(feed().assign(available_at=DATES[0]), DATES[5])
    with pytest.raises(ValueError, match="compatible"):
        as_of_observations(feed(), DATES[5].tz_localize(None))
    with pytest.raises(ValueError, match="valid"):
        as_of_observations(feed().assign(observed_at=pd.NaT), DATES[5])


@pytest.mark.parametrize("delta", [5e-6, -5e-6, 2e-8, -2e-8])
def test_sampler_and_validator_reject_invalid_row_mass(delta):
    matrix = [[.9, .1 + delta], [0., 1.]]
    with pytest.raises(ValueError, match="sum"):
        validate_transition_matrix(matrix)
    with pytest.raises(ValueError, match="sum"):
        simulate_rating_migration([0], matrix, 1, random_state=1)


def test_roundoff_within_absolute_tolerance_is_sampleable():
    matrix = [[.9, .100000005], [0., 1.]]
    assert validate_transition_matrix(matrix)
    draws = [simulate_rating_migration([0], matrix, 5, random_state=42) for _ in range(2)]
    pd.testing.assert_frame_equal(*draws)
