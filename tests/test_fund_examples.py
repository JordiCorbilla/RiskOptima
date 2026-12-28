from io import StringIO

import numpy as np
import pandas as pd
import pytest

from examples.fund_portfolio import FUNDS, allocation, case_study, scenario


def csv(values):
    return StringIO(values.to_csv(index_label="fund"))


def test_fund_snapshot_and_override_are_labelled():
    frame = pd.DataFrame({"snapshot_weight": range(1, 12), "allocation_pct": ""}, index=list(FUNDS))
    weights, _ = allocation(csv(frame.iloc[::-1]))
    np.testing.assert_allclose(weights, np.arange(1, 12) / 66, rtol=0, atol=1e-15)
    frame["allocation_pct"] = [10] * 10 + [0]
    assert allocation(csv(frame))[0].iloc[-1] == 0
    for bad in (frame.iloc[:-1], pd.concat([frame, frame]), frame.assign(allocation_pct=1)):
        with pytest.raises(ValueError):
            allocation(csv(bad))
    for invalid in ("", -1, np.inf, "NaN"):
        with pytest.raises(ValueError):
            allocation(csv(frame.assign(allocation_pct=[invalid] + [10] * 10)))


def test_seeded_fund_examples():
    pd.testing.assert_frame_equal(scenario(), scenario())
    for topic in range(1, 20):
        frame = case_study(topic)
        assert list(frame.index) == list(FUNDS)
        assert frame["Scenario GBP"].sum() == pytest.approx(100000, abs=.055, rel=0)
    # Each displayed trade was rounded to a penny.
    assert abs(case_study(15)["Restore mix (+buy / -sell) GBP"].sum()) <= .055


def test_case_study_uses_input_weights_by_ticker():
    from examples.fund_portfolio import FUND_BY_TICKER, fund_weights

    table = pd.DataFrame({"Asset": list(FUND_BY_TICKER), "Weight": 0.0})
    table.loc[table.Asset == "0P0000TKZO.L", "Weight"] = .7
    table.loc[table.Asset == "0P0000TKZM.L", "Weight"] = .3
    weights = fund_weights(table.iloc[::-1])
    result = case_study(2, weights=weights, gbp=1000)
    assert result.loc["LifeStrategy 100", "Weight %"] == 70
    assert result.loc["LifeStrategy 80", "Scenario GBP"] == 300
    assert result["Scenario GBP"].sum() == 1000
    with pytest.raises(ValueError):
        fund_weights(table.iloc[:-1])
    with pytest.raises(ValueError):
        case_study(2, weights=weights * 100)
    with pytest.raises(ValueError):
        case_study(2, weights=weights, path="ignored.csv")
