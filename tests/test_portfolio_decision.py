"""Independent accounting for the shared portfolio scenario."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples.portfolio_decision import decision_report, load_portfolio


def test_portfolio_decision_cash_fees_and_stress():
    settings, funds = load_portfolio()
    exposure, correlations, result = decision_report(settings, funds)
    # GBP 74,600 equity and 25,400 bonds lose 7,460 and 762 respectively.
    assert exposure["Stress P&L (GBP)"].sum() == pytest.approx(-8222, abs=1e-9, rel=0)
    assert exposure["Volatility (pp)"].sum() == pytest.approx(
        100 * result.summary.loc["hold", "volatility"] * 102000 / 100000, abs=1e-12, rel=0
    )
    np.testing.assert_allclose(np.diag(correlations), 1, atol=1e-12, rtol=0)
    assert result.selected == "minimum_cost"
    plan = result.selected_plan
    orders = plan.orders.quantity
    assert orders[orders > 0].sum() == 72
    assert orders[orders < 0].sum() == -37
    assert plan.total_cost == pytest.approx((72 + 37) * 50 * .001, abs=1e-10, rel=0)
    assert plan.cash_after == pytest.approx(2000 + (37 - 72) * 50 - 5.45, abs=1e-10, rel=0)
    assert plan.value_after == pytest.approx(102000 - 5.45, abs=1e-9, rel=0)
    assert plan.positions.drift_after.abs().max() <= .02 + 1e-12


def test_reordered_inputs_and_no_trade(tmp_path):
    settings, funds = load_portfolio()
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps(dict(settings, assets=funds.iloc[::-1].reset_index().to_dict("records"))))
    _, other = load_portfolio(path)
    pd.testing.assert_frame_equal(funds, other)
    _, _, comparison = decision_report(settings, other.assign(target_pct=other.weight_pct))
    assert comparison.selected == "hold"
    assert comparison.selected_plan.orders.empty


@pytest.mark.parametrize("field,value", [
    ("price", 0), ("weight_pct", -1), ("target_pct", 101), ("ticker", "wrong"),
    ("equity_fraction", 1.2), ("market_cap", None),
])
def test_bad_portfolio_input(tmp_path, field, value):
    settings, funds = load_portfolio()
    records = funds.reset_index().to_dict("records")
    records[0][field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(dict(settings, assets=records)))
    with pytest.raises(ValueError):
        load_portfolio(path)


def test_public_notebooks_do_not_load_personal_files():
    for path in Path(__file__).resolve().parents[1].glob("*.ipynb"):
        data = json.loads(path.read_text(encoding="utf8"))
        for cell in data["cells"]:
            assert "Personal-Portfolio" not in "".join(cell["source"]), path
            for output in cell.get("outputs", []):
                text = "".join(output.get("text", []))
                assert "User percentages" not in text and "Historical dashboard proportions" not in text, path
