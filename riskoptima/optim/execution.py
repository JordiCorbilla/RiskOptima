"""Single-account foreign exchange, lot selection and execution reconciliation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .rebalance import RebalancePlan, _settings, plan_rebalance


@dataclass(frozen=True)
class LotRebalance:
    """Orders, opening lots and estimated lot disposals in base currency."""

    plan: RebalancePlan
    lots: pd.DataFrame
    orders: pd.DataFrame
    disposals: pd.DataFrame
    base_currency: str
    method: str
    cash_reserve: float


@dataclass(frozen=True)
class ExecutionReport:
    """Cumulative fills against one plan, marked at the original quotes."""

    positions: pd.DataFrame
    lots: pd.DataFrame
    disposals: pd.DataFrame
    cash_after: float
    value_after: float
    commission: float
    fx_fee: float
    cash_difference: float
    reserve_shortfall: float


def _table(data, name, required, positive, nonnegative=()):
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or not set(required) <= set(data):
        raise ValueError(f"{name} requires unique columns including {required}")
    if not data.index.is_unique or data.index.hasnans:
        raise ValueError(f"{name} requires unique non-missing IDs")
    frame = data.loc[:, required].copy()
    for key in (*positive, *nonnegative):
        values = pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or (values < 0).any() or (key in positive and (values == 0).any()):
            raise ValueError(f"invalid {name} {key}")
        frame[key] = values
    return frame


def _allocate(lots, sales, method):
    """Allocate aggregate sale proceeds at the asset's average net sale price."""
    remaining = lots.copy()
    rows = []
    for asset, sale in sales.iterrows():
        needed = -sale.quantity
        basis = lots.loc[lots.asset == asset].sort_values("acquired", kind="stable")
        if method == "highest_cost":
            basis = basis.sort_values("unit_basis", ascending=False, kind="stable")
        for key, lot in basis.iterrows():
            count = min(needed, lot.quantity)
            proceeds = count * sale.net_unit_price
            cost = count * lot.unit_basis
            rows.append((key, asset, count, proceeds, cost, proceeds - cost))
            remaining.at[key, "quantity"] -= count
            needed -= count
            if needed <= 0:
                break
        if needed > 1e-12:
            raise ValueError(f"insufficient lots for {asset}")
    columns = ["lot_id", "asset", "quantity", "net_proceeds", "basis", "gain"]
    return pd.DataFrame(rows, columns=columns), remaining.loc[remaining.quantity > 0]


def plan_lot_rebalance(
    lots: pd.DataFrame, cash: float, quotes: pd.DataFrame, target_weights, *,
    base_currency: str, method: str = "fifo", fx_cost_bps=0., trade_cost_bps=0., fixed_fee=0.,
    tolerance=.01, lot_size=1., min_trade_value=0., cash_reserve=0., allow_sells=True,
) -> LotRebalance:
    """Plan trades with automatic conversion into one base-currency cash balance.

    Index lots by ID with asset, acquired, quantity and base-currency unit_basis.
    Index quotes by asset with currency, local_price and fx_rate (base per local).
    Costs are per asset. FX costs apply to foreign trades only. Select FIFO or
    highest_cost after order sizing. Gains are accounting estimates before tax.
    """
    if method not in ("fifo", "highest_cost"):
        raise ValueError("method must be fifo or highest_cost")
    def currency_code(value):
        return isinstance(value, str) and len(value) == 3 and value.isascii() and value.isalpha() and value.isupper()

    if not currency_code(base_currency):
        raise ValueError("base_currency requires a three-letter uppercase currency code")
    opening = _table(lots, "lots", ["asset", "acquired", "quantity", "unit_basis"], ["quantity"], ["unit_basis"])
    opening["acquired"] = pd.to_datetime(opening.acquired, utc=True)
    marks = _table(quotes, "quotes", ["currency", "local_price", "fx_rate"], ["local_price", "fx_rate"])
    if opening.acquired.isna().any() or not opening.asset.isin(marks.index).all():
        raise ValueError("lots require acquisition dates and quoted assets")
    if not marks.currency.map(currency_code).all():
        raise ValueError("quotes require three-letter uppercase currency codes")
    if (marks.loc[marks.currency == base_currency, "fx_rate"] != 1).any():
        raise ValueError("base currency fx_rate must equal one")
    if (marks.groupby("currency").fx_rate.nunique() > 1).any():
        raise ValueError("use one fx_rate per currency for a snapshot")
    holdings = opening.groupby("asset", sort=False, observed=True).quantity.sum()
    labels = holdings.index.union(pd.Series(target_weights).index, sort=False)
    rates = pd.Series(_settings(fx_cost_bps, labels, "fx_cost_bps"), index=labels)
    rates = rates.where(marks.currency.reindex(labels) != base_currency, 0.)
    trading = pd.Series(_settings(trade_cost_bps, labels, "trade_cost_bps"), index=labels)
    plan = plan_rebalance(holdings, cash, marks.local_price * marks.fx_rate, target_weights,
                          trade_cost_bps=trading + rates, fixed_fee=fixed_fee, tolerance=tolerance,
                          lot_size=lot_size, min_trade_value=min_trade_value, cash_reserve=cash_reserve,
                          allow_sells=allow_sells)
    orders = plan.orders.join(marks)
    orders["fx_fee"] = orders.notional.abs() * rates.loc[orders.index] * 1e-4
    orders["commission"] = orders.fixed_fee + orders.notional.abs() * trading.loc[orders.index] * 1e-4
    sales = orders.loc[orders.quantity < 0].copy()
    sales["net_unit_price"] = (sales.notional + sales.estimated_cost) / sales.quantity
    disposals, _ = _allocate(opening, sales, method)
    return LotRebalance(plan, opening, orders, disposals, base_currency, method, cash_reserve)


def reconcile_fills(book: LotRebalance, fills: pd.DataFrame) -> ExecutionReport:
    """Recompute holdings from cumulative fills indexed by unique execution ID.

    Provide asset, executed_at, signed quantity, local_price, fx_rate, commission
    and fx_fee. Use the quoted currency and actual base-currency fees per fill.
    Each buy creates a new lot keyed by the execution ID. Partial fills leave
    signed quantities outstanding. Cash differences include unfilled orders.
    """
    columns = ["asset", "executed_at", "quantity", "local_price", "fx_rate", "commission", "fx_fee"]
    trades = _table(fills, "fills", columns, ["local_price", "fx_rate"], ["commission", "fx_fee"])
    trades["quantity"] = pd.to_numeric(trades.quantity, errors="coerce").astype(float)
    trades["executed_at"] = pd.to_datetime(trades.executed_at, utc=True)
    if trades.executed_at.isna().any() or not trades.asset.isin(book.orders.index).all():
        raise ValueError("fills require execution dates and planned assets")
    expected = trades.asset.map(book.orders.quantity)
    if not np.isfinite(trades.quantity).all() or (trades.quantity * expected <= 0).any():
        raise ValueError("fill quantity must be finite and match the order direction")
    domestic = trades.asset.map(book.orders.currency) == book.base_currency
    if (domestic & ((trades.fx_rate != 1) | (trades.fx_fee != 0))).any():
        raise ValueError("base currency fills require unit fx_rate and zero fx_fee")
    trades["amount"] = trades.quantity * trades.local_price * trades.fx_rate + trades.commission + trades.fx_fee
    if not np.isfinite(trades.amount).all():
        raise ValueError("fill amounts must be finite")
    totals = trades.groupby("asset", sort=False, observed=True)[["quantity", "amount"]].sum()
    positions = book.plan.positions[["price", "shares_before", "quantity", "target_weight"]].copy()
    positions["filled"] = totals.quantity.reindex(positions.index, fill_value=0.)
    rounding = 8 * np.finfo(float).eps * positions.quantity.abs()
    if (positions.filled.abs() > positions.quantity.abs() + rounding).any():
        raise ValueError("fills exceed planned quantity")
    complete = (positions.filled - positions.quantity).abs() <= rounding
    positions.loc[complete, "filled"] = positions.loc[complete, "quantity"]
    positions["remaining"] = positions.quantity - positions.filled
    positions["shares_after"] = positions.shares_before + positions.filled
    sales = totals.loc[totals.quantity < 0].copy()
    sales["net_unit_price"] = sales.amount / sales.quantity
    disposals, remaining = _allocate(book.lots, sales, book.method)
    for row in disposals.itertuples():
        if book.lots.at[row.lot_id, "acquired"] > trades.loc[trades.asset == row.asset, "executed_at"].min():
            raise ValueError("sale predates acquisition of a selected lot")
    buys = trades.loc[trades.quantity > 0].copy()
    if buys.index.isin(book.lots.index).any():
        raise ValueError("buy execution IDs must be distinct from opening lot IDs")
    buys["unit_basis"] = buys.amount / buys.quantity
    buys = buys.rename(columns={"executed_at": "acquired"})[book.lots.columns]
    lots = pd.concat([remaining, buys])
    cash = float(book.plan.cash_before - trades.amount.sum())
    marked = positions.shares_after * positions.price
    nav = float(cash + marked.sum())
    if not np.isfinite([cash, nav]).all() or nav <= 0:
        raise ValueError("executions require finite cash and positive account value")
    positions["weight_after"] = marked / nav
    positions["drift_after"] = positions.weight_after - positions.target_weight
    return ExecutionReport(positions, lots, disposals, cash, nav, float(trades.commission.sum()),
                           float(trades.fx_fee.sum()), cash - book.plan.cash_after,
                           max(0., book.cash_reserve - cash))
