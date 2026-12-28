###############################################################################
#                                  engine.py                                   
###############################################################################
# Product: RiskOptima
# Author: Jordi Corbilla
# Description: RiskOptima module
###############################################################################

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from riskoptima.core.types import BacktestConfig
from riskoptima.optim.costs import SimpleCostModel
from .portfolio import PortfolioState
from .strategy import Strategy


def _should_rebalance(date: pd.Timestamp, rule: str, last_reb_date: Optional[pd.Timestamp]) -> bool:
    normalized_rule = str(rule).upper()
    if normalized_rule == "D":
        return True
    if normalized_rule == "M":
        return last_reb_date is None or date.to_period("M") != last_reb_date.to_period("M")
    if normalized_rule == "W":
        return last_reb_date is None or date.to_period("W") != last_reb_date.to_period("W")
    if last_reb_date is None:
        return True
    return False


def _fund_orders(orders, prices, cash, cost_model, prior_adv, slippage_rate, cash_limited):
    def settle(shares):
        signed = shares * prices
        absolute = np.abs(signed)
        fees = sum(cost_model.estimate_cost(float(value), adv=float(volume) if np.isfinite(volume) else None)
                   for value, volume in zip(absolute, prior_adv, strict=True) if value)
        fees += float(absolute.sum() * slippage_rate)
        return fees, cash - float(signed.sum()) - fees

    fees, cash_after = settle(orders)
    if not cash_limited or cash_after >= 0:
        return orders, fees, cash_after

    sells = np.minimum(orders, 0)
    buys = np.maximum(orders, 0)
    fees, cash_after = settle(sells)
    if cash_after < 0:
        return np.zeros_like(orders), 0.0, cash

    # Scale buys to the available proceeds after sales, fees and slippage.
    best = sells
    low, high = 0.0, 1.0
    for _ in range(52):
        mid = (low + high) / 2
        trial = sells + mid * buys
        trial_fees, trial_cash = settle(trial)
        if trial_cash >= 0:
            low = mid
            best, fees, cash_after = trial, trial_fees, trial_cash
        else:
            high = mid
    return best, fees, cash_after


def _size_targets(weights: pd.Series, assets: pd.Index, absolute: bool) -> pd.Series:
    if not weights.index.is_unique:
        raise ValueError("target weight labels must be unique")
    if absolute:
        if not weights.index.isin(assets).all():
            raise ValueError("absolute target weights contain unknown asset labels")
        weights = pd.to_numeric(weights, errors="coerce")
        if np.iscomplexobj(weights) or not np.isfinite(weights.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError("target weights must be finite and real")
        if weights.lt(0).any() or weights.sum() > 1 + 1e-12:
            raise ValueError("absolute target weights must be non-negative and sum to at most one")
        return weights.reindex(assets, fill_value=0.0)

    weights = weights.reindex(assets).fillna(0.0)
    if not np.isfinite(weights).all():
        raise ValueError("target weights must be finite")
    total = weights.sum()
    return weights / total if total != 0 else weights


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    config: Optional[BacktestConfig] = None,
    cost_model: Optional[SimpleCostModel] = None,
    adv: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute at the current bar using strategy prices strictly before that bar.

    Past observations before config.start can warm up a strategy. Missing
    quotes use the last close for valuation and cannot execute trades.
    ADV observations must also precede execution. Strategy history excludes
    arbitrary DataFrame attributes, which can describe future observations.
    For cash-funded long-only positions, buys are reduced when needed to
    fund trading costs and slippage from cash and modeled sale proceeds.
    With absolute target weights, the unallocated part of pre-trade
    portfolio value is kept for cash before costs. Missing quotes can
    limit execution of asset and cash targets.
    """
    if config is None:
        config = BacktestConfig()
    if cost_model is None:
        cost_model = SimpleCostModel()

    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame")
    if not np.isfinite(config.initial_cash) or config.initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    if not np.isfinite(config.slippage_bps) or config.slippage_bps < 0:
        raise ValueError("slippage_bps must be non-negative and finite")
    if config.target_weight_mode not in {"normalize", "absolute"}:
        raise ValueError("target_weight_mode must be 'normalize' or 'absolute'")
    absolute = config.target_weight_mode == "absolute"

    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.hasnans:
        raise ValueError("prices must have a DatetimeIndex without missing timestamps")
    if not prices.index.is_unique or not prices.columns.is_unique:
        raise ValueError("price timestamps and asset labels must be unique")

    quotes = prices.sort_index().apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if config.end is not None:
        quotes = quotes.loc[quotes.index <= config.end]
    if (quotes <= 0).any().any():
        raise ValueError("prices must be strictly positive")
    history = quotes.ffill()
    history.attrs.clear()
    data = history if config.start is None else history.loc[history.index >= config.start]
    if data.dropna(how="all").empty:
        raise ValueError("prices must contain at least one finite observation as of the requested period")

    assets = data.columns
    if adv is not None:
        if not isinstance(adv.index, pd.DatetimeIndex) or adv.index.hasnans:
            raise ValueError("ADV must have a DatetimeIndex without missing timestamps")
        if not adv.index.is_unique or not adv.columns.is_unique:
            raise ValueError("ADV timestamps and asset labels must be unique")
        adv_data = adv.reindex(columns=assets).sort_index().apply(pd.to_numeric, errors="coerce")
        adv_data = adv_data.where(np.isfinite(adv_data) & adv_data.gt(0)).ffill()
        adv_positions = adv_data.index.searchsorted(data.index, side="left") - 1

    positions = pd.Series(0.0, index=assets)
    state = PortfolioState(positions=positions, cash=config.initial_cash)

    equity_rows = []
    weights_rows = []
    last_reb_date = None

    for offset, (date, row) in enumerate(data.iterrows()):
        price_row = row.dropna()
        if price_row.empty:
            continue

        port_value = state.value(price_row)
        costs = 0.0
        turnover = 0.0

        if _should_rebalance(date, config.rebalance_rule, last_reb_date):
            cutoff = history.index.searchsorted(date)
            snapshot = PortfolioState(positions=state.positions.copy(), cash=state.cash)
            target_weights = strategy.generate_target_weights(date, history.iloc[:cutoff].copy(), state=snapshot)
            target_weights = _size_targets(target_weights, assets, absolute)

            target_values = target_weights * port_value
            tradable = quotes.loc[date].notna()
            marked_prices = price_row.reindex(assets)
            if not tradable.all():
                frozen_value = (state.positions[~tradable] * marked_prices[~tradable]).sum()
                cash_target = max(1.0 - target_weights.sum(), 0.0) * port_value if absolute else 0.0
                available_value = max(port_value - frozen_value - cash_target, 0.0)
                target_net_value = target_values[tradable].sum()
                if target_net_value > available_value:
                    target_values = target_values * (available_value / target_net_value)
            target_shares = (target_values / marked_prices).where(tradable, state.positions)

            orders = (target_shares - state.positions).to_numpy()
            marks = marked_prices.fillna(0).to_numpy()
            prior_adv = np.full(len(assets), np.nan)
            if adv is not None and adv_positions[offset] >= 0:
                prior_adv = adv_data.iloc[adv_positions[offset]].to_numpy(dtype=float, na_value=np.nan)
            cash_limited = state.cash >= 0 and state.positions.ge(0).all() and target_shares.ge(0).all()
            filled, costs, state.cash = _fund_orders(
                orders, marks, state.cash, cost_model, prior_adv, config.slippage_bps * 1e-4, cash_limited,
            )
            turnover = float(np.abs(filled * marks).sum() / port_value) if port_value > 0 else 0.0
            state.positions = state.positions + filled
            last_reb_date = date

        port_value = state.value(price_row)
        asset_values = state.positions * price_row.reindex(assets).fillna(0.0)
        weights = asset_values / port_value if port_value != 0 else pd.Series(0.0, index=assets)

        equity_rows.append(
            {
                "Date": date,
                "PortfolioValue": port_value,
                "Cash": state.cash,
                "Costs": costs,
                "Turnover": turnover,
            }
        )
        weights_rows.append(weights.rename(date))

    equity_curve = pd.DataFrame(equity_rows).set_index("Date")
    weights_history = pd.DataFrame(weights_rows)
    return equity_curve, weights_history
