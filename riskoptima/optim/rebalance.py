"""Cash-funded, lot-constrained portfolio rebalancing."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .covariance import _validate_covariance


class _Infeasible(ValueError):
    """A valid trading policy has no feasible orders."""


@dataclass(frozen=True)
class RebalancePlan:
    """Per-asset allocation changes and the resulting cash and modeled costs."""

    positions: pd.DataFrame
    cash_before: float
    cash_after: float
    value_before: float
    value_after: float
    total_cost: float
    turnover: float

    @property
    def orders(self) -> pd.DataFrame:
        """Inspect the buy and sell rows of the plan."""
        return self.positions.loc[self.positions["quantity"] != 0].copy()


def _series(value, name):
    if not isinstance(value, (pd.Series, Mapping)):
        raise ValueError(f"{name} must be a labeled Series or mapping")
    series = pd.Series(value if isinstance(value, pd.Series) else dict(value), dtype=float)
    missing = (any((codes < 0).any() for codes in series.index.codes)
               if isinstance(series.index, pd.MultiIndex) else series.index.hasnans)
    if missing or not series.index.is_unique:
        raise ValueError(f"{name} must have unique, non-missing asset labels")
    return series


def _settings(value, labels, name):
    if isinstance(value, Real):
        values = np.full(len(labels), value, dtype=float)
    else:
        values = _series(value, name).reindex(labels).to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must have a finite, non-negative value for every asset")
    return values


def _minimum_cost_lots(lot_value, shares, lots, values, lower, upper, cash, nav, bps, fixed, minimum, reserve, allow_sells):
    n = len(shares)
    identity = np.eye(n)
    zero = np.zeros((n, n))
    max_buy = np.floor(np.nextafter(nav / lot_value, np.inf))
    max_sell = np.floor(np.nextafter(shares / lots, np.inf)) if allow_sells else np.zeros(n)
    if np.any(max_buy >= 2**53):
        raise ValueError("lot_size is too small for reliable integer sizing")
    min_lots = np.maximum(1, np.ceil(np.nextafter(minimum / lot_value, -np.inf)))

    # Variables are buy lots, sell lots, and one binary indicator per side.
    bounds = Bounds(np.zeros(4 * n), np.r_[max_buy, max_sell, np.ones(2 * n)])
    buy_value = np.diag(lot_value)
    net = np.hstack((buy_value, -buy_value, zero, zero))
    lot_fee = lot_value * (bps * 1e-4)
    cost = np.r_[lot_fee, lot_fee, fixed, fixed]
    traded = np.r_[lot_value, lot_value, np.zeros(2 * n)]
    links = np.vstack((
        np.hstack((identity, zero, -np.diag(max_buy), zero)),
        np.hstack((zero, identity, zero, -np.diag(max_sell))),
        np.hstack((-identity, zero, np.diag(min_lots), zero)),
        np.hstack((zero, -identity, zero, np.diag(min_lots))),
        np.hstack((zero, zero, identity, identity)),
    ))
    # Express monetary rows on a common scale so that small fees near a
    # cash or weight boundary survive the solver's absolute tolerance.
    scale = 1e8 / max(nav, float(lot_value.max()), float(cost.max()))
    constraints = [
        LinearConstraint(links, -np.inf, np.r_[np.zeros(4 * n), np.ones(n)]),
        LinearConstraint((net.sum(axis=0) + cost) * scale, -np.inf, (cash - reserve) * scale),
        # Band bounds apply to end-of-trade NAV, which equals NAV less fees.
        LinearConstraint((net + lower[:, None] * cost) * scale, (lower * nav - values) * scale, np.inf),
        LinearConstraint((net + upper[:, None] * cost) * scale, -np.inf, (upper * nav - values) * scale),
    ]

    def solve(objective, rules):
        options = {"mip_rel_gap": 0.0}
        result = milp(objective, integrality=np.ones(4 * n), bounds=bounds, constraints=rules, options=options)
        if result.status == 2:
            # HiGHS presolve can discard a feasible whole-lot trade with mixed fees.
            # Confirm infeasibility on the original model with the same tolerances.
            return milp(objective, integrality=np.ones(4 * n), bounds=bounds, constraints=rules,
                        options={**options, "presolve": False})
        return result

    has_fees = np.any(cost > 0)
    objective = cost / cost.max() if has_fees else traded / lot_value.max()
    result = solve(objective, constraints)
    if result.status == 2:
        raise _Infeasible("No rebalance satisfies the weight bands, trading rules and cash reserve")
    if not result.success:
        raise RuntimeError(f"Rebalance optimization failed: {result.message}")
    decision = np.rint(result.x)
    if has_fees:
        optimum = cost @ decision
        if optimum >= nav:
            raise _Infeasible("No rebalance satisfies the weight bands, trading rules and cash reserve")
        tie = solve(traded / lot_value.max(), [
            *constraints,
            LinearConstraint(objective, -np.inf, objective @ decision),
        ])
        if tie.success:
            candidate = np.rint(tie.x)
            if cost @ candidate <= np.nextafter(optimum, np.inf):
                decision = candidate
    return decision[:n] - decision[n:2 * n]


def plan_rebalance(
    holdings: pd.Series | Mapping, cash: float, prices: pd.Series | Mapping, target_weights: pd.Series | Mapping, *,
    tolerance: float | pd.Series | Mapping = 0.01, lot_size: float | pd.Series | Mapping = 1.0,
    trade_cost_bps: float | pd.Series | Mapping = 0.0, fixed_fee: float | pd.Series | Mapping = 0.0,
    min_trade_value: float | pd.Series | Mapping = 0.0, cash_reserve: float = 0.0, allow_sells: bool = True,
) -> RebalancePlan:
    """Minimize modeled linear trading costs within post-cost weight bands.

    Use a single currency and decimal weights. Tolerance is an absolute
    weight difference. Per-asset settings accept scalars or labeled values.
    Orders are multiples of lot_size, and a fixed fee applies per nonzero
    order. With allow_sells=False, buys are funded by available cash only.
    At the specified prices, the solution respects cash and lot constraints
    and uses traded notional to break cost ties. Infeasible requests raise
    ValueError.
    """
    return _plan(holdings, cash, prices, target_weights, tolerance, lot_size, trade_cost_bps, fixed_fee,
                 min_trade_value, cash_reserve, allow_sells)


def _plan(holdings, cash, prices, target_weights, tolerance, lot_size, trade_cost_bps, fixed_fee,
          min_trade_value, cash_reserve, allow_sells, *, hold=False):
    current = _series(holdings, "holdings")
    targets = _series(target_weights, "target_weights")
    labels = current.index.union(targets.index, sort=False)
    if labels.empty:
        raise ValueError("at least one holding or target asset is required")
    if not np.isfinite([cash, cash_reserve]).all() or min(cash, cash_reserve) < 0:
        raise ValueError("cash and cash_reserve must be finite and non-negative")

    shares = current.reindex(labels, fill_value=0).to_numpy()
    target = targets.reindex(labels, fill_value=0).to_numpy()
    marks = _series(prices, "prices").reindex(labels).to_numpy()
    if not np.isfinite(shares).all() or (shares < 0).any():
        raise ValueError("holdings must be finite and non-negative")
    if not np.isfinite(target).all() or (target < 0).any() or target.sum() > 1 + 1e-12:
        raise ValueError("target_weights must be finite and non-negative and sum to at most one")
    if not np.isfinite(marks).all() or (marks <= 0).any():
        raise ValueError("prices must be finite and positive for every asset")
    band = _settings(tolerance, labels, "tolerance")
    lots = _settings(lot_size, labels, "lot_size")
    bps = _settings(trade_cost_bps, labels, "trade_cost_bps")
    fixed = _settings(fixed_fee, labels, "fixed_fee")
    minimum = _settings(min_trade_value, labels, "min_trade_value")
    if np.any(lots <= 0):
        raise ValueError("lot_size must be positive for every asset")

    values = shares * marks
    nav = float(cash + values.sum())
    lot_value = lots * marks
    if not np.isfinite(nav) or nav <= 0 or not np.isfinite(lot_value).all() or (lot_value <= 0).any():
        raise ValueError("portfolio value and lot notionals must be finite and positive")
    lower, upper = np.maximum(target - band, 0), np.minimum(target + band, 1)
    if hold:
        # Mark the opening book even if it violates the requested policy.
        counts = np.zeros_like(shares)
        lower, upper, cash_reserve = np.zeros_like(shares), np.ones_like(shares), 0.0
    else:
        counts = _minimum_cost_lots(lot_value, shares, lots, values, lower, upper, cash, nav, bps, fixed,
                                minimum, cash_reserve, allow_sells)
    quantities = counts * lots
    notionals = quantities * marks
    variable_costs = np.abs(notionals) * (bps * 1e-4)
    order_fees = np.where(counts != 0, fixed, 0)
    costs = variable_costs + order_fees
    after_shares = shares + quantities
    total_cost = float(costs.sum())
    cash_after = float(cash - notionals.sum() - total_cost)
    after_value = nav - total_cost
    money_tol = max(1e-8, 32 * np.finfo(float).eps * nav)
    if (after_value <= 0 or cash_after < cash_reserve - money_tol
            or (after_shares < -32 * np.finfo(float).eps * np.maximum(shares, lots)).any()
            or (np.abs(notionals[counts != 0]) < minimum[counts != 0] - money_tol).any()
            or (not allow_sells and (counts < 0).any())):
        raise RuntimeError("Rounded rebalance violates cash or lot constraints")
    cash_after = max(cash_after, cash_reserve)
    after_shares = np.maximum(after_shares, 0)
    after_weights = after_shares * marks / after_value
    if ((after_weights < lower - money_tol / after_value)
            | (after_weights > upper + money_tol / after_value)).any():
        raise RuntimeError("Rounded rebalance violates post-cost weight bands")
    positions = pd.DataFrame({
        "price": marks, "shares_before": shares, "shares_after": after_shares,
        "side": np.select([counts > 0, counts < 0], ["BUY", "SELL"], default="HOLD"),
        "quantity": quantities, "notional": notionals, "variable_cost": variable_costs,
        "fixed_fee": order_fees, "estimated_cost": costs,
        "weight_before": values / nav, "target_weight": target, "weight_after": after_weights,
        "drift_after": after_weights - target,
    }, index=labels)
    return RebalancePlan(positions, cash, cash_after, nav, after_value, total_cost, float(np.abs(notionals).sum() / nav))


@dataclass(frozen=True)
class RebalanceComparison:
    """Same-snapshot policy outcomes and plans, including the opening book."""

    summary: pd.DataFrame
    plans: dict[str, RebalancePlan]
    selected: str | None

    @property
    def selected_plan(self) -> RebalancePlan | None:
        return None if self.selected is None else self.plans[self.selected]


def compare_rebalance_options(
    holdings, cash: float, prices, target_weights, *, cov: pd.DataFrame, tolerance=0.01, lot_size=1.0,
    trade_cost_bps=0.0, fixed_fee=0.0, min_trade_value=0.0, cash_reserve: float = 0.0,
) -> RebalanceComparison:
    """Compare hold, buys only and unrestricted long-only trading on one account.

    Use annual decimal return covariance, with row and column labels covering
    holdings and targets. Untagged matrices are assumed annual. Cash has zero
    volatility. Tracking error is relative to the target including residual cash.
    Select the least modeled cost among compliant plans, breaking ties by gross
    turnover then policy order. Risk is reported separately from cost. If no
    choice meets the policy, selected and selected_plan are None.
    """
    args = (holdings, cash, prices, target_weights, tolerance, lot_size, trade_cost_bps, fixed_fee,
            min_trade_value, cash_reserve)
    baseline = _plan(*args, allow_sells=False, hold=True)
    labels = baseline.positions.index
    if not isinstance(cov, pd.DataFrame):
        raise ValueError("cov must be a labeled annual covariance DataFrame")
    matrix = _validate_covariance(cov, require_annualized=True)
    if not labels.isin(matrix.index).all():
        raise ValueError("covariance must cover all holdings and targets")
    values = matrix.loc[labels, labels].to_numpy()
    bands = _settings(tolerance, labels, "tolerance")

    def volatility(weights):
        return float(np.sqrt(max(float(weights @ values @ weights), 0.0)))

    plans = {}
    rows = {}
    eligible = []
    for name in ("hold", "cash_only", "minimum_cost"):
        try:
            plan = baseline if name == "hold" else _plan(*args, allow_sells=name == "minimum_cost")
        except _Infeasible as exc:
            rows[name] = {"feasible": False, "reason": str(exc)}
            continue
        plans[name] = plan
        positions = plan.positions
        drift = positions["drift_after"].to_numpy()
        money_tol = max(1e-8, 32 * np.finfo(float).eps * plan.value_before)
        reasons = []
        if (np.abs(drift) > bands + money_tol / plan.value_after).any():
            reasons.append("outside weight bands")
        if plan.cash_after < cash_reserve - money_tol:
            reasons.append("below cash reserve")
        if not reasons:
            eligible.append(name)
        rows[name] = {
            "feasible": not reasons, "reason": ", ".join(reasons),
            "total_cost": plan.total_cost, "turnover": plan.turnover,
            "cash_after": plan.cash_after, "value_after": plan.value_after,
            "max_abs_drift": float(np.abs(drift).max()),
            "volatility": volatility(positions["weight_after"].to_numpy()),
            "tracking_error": volatility(drift),
        }
    selected = min(eligible, key=lambda k: (plans[k].total_cost, plans[k].turnover), default=None)
    return RebalanceComparison(pd.DataFrame.from_dict(rows, orient="index"), plans, selected)
