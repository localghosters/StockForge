"""Rolling, long-only portfolio simulation on dated asset return observations."""

import math

import numpy as np
import pandas as pd

from portfolio.allocation import AllocationError, allocate_weights
from portfolio.risk import analyze_portfolio, drawdown_series

REBALANCE_FREQUENCIES = ("daily", "weekly", "monthly", "quarterly", "yearly")


def _validate_returns(returns):
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty DataFrame")
    if returns.columns.has_duplicates:
        raise ValueError("asset names must be unique")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must use a DatetimeIndex")
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("return dates must be unique and sorted in ascending order")
    try:
        numeric = returns.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("asset returns must be numeric") from exc
    finite = numeric.to_numpy()
    if np.isinf(finite).any():
        raise ValueError("asset returns cannot contain infinite values")
    if (numeric < -1).any().any():
        raise ValueError("asset returns cannot be below -100%")
    complete = numeric.dropna(how="any")
    if complete.empty:
        raise ValueError("no dates have complete return observations for all assets")
    return numeric, complete


def _period_key(value, frequency):
    timestamp = pd.Timestamp(value)
    if frequency == "buy_hold":
        return "buy_hold"
    if frequency == "daily":
        return timestamp
    if frequency == "weekly":
        iso = timestamp.isocalendar()
        return (int(iso.year), int(iso.week))
    period = {"monthly": "M", "quarterly": "Q", "yearly": "Y"}[frequency]
    return timestamp.to_period(period)


def _simulate(returns, target_for_date, frequency, fee_rate, cash_rate, periods_per_year,
              initial_target=None):
    assets = list(returns.columns)
    weights = np.zeros(len(assets), dtype=float)
    rows, target_rows, rebalance_rows = [], [], []
    previous_period = None
    equity = 1.0
    cash_daily = cash_rate / periods_per_year

    for position, (date, observed) in enumerate(returns.iterrows()):
        key = _period_key(date, frequency)
        should_rebalance = position == 0 or key != previous_period
        turnover = 0.0
        if should_rebalance:
            try:
                target_series = (
                    initial_target if position == 0 and initial_target is not None
                    else target_for_date(date)
                )
                target = target_series.reindex(assets).to_numpy(dtype=float)
                if (not np.isfinite(target).all() or (target < -1e-10).any()
                        or target.sum() > 1 + 1e-8):
                    raise ValueError("allocation returned invalid long-only weights")
                target = np.clip(target, 0.0, 1.0)
                turnover = float(np.abs(target - weights).sum())
                weights = target
                cash_weight = max(0.0, 1.0 - float(weights.sum()))
                rebalance_rows.append({
                    "date": date,
                    "turnover": turnover,
                    "cash_weight": cash_weight,
                    **dict(zip(assets, weights)),
                })
            except (AllocationError, ValueError) as exc:
                if position == 0:
                    raise ValueError(f"initial portfolio allocation failed on {date.date()}: {exc}") from exc
                rebalance_rows.append({
                    "date": date,
                    "turnover": 0.0,
                    "cash_weight": max(0.0, 1.0 - float(weights.sum())),
                    "warning": str(exc),
                    **dict(zip(assets, weights)),
                })
        previous_period = key

        cash_weight = max(0.0, 1.0 - float(weights.sum()))
        cash_return = cash_daily
        asset_returns = observed.to_numpy(dtype=float)
        gross_return = float(weights @ asset_returns + cash_weight * cash_return)
        cost_fraction = fee_rate * turnover
        if cost_fraction >= 1:
            raise ValueError("transaction costs exceed portfolio capital on a rebalance")
        net_return = (1 + gross_return) * (1 - cost_fraction) - 1
        if not math.isfinite(net_return) or net_return <= -1:
            raise ValueError(f"portfolio equity became invalid on {date.date()}")

        equity *= 1 + net_return
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError(f"portfolio equity exceeded numeric range on {date.date()}")
        rows.append({
            "date": date,
            "portfolio_return": net_return,
            "gross_return": gross_return,
            "transaction_cost": cost_fraction,
            "turnover": turnover,
            "equity": equity,
        })
        target_rows.append({"date": date, **dict(zip(assets, weights)), "cash": cash_weight})

        # A buy-and-hold position drifts naturally; rebalanced portfolios also
        # drift between their scheduled target-weight dates.
        asset_values = weights * (1 + asset_returns)
        cash_value = cash_weight * (1 + cash_return)
        denominator = float(asset_values.sum() + cash_value)
        if denominator <= 0 or not math.isfinite(denominator):
            raise ValueError(f"portfolio weights cannot be marked after {date.date()}")
        weights = asset_values / denominator

    daily = pd.DataFrame(rows).set_index("date")
    daily["drawdown"] = drawdown_series(daily["portfolio_return"])
    return {
        "daily": daily,
        "weights": pd.DataFrame(target_rows).set_index("date"),
        "rebalances": pd.DataFrame(rebalance_rows).set_index("date"),
    }


def backtest_portfolio(
    returns,
    method="equal_weight",
    lookback=126,
    min_observations=60,
    rebalance="monthly",
    fee_rate=0.001,
    cash_rate=0.0,
    min_weight=0.0,
    max_weight=1.0,
    risk_free_rate=None,
    start=None,
    periods_per_year=252,
    cash_reserve=0.0,
):
    """Run a trailing-window allocation backtest with explicit one-period lag.

    Return rows are period-end observations. A target for a row uses only rows
    strictly before it; weights are held for that row's return. For direct return
    inputs, dates missing any asset return are excluded from estimation and
    simulation rather than filled with invented returns.
    """
    numeric, complete = _validate_returns(returns)
    try:
        lookback = int(lookback)
        min_observations = int(min_observations)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("lookback and min_observations must be integers") from exc
    if lookback < 2 or min_observations < 2 or min_observations > lookback:
        raise ValueError("require 2 <= min_observations <= lookback")
    if rebalance not in REBALANCE_FREQUENCIES:
        raise ValueError(f"rebalance must be one of {', '.join(REBALANCE_FREQUENCIES)}")
    try:
        fee_rate = float(fee_rate)
        cash_rate = float(cash_rate)
        periods_per_year = float(periods_per_year)
        risk_free_rate = cash_rate if risk_free_rate is None else float(risk_free_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("rates and periods_per_year must be numeric") from exc
    for name, value in (("fee_rate", fee_rate), ("cash_rate", cash_rate)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if periods_per_year <= 0 or not math.isfinite(periods_per_year):
        raise ValueError("periods_per_year must be finite and positive")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")

    if start is None:
        first_position = min_observations
    else:
        first_position = int(complete.index.searchsorted(pd.Timestamp(start), side="left"))
    if first_position >= len(complete):
        raise ValueError("no scored observations remain after the requested start date")
    if first_position < min_observations:
        available = first_position
        raise ValueError(
            f"only {available} complete observations precede the scored period; "
            f"need {min_observations}"
        )

    scored = complete.iloc[first_position:].copy()
    assets = list(scored.columns)

    def target_for_date(date, selected_method=method):
        history = complete.loc[complete.index < date].tail(lookback)
        return allocate_weights(
            history,
            method=selected_method,
            min_weight=min_weight,
            max_weight=max_weight,
            risk_free_rate=risk_free_rate,
            min_observations=min_observations,
            cash_reserve=cash_reserve,
        )

    def equal_target(date):
        history = complete.loc[complete.index < date].tail(lookback)
        return allocate_weights(
            history, "equal_weight", min_weight, max_weight,
            min_observations=min_observations,
            cash_reserve=cash_reserve,
        )

    selected = _simulate(scored, target_for_date, rebalance, fee_rate, cash_rate, periods_per_year)
    equal = _simulate(scored, equal_target, rebalance, fee_rate, cash_rate, periods_per_year)

    initial_history = complete.loc[complete.index < scored.index[0]].tail(lookback)
    initial_equal = allocate_weights(
        initial_history, "equal_weight", min_weight, max_weight,
        min_observations=min_observations,
        cash_reserve=cash_reserve,
    )
    buy_hold = _simulate(
        scored,
        lambda date: initial_equal,
        "buy_hold",
        fee_rate,
        cash_rate,
        periods_per_year,
        initial_target=initial_equal,
    )
    performance = {}
    for name, simulation in (
        ("portfolio", selected),
        ("equal_weight", equal),
        ("buy_hold", buy_hold),
    ):
        performance[name] = analyze_portfolio(
            simulation["daily"]["portfolio_return"],
            weights=simulation["weights"],
            turnover=simulation["daily"]["turnover"],
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
        )

    latest_history = complete.loc[complete.index <= scored.index[-1]].tail(lookback)
    portfolio_risk = analyze_portfolio(
        selected["daily"]["portfolio_return"],
        weights=selected["weights"],
        turnover=selected["daily"]["turnover"],
        asset_returns=latest_history,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    warnings = []
    dropped = len(numeric) - len(complete)
    if dropped:
        warnings.append(
            f"Excluded {dropped} dates with missing returns for at least one asset; "
            "the simulation uses only common complete observations."
        )
    for date, row in selected["rebalances"].iterrows():
        if row.get("warning"):
            warnings.append(f"{date.date()}: allocation retained prior weights: {row['warning']}")

    daily = pd.DataFrame(index=scored.index)
    daily["portfolio_return"] = selected["daily"]["portfolio_return"]
    daily["portfolio_gross_return"] = selected["daily"]["gross_return"]
    daily["portfolio_transaction_cost"] = selected["daily"]["transaction_cost"]
    daily["portfolio_equity"] = selected["daily"]["equity"]
    daily["portfolio_drawdown"] = selected["daily"]["drawdown"]
    daily["portfolio_turnover"] = selected["daily"]["turnover"]
    for name, simulation in (("equal_weight", equal), ("buy_hold", buy_hold)):
        daily[f"{name}_return"] = simulation["daily"]["portfolio_return"]
        daily[f"{name}_transaction_cost"] = simulation["daily"]["transaction_cost"]
        daily[f"{name}_equity"] = simulation["daily"]["equity"]
        daily[f"{name}_drawdown"] = simulation["daily"]["drawdown"]

    return {
        "method": method,
        "daily": daily,
        "weights": selected["weights"],
        "rebalances": selected["rebalances"],
        "metrics": performance,
        "risk": portfolio_risk,
        "correlation": latest_history.corr(),
        "risk_contributions": portfolio_risk["risk_contributions"],
        "warnings": warnings,
        "assumptions": {
            "return_timing": "weights are estimated from rows strictly before each return row",
            "missing_data": "only complete common dates are simulated",
            "cash_rate": cash_rate,
            "risk_free_rate": risk_free_rate,
            "fee_rate": fee_rate,
            "lookback": lookback,
            "min_observations": min_observations,
            "rebalance": rebalance,
            "min_weight": min_weight,
            "max_weight": max_weight,
            "cash_reserve": cash_reserve,
        },
        "buy_hold_rebalances": buy_hold["rebalances"],
    }
