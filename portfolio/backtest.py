"""Rolling, long-only portfolio simulation on dated asset return observations."""

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from portfolio.allocation import AllocationError, allocate_weights
from portfolio.risk import analyze_portfolio, drawdown_series
from portfolio.risk_controls import (
    ConcentrationControl,
    DrawdownControl,
    HoldingPeriodControl,
    LossLimitControl,
    PositionLimits,
    VolatilityTargetControl,
    apply_position_limits,
    evaluate_concentration,
    evaluate_drawdown_control,
    evaluate_loss_limits,
    volatility_target_scale,
)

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
              initial_target=None, risk_controls=None, risk_history=None, lookback=126):
    assets = list(returns.columns)
    weights = np.zeros(len(assets), dtype=float)
    # Risk multipliers apply to ``reference`` (the book as it would be without
    # them), never to already-scaled holdings, so a multiplier cannot compound.
    reference = weights.copy()
    applied_scale = 1.0
    rows, target_rows, rebalance_rows, instruction_rows = [], [], [], []
    risk_events = []
    previous_period = None
    equity = 1.0
    cash_daily = cash_rate / periods_per_year
    risk_controls = risk_controls or {}
    drawdown_reduced = False
    loss_cooldown_remaining = 0
    loss_locked_period = None
    loss_breach_keys = set()
    holding_periods = np.zeros(len(assets), dtype=int)
    cooldown_remaining = np.zeros(len(assets), dtype=int)

    for position, (date, observed) in enumerate(returns.iterrows()):
        key = _period_key(date, frequency)
        should_rebalance = position == 0 or key != previous_period
        candidate = weights.copy()
        new_target = False
        scale = 1.0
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
                candidate = target
                reference = target.copy()
                new_target = True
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

        if risk_controls:
            history = pd.Series(
                [row["portfolio_return"] for row in rows],
                index=[row["date"] for row in rows],
                dtype=float,
            )
            if "drawdown" in risk_controls and len(rows):
                equity_history = pd.Series(
                    [1.0, *[row["equity"] for row in rows]],
                    dtype=float,
                )
                control = evaluate_drawdown_control(
                    equity_history, risk_controls["drawdown"], drawdown_reduced
                )
                drawdown_reduced = control["reduced"]
                scale = min(scale, control["multiplier"])
                if control["action"] not in {"none", "hold_reduced"}:
                    risk_events.append({
                        "date": date, "control": "drawdown", **control,
                    })
            if "loss_limits" in risk_controls and len(rows):
                if loss_locked_period is not None:
                    period_name, period_key = loss_locked_period
                    frequency_key = "W-SUN" if period_name == "weekly" else "M"
                    if date.to_period(frequency_key) != period_key:
                        loss_locked_period = None
                loss_suspended = loss_cooldown_remaining > 0
                loss = evaluate_loss_limits(history, risk_controls["loss_limits"])
                if loss["suspended"]:
                    breach_key = (loss["period"], loss["period_key"])
                    if breach_key not in loss_breach_keys:
                        loss_breach_keys.add(breach_key)
                        loss_cooldown_remaining = max(
                            loss_cooldown_remaining,
                            risk_controls["loss_limits"].cooldown_periods,
                        )
                        if loss["period"] in {"weekly", "monthly"}:
                            loss_locked_period = (loss["period"], loss["period_key"])
                    if loss["period"] in {"weekly", "monthly"}:
                        frequency_key = "W-SUN" if loss["period"] == "weekly" else "M"
                        loss_suspended = (
                            loss_locked_period is not None
                            and date.to_period(frequency_key) == loss_locked_period[1]
                        )
                    loss_suspended = loss_suspended or loss_cooldown_remaining > 0
                if loss_suspended:
                    scale = 0.0
                    risk_events.append({
                        "date": date, "control": "loss_limit", "action": "suspend",
                        **loss,
                    })
            if "volatility_target" in risk_controls and len(rows):
                vol_scale = volatility_target_scale(
                    history, risk_controls["volatility_target"]
                )
                scale = min(scale, vol_scale)
                if vol_scale < 1:
                    risk_events.append({
                        "date": date, "control": "volatility_target",
                        "action": "scale", "multiplier": vol_scale,
                    })

            # Trade only for a new target or a changed multiplier; otherwise
            # the already-scaled holdings simply drift.
            if new_target or abs(scale - applied_scale) > 1e-12:
                candidate = reference * scale
            applied_scale = scale
            if "position_limits" in risk_controls:
                candidate = apply_position_limits(
                    pd.Series(candidate, index=assets),
                    risk_controls["position_limits"],
                ).to_numpy()

            if "holding_period" in risk_controls:
                holding = risk_controls["holding_period"]
                for i, asset in enumerate(assets):
                    if cooldown_remaining[i] > 0:
                        candidate[i] = reference[i] = 0.0
                        cooldown_remaining[i] -= 1
                        risk_events.append({
                            "date": date, "control": "holding_period",
                            "action": "cooldown", "asset": asset,
                        })
                    elif candidate[i] > 0 and weights[i] > 0 and holding_periods[i] >= holding.max_periods:
                        candidate[i] = reference[i] = 0.0
                        cooldown_remaining[i] = holding.cooldown_periods
                        holding_periods[i] = 0
                        risk_events.append({
                            "date": date, "control": "holding_period",
                            "action": "maximum_holding_exit", "asset": asset,
                        })
                    elif candidate[i] == 0:
                        holding_periods[i] = 0

            if "concentration" in risk_controls:
                trailing = (
                    risk_history.loc[risk_history.index < date].tail(lookback)
                    if risk_history is not None else pd.DataFrame()
                )
                concentration = evaluate_concentration(
                    pd.Series(candidate, index=assets), trailing,
                    risk_controls["concentration"],
                )
                for warning in concentration["warnings"]:
                    risk_events.append({
                        "date": date, "control": "concentration",
                        "action": "warning", "reason": warning,
                    })

        turnover = float(np.abs(candidate - weights).sum())
        weights = candidate
        cash_weight = max(0.0, 1.0 - float(weights.sum()))
        if should_rebalance or turnover > 1e-12:
            instruction_rows.append({"date": date, **dict(zip(assets, weights))})
        if should_rebalance:
            rebalance_rows.append({
                "date": date,
                "turnover": turnover,
                "cash_weight": cash_weight,
                **dict(zip(assets, weights)),
            })

        cash_weight = max(0.0, 1.0 - float(weights.sum()))
        cash_return = cash_daily
        asset_returns = observed.to_numpy(dtype=float)
        gross_return = float(weights @ asset_returns + cash_weight * cash_return)
        cost_fraction = fee_rate * turnover
        if cost_fraction >= 1:
            raise ValueError("transaction costs exceed portfolio capital on a rebalance")
        net_return = gross_return - cost_fraction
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
        reference_values = reference * (1 + asset_returns)
        reference_cash = max(0.0, 1.0 - float(reference.sum())) * (1 + cash_return)
        reference_total = float(reference_values.sum() + reference_cash)
        if reference_total > 0:
            reference = reference_values / reference_total
        if loss_cooldown_remaining > 0:
            loss_cooldown_remaining -= 1
        if "holding_period" in risk_controls:
            holding_periods = np.where(weights > 1e-12, holding_periods + 1, 0)

    daily = pd.DataFrame(rows).set_index("date")
    daily["drawdown"] = drawdown_series(daily["portfolio_return"])
    return {
        "daily": daily,
        "weights": pd.DataFrame(target_rows).set_index("date"),
        "rebalances": pd.DataFrame(rebalance_rows).set_index("date"),
        "risk_events": pd.DataFrame(risk_events),
        "instructions": pd.DataFrame(instruction_rows).set_index("date"),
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
    risk_controls=None,
    asset_groups=None,
    group_limits=None,
    risk_budgets=None,
):
    """Run a trailing-window allocation backtest with explicit one-period lag.

    Return rows are period-end observations. A target for a row uses only rows
    strictly before it; weights are held for that row's return. For direct return
    inputs, dates missing any asset return are excluded from estimation and
    simulation rather than filled with invented returns.
    """
    numeric, complete = _validate_returns(returns)
    allowed_controls = {
        "position_limits": PositionLimits,
        "drawdown": DrawdownControl,
        "loss_limits": LossLimitControl,
        "volatility_target": VolatilityTargetControl,
        "holding_period": HoldingPeriodControl,
        "concentration": ConcentrationControl,
    }
    if risk_controls is None:
        risk_controls = {}
    if not isinstance(risk_controls, dict):
        raise ValueError("risk_controls must be a mapping of control names to configurations")
    unknown_controls = set(risk_controls) - set(allowed_controls)
    if unknown_controls:
        raise ValueError(f"unknown risk controls: {', '.join(sorted(unknown_controls))}")
    for name, value in risk_controls.items():
        if not isinstance(value, allowed_controls[name]):
            raise ValueError(f"risk_controls[{name!r}] has the wrong configuration type")
    dynamic_controls = any(
        key in risk_controls
        for key in ("drawdown", "loss_limits", "volatility_target", "holding_period")
    )
    allocation_minima = (
        [float(value) for value in min_weight.values()]
        if isinstance(min_weight, Mapping)
        else [float(min_weight)]
    )
    if dynamic_controls and any(value > 0 for value in allocation_minima):
        raise ValueError("dynamic exposure controls require allocator min_weight=0")
    if ("position_limits" in risk_controls and risk_controls["position_limits"].min_weight > 0
            and dynamic_controls):
        raise ValueError("dynamic exposure controls require position_limits.min_weight=0")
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
            asset_groups=asset_groups,
            group_limits=group_limits,
            risk_budgets=risk_budgets,
        )

    def equal_target(date):
        history = complete.loc[complete.index < date].tail(lookback)
        return allocate_weights(
            history, "equal_weight", min_weight, max_weight,
            min_observations=min_observations,
            cash_reserve=cash_reserve,
            asset_groups=asset_groups,
            group_limits=group_limits,
        )

    selected = _simulate(
        scored, target_for_date, rebalance, fee_rate, cash_rate, periods_per_year,
        risk_controls=risk_controls, risk_history=complete, lookback=lookback,
    )
    equal = _simulate(scored, equal_target, rebalance, fee_rate, cash_rate, periods_per_year)

    initial_history = complete.loc[complete.index < scored.index[0]].tail(lookback)
    initial_equal = allocate_weights(
        initial_history, "equal_weight", min_weight, max_weight,
        min_observations=min_observations,
        cash_reserve=cash_reserve,
        asset_groups=asset_groups,
        group_limits=group_limits,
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
        # Every date on which the strategy intends to trade: scheduled
        # rebalances plus mid-period risk-control actions.
        "instructions": selected["instructions"],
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
            "asset_groups": asset_groups,
            "group_limits": group_limits,
            "risk_budgets": risk_budgets,
        },
        "buy_hold_rebalances": buy_hold["rebalances"],
        "risk_events": selected["risk_events"],
        "risk_controls": tuple(sorted(risk_controls)),
    }
