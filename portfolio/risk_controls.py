"""Reusable portfolio and position risk controls."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PositionLimits:
    max_weight: float = 1.0
    min_weight: float = 0.0
    max_gross_exposure: float = 1.0
    max_net_exposure: float = 1.0

    def __post_init__(self):
        for name, value in (
            ("max_weight", self.max_weight),
            ("min_weight", self.min_weight),
            ("max_gross_exposure", self.max_gross_exposure),
            ("max_net_exposure", self.max_net_exposure),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight cannot exceed max_weight")
        if self.max_weight > 1 or self.max_gross_exposure > 1 or self.max_net_exposure > 1:
            raise ValueError("long-only position and exposure limits cannot exceed 1")


def apply_position_limits(weights, limits):
    """Apply long-only weight and exposure caps without violating active minima."""
    if not isinstance(limits, PositionLimits):
        raise ValueError("limits must be PositionLimits")
    if not isinstance(weights, (pd.Series, np.ndarray, list, tuple)):
        raise ValueError("weights must be a Series or numeric sequence")
    series = pd.Series(weights, dtype=float).copy() if not isinstance(weights, pd.Series) else weights.astype(float).copy()
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("weights must be finite")
    if (series < 0).any():
        raise ValueError("position limits support long-only weights; negative weights are invalid")
    active = series > 0
    series.loc[active] = series.loc[active].clip(
        lower=limits.min_weight, upper=limits.max_weight
    )
    exposure_cap = min(limits.max_gross_exposure, limits.max_net_exposure)
    minimum_exposure = int(active.sum()) * limits.min_weight
    if minimum_exposure > exposure_cap + 1e-12:
        raise ValueError("active minimum weights exceed the configured exposure limits")
    total = float(series.sum())
    if total > exposure_cap:
        excess = series - limits.min_weight * active.astype(float)
        excess_total = float(excess.sum())
        if excess_total <= 0:
            raise ValueError("position limits cannot satisfy the exposure cap")
        series = limits.min_weight * active.astype(float) + excess * (
            (exposure_cap - minimum_exposure) / excess_total
        )
    return series


@dataclass(frozen=True)
class DrawdownControl:
    warning_threshold: float = -0.10
    reduction_threshold: float = -0.20
    reactivation_threshold: float = -0.05
    reduced_multiplier: float = 0.5

    def __post_init__(self):
        for name, value in (
            ("warning_threshold", self.warning_threshold),
            ("reduction_threshold", self.reduction_threshold),
            ("reactivation_threshold", self.reactivation_threshold),
        ):
            if not math.isfinite(value) or value > 0:
                raise ValueError(f"{name} must be finite and at or below zero")
        if not self.reduction_threshold <= self.warning_threshold:
            raise ValueError("reduction_threshold must be below warning_threshold")
        if self.reactivation_threshold <= self.reduction_threshold:
            raise ValueError("reactivation_threshold must be above reduction_threshold")
        if not math.isfinite(self.reduced_multiplier) or not 0 <= self.reduced_multiplier <= 1:
            raise ValueError("reduced_multiplier must be between zero and one")


def evaluate_drawdown_control(equity, control, reduced=False):
    equity = pd.Series(equity, dtype=float).dropna()
    if not isinstance(control, DrawdownControl):
        raise ValueError("control must be DrawdownControl")
    if equity.empty:
        return {"action": "no_data", "multiplier": 1.0, "drawdown": 0.0, "reduced": reduced}
    if not np.isfinite(equity.to_numpy()).all() or (equity <= 0).any():
        raise ValueError("equity values must be finite and positive")
    wealth = equity / float(equity.iloc[0])
    peak = wealth.cummax()
    drawdown = float((wealth.iloc[-1] / peak.iloc[-1]) - 1)
    if reduced:
        if drawdown >= control.reactivation_threshold:
            return {"action": "reactivate", "multiplier": 1.0, "drawdown": drawdown, "reduced": False}
        return {"action": "hold_reduced", "multiplier": control.reduced_multiplier,
                "drawdown": drawdown, "reduced": True}
    if drawdown <= control.reduction_threshold:
        return {"action": "reduce", "multiplier": control.reduced_multiplier,
                "drawdown": drawdown, "reduced": True}
    if drawdown <= control.warning_threshold:
        return {"action": "warn", "multiplier": 1.0, "drawdown": drawdown, "reduced": False}
    return {"action": "none", "multiplier": 1.0, "drawdown": drawdown, "reduced": False}


@dataclass(frozen=True)
class LossLimitControl:
    daily_limit: float = -0.02
    weekly_limit: float = -0.05
    monthly_limit: float = -0.08
    cooldown_periods: int = 1

    def __post_init__(self):
        for name, value in (
            ("daily_limit", self.daily_limit),
            ("weekly_limit", self.weekly_limit),
            ("monthly_limit", self.monthly_limit),
        ):
            if not math.isfinite(value) or value > 0:
                raise ValueError(f"{name} must be finite and at or below zero")
        if (isinstance(self.cooldown_periods, bool)
                or not isinstance(self.cooldown_periods, (int, np.integer))
                or self.cooldown_periods < 0):
            raise ValueError("cooldown_periods must be a nonnegative integer")


def evaluate_loss_limits(daily_returns, control):
    daily_returns = pd.Series(daily_returns, dtype=float)
    if not isinstance(control, LossLimitControl):
        raise ValueError("control must be LossLimitControl")
    if not isinstance(daily_returns.index, pd.DatetimeIndex):
        raise ValueError("daily returns must use a DatetimeIndex")
    if daily_returns.empty:
        return {"suspended": False, "period": None, "loss": 0.0}
    if (daily_returns.index.hasnans or daily_returns.index.has_duplicates
            or not daily_returns.index.is_monotonic_increasing):
        raise ValueError("daily return dates must be unique, non-missing and sorted")
    values = daily_returns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (daily_returns < -1).any():
        raise ValueError("daily returns must be finite and at least -100%")
    daily_returns = daily_returns.astype(float)
    weekly_periods = daily_returns.index.to_period("W-SUN")
    monthly_periods = daily_returns.index.to_period("M")
    weekly = (1 + daily_returns).groupby(weekly_periods).prod() - 1
    monthly = (1 + daily_returns).groupby(monthly_periods).prod() - 1
    periods = [
        ("daily", daily_returns.iloc[-1], control.daily_limit,
         pd.Timestamp(daily_returns.index[-1]).normalize()),
        ("weekly", weekly.iloc[-1], control.weekly_limit, weekly.index[-1]),
        ("monthly", monthly.iloc[-1], control.monthly_limit, monthly.index[-1]),
    ]
    breaches = [
        (name, float(loss), limit, period_key)
        for name, loss, limit, period_key in periods if loss <= limit
    ]
    if not breaches:
        return {"suspended": False, "period": None, "loss": 0.0}
    priority = {"daily": 0, "weekly": 1, "monthly": 2}
    name, loss, limit, period_key = max(
        breaches, key=lambda item: (priority[item[0]], abs(item[1]))
    )
    return {"suspended": True, "period": name, "period_key": period_key, "loss": loss}


@dataclass(frozen=True)
class VolatilityTargetControl:
    target: float = 0.10
    lookback: int = 20
    periods_per_year: float = 252.0
    minimum_scale: float = 0.25
    maximum_scale: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.target) or self.target <= 0:
            raise ValueError("target must be finite and positive")
        if self.lookback < 2:
            raise ValueError("lookback must be at least 2")
        if not math.isfinite(self.periods_per_year) or self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be finite and positive")
        if not 0 < self.minimum_scale <= self.maximum_scale:
            raise ValueError("scale limits must satisfy 0 < minimum <= maximum")


@dataclass(frozen=True)
class HoldingPeriodControl:
    max_periods: int
    cooldown_periods: int = 0

    def __post_init__(self):
        if (isinstance(self.max_periods, bool)
                or not isinstance(self.max_periods, (int, np.integer))
                or self.max_periods < 1
                or isinstance(self.cooldown_periods, bool)
                or not isinstance(self.cooldown_periods, (int, np.integer))
                or self.cooldown_periods < 0):
            raise ValueError("max_periods must be positive and cooldown_periods nonnegative")


@dataclass(frozen=True)
class ConcentrationControl:
    max_hhi: float | None = None
    max_abs_correlation: float | None = None

    def __post_init__(self):
        if self.max_hhi is not None and (
            not math.isfinite(self.max_hhi) or not 0 < self.max_hhi <= 1
        ):
            raise ValueError("max_hhi must be between zero and one")
        if self.max_abs_correlation is not None and (
            not math.isfinite(self.max_abs_correlation)
            or not 0 <= self.max_abs_correlation <= 1
        ):
            raise ValueError("max_abs_correlation must be between zero and one")


def volatility_target_scale(portfolio_returns, control):
    if not isinstance(control, VolatilityTargetControl):
        raise ValueError("control must be VolatilityTargetControl")
    values = pd.Series(portfolio_returns, dtype=float).dropna().tail(control.lookback)
    if len(values) < 2:
        return 1.0
    if not np.isfinite(values.to_numpy()).all() or (values < -1).any():
        raise ValueError("portfolio returns must be finite and at least -100%")
    realized = float(values.std(ddof=1) * math.sqrt(control.periods_per_year))
    if not math.isfinite(realized) or realized <= 1e-8:
        return 1.0
    scale = control.target / realized
    return min(control.maximum_scale, max(control.minimum_scale, scale))


def concentration_metrics(weights):
    weights = pd.Series(weights, dtype=float)
    if weights.isna().any() or not np.isfinite(weights.to_numpy()).all() or (weights < 0).any():
        raise ValueError("concentration weights must be finite, nonnegative long-only weights")
    total = float(weights.sum())
    risky = weights / total if total > 0 else weights
    hhi = float((risky ** 2).sum())
    effective = float(1 / hhi) if hhi > 0 else 0.0
    largest = float(risky.abs().max()) if len(risky) else 0.0
    return {"hhi": hhi, "effective_assets": effective, "largest_weight": largest}


def evaluate_concentration(weights, asset_returns, control):
    if not isinstance(control, ConcentrationControl):
        raise ValueError("control must be ConcentrationControl")
    metrics = concentration_metrics(weights)
    warnings = []
    if control.max_hhi is not None and metrics["hhi"] > control.max_hhi:
        warnings.append("concentration_hhi")
    if control.max_abs_correlation is not None and asset_returns is not None:
        returns = pd.DataFrame(asset_returns).astype(float).dropna(how="any")
        if len(returns) >= 2 and len(returns.columns) > 1:
            correlation = returns.corr().to_numpy(dtype=float)
            off_diagonal = correlation[~np.eye(len(correlation), dtype=bool)]
            if off_diagonal.size and np.isfinite(off_diagonal).any():
                if np.nanmax(np.abs(off_diagonal)) > control.max_abs_correlation:
                    warnings.append("pairwise_correlation")
    return {"metrics": metrics, "warnings": warnings}


def stress_scenarios(base_returns, shocks):
    """Create one-period simple-return scenarios; unspecified assets have zero return."""
    base = pd.DataFrame(base_returns).copy()
    if base.empty:
        raise ValueError("base_returns must be non-empty")
    if not isinstance(shocks, dict) or not shocks:
        raise ValueError("shocks must be a non-empty mapping")
    if base.columns.has_duplicates:
        raise ValueError("base_returns must have rows and unique asset columns")
    try:
        base = base.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("base returns must be numeric") from exc
    if not np.isfinite(base.to_numpy()).all() or (base < -1).any().any():
        raise ValueError("base returns must be finite and at least -100%")
    result = {}
    for name, shock in shocks.items():
        scenario = pd.Series(0.0, index=base.columns, dtype=float)
        if isinstance(shock, dict):
            for asset, value in shock.items():
                if asset not in scenario.index:
                    raise ValueError(f"stress shock references unknown asset: {asset}")
                scenario.loc[asset] = float(value)
        else:
            shock = float(shock)
            if not math.isfinite(shock):
                raise ValueError("stress shocks must be finite")
            scenario[:] = shock
        if not np.isfinite(scenario.to_numpy()).all() or (scenario < -1).any():
            raise ValueError(f"scenario {name} must contain finite simple returns >= -100%")
        result[str(name)] = scenario
    return pd.DataFrame.from_dict(result, orient="index")


def stress_test_portfolio(weights, scenarios):
    """Calculate one-period portfolio returns under direct asset-return shocks."""
    weights = pd.Series(weights, dtype=float)
    scenarios = pd.DataFrame(scenarios, dtype=float)
    if weights.empty or weights.index.has_duplicates:
        raise ValueError("weights must be non-empty with unique asset names")
    if scenarios.empty or scenarios.columns.has_duplicates:
        raise ValueError("scenarios must be non-empty with unique asset names")
    if not np.isfinite(weights.to_numpy()).all() or (weights < 0).any() or weights.sum() > 1 + 1e-10:
        raise ValueError("weights must be finite, long-only and sum to at most one")
    if not np.isfinite(scenarios.to_numpy()).all() or (scenarios < -1).any().any():
        raise ValueError("scenario returns must be finite and at least -100%")
    missing = set(weights.index) - set(scenarios.columns)
    if missing:
        raise ValueError(f"stress scenarios are missing assets: {', '.join(sorted(missing))}")
    contributions = scenarios[weights.index].mul(weights, axis="columns")
    return pd.DataFrame({
        "portfolio_return": contributions.sum(axis=1),
        "worst_asset_contribution": contributions.min(axis=1),
    })
