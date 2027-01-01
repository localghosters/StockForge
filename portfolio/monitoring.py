"""Ongoing portfolio monitoring calculations and descriptive risk alerts."""

from dataclasses import dataclass
from datetime import datetime, timezone
import math

import numpy as np
import pandas as pd

from portfolio.metrics import max_drawdown, sharpe_ratio


@dataclass(frozen=True)
class RiskAlertThresholds:
    drawdown: float = -0.20
    position_limit: float = 1.0
    concentration_hhi: float = 0.50
    volatility: float = 0.30
    minimum_cash: float = 0.05

    def __post_init__(self):
        for name, value in (
            ("drawdown", self.drawdown),
            ("position_limit", self.position_limit),
            ("concentration_hhi", self.concentration_hhi),
            ("volatility", self.volatility),
            ("minimum_cash", self.minimum_cash),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.drawdown > 0 or not 0 <= self.position_limit <= 1:
            raise ValueError("drawdown must be nonpositive and position_limit in [0, 1]")
        if not 0 < self.concentration_hhi <= 1:
            raise ValueError("concentration_hhi must be in (0, 1]")
        if not self.volatility >= 0 or not 0 <= self.minimum_cash <= 1:
            raise ValueError("volatility and minimum_cash thresholds are invalid")


def monitoring_metrics(equity, portfolio_returns, weights=None, asset_returns=None,
                       cash_weight=None, periods_per_year=252,
                       minimum_acceptable_return=0.0):
    """Calculate descriptive portfolio monitoring metrics."""
    equity = pd.Series(equity, dtype=float).dropna()
    returns = pd.Series(portfolio_returns, dtype=float).dropna()
    if equity.empty:
        raise ValueError("equity must be non-empty")
    if not np.isfinite(equity.to_numpy()).all() or (equity <= 0).any():
        raise ValueError("equity must be finite and positive")
    if not np.isfinite(returns.to_numpy()).all() or len(returns) == 0:
        raise ValueError("portfolio_returns must be non-empty and finite")
    try:
        periods_per_year = float(periods_per_year)
        minimum_acceptable_return = float(minimum_acceptable_return)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("periods_per_year and minimum_acceptable_return must be numeric") from exc
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    if not math.isfinite(minimum_acceptable_return):
        raise ValueError("minimum_acceptable_return must be finite")

    wealth = equity / equity.iloc[0]
    dd = float((wealth.iloc[-1] / wealth.cummax().iloc[-1]) - 1)
    max_dd = float((wealth / wealth.cummax() - 1).min())
    annualized_vol = float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0
    sharpe = float(sharpe_ratio(returns, 0.0))
    excess_returns = returns - minimum_acceptable_return
    downside_deviation = float(
        np.sqrt(np.mean(np.minimum(excess_returns.to_numpy(), 0.0) ** 2))
    )
    sortino = (
        float(excess_returns.mean() * np.sqrt(periods_per_year) / downside_deviation)
        if len(returns) > 1 and downside_deviation > 0 else 0.0
    )

    weight_metrics = {}
    if weights is not None:
        weights = pd.Series(weights, dtype=float).dropna()
        if not np.isfinite(weights.to_numpy()).all() or (weights < 0).any():
            raise ValueError("weights must be finite and nonnegative")
        total = float(weights.sum())
        risky = weights / total if total > 0 else weights
        hhi = float((risky ** 2).sum())
        weight_metrics = {
            "gross_exposure": total,
            "largest_weight": float(risky.max()) if len(risky) else 0.0,
            "concentration_hhi": hhi,
            "effective_assets": float(1 / hhi) if hhi > 0 else 0.0,
        }
    if cash_weight is not None:
        cash_weight = float(cash_weight)
        if not math.isfinite(cash_weight) or not 0 <= cash_weight <= 1:
            raise ValueError("cash_weight must be in [0, 1]")
        weight_metrics["cash_weight"] = cash_weight

    correlation = None
    if asset_returns is not None:
        asset_returns = pd.DataFrame(asset_returns).dropna(how="any").astype(float)
        if not asset_returns.empty and len(asset_returns.columns) > 1:
            corr = asset_returns.corr()
            values = corr.to_numpy(dtype=float)[~np.eye(len(corr), dtype=bool)]
            correlation = float(np.nanmax(np.abs(values))) if values.size else 0.0

    return {
        "portfolio_value": float(equity.iloc[-1]),
        "cumulative_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "drawdown": dd,
        "max_drawdown": max_dd,
        "annualized_volatility": annualized_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "correlation": correlation,
        **weight_metrics,
    }


def monitoring_history(equity, portfolio_returns, exposure=None, thresholds=None,
                       asset=None, periods_per_year=252):
    """Return dated metric snapshots and alert-start events for a single backtest."""
    equity = pd.Series(equity, dtype=float).dropna()
    returns = pd.Series(portfolio_returns, dtype=float).dropna()
    if not equity.index.equals(returns.index):
        raise ValueError("equity and portfolio_returns must have matching dates")
    if equity.empty:
        raise ValueError("equity must be non-empty")
    monitoring_metrics(equity, returns, periods_per_year=periods_per_year)

    wealth = equity / equity.iloc[0]
    drawdown = wealth / wealth.cummax() - 1
    volatility = returns.expanding(min_periods=2).std(ddof=1) * np.sqrt(periods_per_year)
    mean_return = returns.expanding(min_periods=1).mean()
    return_std = returns.expanding(min_periods=2).std(ddof=1)
    downside = returns.clip(upper=0).pow(2).expanding(min_periods=1).mean().pow(0.5)
    observation_count = returns.expanding(min_periods=1).count()
    sharpe = ((mean_return / return_std) * np.sqrt(periods_per_year)).where(return_std > 0, 0.0)
    sortino = (
        mean_return * np.sqrt(periods_per_year) / downside
    ).where((downside > 0) & (observation_count > 1), 0.0)

    history = pd.DataFrame({
        "portfolio_value": equity,
        "cumulative_return": wealth - 1,
        "drawdown": drawdown,
        "max_drawdown": drawdown.cummin(),
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
    }).fillna(0.0)
    if exposure is not None:
        exposure = pd.Series(exposure, dtype=float).reindex(history.index)
        if exposure.isna().any() or not np.isfinite(exposure.to_numpy()).all():
            raise ValueError("exposure must be finite for every monitoring date")
        history["exposure"] = exposure.abs()
        history["cash_weight"] = (1.0 - history["exposure"]).clip(lower=0.0)

    alerts = []
    previous_active = set()
    for timestamp, row in history.iterrows():
        metrics = {
            "drawdown": float(row["drawdown"]),
            "max_drawdown": float(row["max_drawdown"]),
            "annualized_volatility": float(row["annualized_volatility"]),
        }
        if "cash_weight" in row:
            metrics["cash_weight"] = float(row["cash_weight"])
        current_alerts = generate_risk_alerts(
            metrics,
            thresholds=thresholds,
            timestamp=str(timestamp),
            asset=asset,
        )
        current_active = {alert["description"] for alert in current_alerts}
        alerts.extend(
            alert for alert in current_alerts
            if alert["description"] not in previous_active
        )
        previous_active = current_active
    return history, alerts


def monitoring_turnover(weights_history):
    """Sum absolute weight changes across rebalance observations."""
    frame = pd.DataFrame(weights_history, dtype=float)
    if frame.empty:
        raise ValueError("weights_history must be non-empty")
    if not np.isfinite(frame.to_numpy()).all() or (frame < 0).any().any():
        raise ValueError("weight history must be finite and nonnegative")
    return pd.Series(
        frame.diff().abs().sum(axis=1).fillna(frame.iloc[0].sum()),
        index=frame.index,
        name="turnover",
    )


def generate_risk_alerts(metrics, thresholds=None, timestamp=None, stale=False,
                         exposure_outside_limits=False, asset=None):
    """Generate descriptive alerts; this function never executes trades."""
    thresholds = thresholds or RiskAlertThresholds()
    if not isinstance(thresholds, RiskAlertThresholds):
        raise ValueError("thresholds must be RiskAlertThresholds")
    timestamp = timestamp or datetime.now(timezone.utc).isoformat()
    alerts = []

    def add(severity, description, observed, threshold, relevant_asset=None):
        alerts.append({
            "timestamp": timestamp,
            "severity": severity,
            "description": description,
            "observed_value": float(observed),
            "configured_threshold": float(threshold),
            "asset": relevant_asset,
            "resolved": False,
        })

    drawdown_value = metrics.get("max_drawdown", metrics["drawdown"])
    if drawdown_value <= thresholds.drawdown:
        add("critical", "drawdown threshold exceeded", drawdown_value, thresholds.drawdown)
    if "largest_weight" in metrics and metrics["largest_weight"] > thresholds.position_limit:
        add("warning", "position limit exceeded", metrics["largest_weight"],
            thresholds.position_limit, asset)
    if "concentration_hhi" in metrics and metrics["concentration_hhi"] > thresholds.concentration_hhi:
        add("warning", "concentration threshold exceeded", metrics["concentration_hhi"],
            thresholds.concentration_hhi)
    if metrics["annualized_volatility"] > thresholds.volatility:
        add("warning", "volatility threshold exceeded", metrics["annualized_volatility"],
            thresholds.volatility)
    if "cash_weight" in metrics and metrics["cash_weight"] < thresholds.minimum_cash:
        add("warning", "cash reserve below configured minimum", metrics["cash_weight"],
            thresholds.minimum_cash)
    if stale:
        add("critical", "data is stale or unavailable", 1.0, 0.0)
    if exposure_outside_limits:
        add("warning", "portfolio exposure outside configured limits", 1.0, 1.0)
    return alerts
