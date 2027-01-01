"""Formatting helpers for metrics with explicit units."""

import math
from numbers import Real

import numpy as np


_PERCENT_METRICS = {
    "annual_return",
    "annualized_volatility",
    "gross_total_return",
    "accuracy",
    "cagr",
    "average_cash_exposure",
    "average_exposure",
    "average_invested_exposure",
    "benchmark_relative_performance",
    "borrow_drag",
    "buy_hold_drawdown",
    "buy_hold_return",
    "balanced_accuracy",
    "current_drawdown",
    "drawdown",
    "directional_accuracy",
    "fees_drag",
    "f1",
    "max_drawdown",
    "maximum_drawdown",
    "net_total_return",
    "probability_of_backtest_overfitting",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "total_return",
    "time_in_market",
    "win_rate",
    "precision",
    "recall",
}
_RATIO_METRICS = {
    "calmar",
    "calmar_ratio",
    "correlation",
    "omega",
    "omega_ratio",
    "profit_factor",
    "roc_auc",
    "sharpe",
    "sharpe_ratio",
    "sortino",
    "sortino_ratio",
}
_T_STATISTIC_METRICS = {
    "alpha_t_statistic",
    "sharpe_t_statistic",
}
_CURRENCY_METRICS = {
    "borrow_costs",
    "capital",
    "portfolio_value",
    "transaction_costs",
}
_COUNT_METRICS = {
    "days",
    "n_trades",
    "completed_trade_count",
    "open_trade_count",
    "completed_trades",
    "open_trades",
    "observation_count",
    "sample_count",
    "trades",
}
_CONTEXTUAL_METRICS = {"forecast_bias", "mae", "rmse"}


def _metric_name(name: str) -> str:
    key = str(name).lower()
    if key.startswith("baseline_"):
        known_metrics = (
            _PERCENT_METRICS | _RATIO_METRICS | _CURRENCY_METRICS
            | _COUNT_METRICS | _CONTEXTUAL_METRICS
        )
        for metric in sorted(known_metrics, key=len, reverse=True):
            if key.endswith(f"_{metric}"):
                return metric
        key = key[len("baseline_"):]
    return key


def format_metric(name, value, currency=None, percentage=False) -> str:
    """Render a finite metric using its documented unit; unavailable values are N/A."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return "N/A"
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, Real):
        return "N/A"
    number = float(value)
    if not math.isfinite(number):
        return "N/A"

    key = _metric_name(name)
    if key in {"mae", "rmse", "forecast_bias"}:
        if percentage:
            return f"{number:.4%}" if key in {"mae", "rmse"} else f"{number:.2%}"
        if currency:
            return f"{currency} {number:,.4f}"
        return f"{number:.6g}"
    if key in _PERCENT_METRICS:
        return f"{number:.2%}"
    if key in _RATIO_METRICS:
        return f"{number:.2f}x" if key == "profit_factor" else f"{number:.2f}"
    if key in _T_STATISTIC_METRICS:
        return f"{number:.2f}"
    if key == "turnover":
        return f"{number:,.2f}x"
    if key == "turnover_per_year":
        return f"{number:,.2f}x/year"
    if key in _CURRENCY_METRICS:
        amount = f"{number:,.2f}"
        return f"{currency} {amount}" if currency else f"{amount} currency units"
    if key in _COUNT_METRICS:
        if number < 0 or not number.is_integer():
            return "N/A"
        return f"{number:,.0f}"
    if key in {"avg_days_held", "average_holding_period"}:
        return f"{number:.2f} days"
    return f"{number:.6g}"


def format_metric_frame(frame, metric_columns, currency=None):
    """Format selected DataFrame columns while leaving non-metric columns intact."""
    formatted = frame.copy()
    for column, metric_name in metric_columns.items():
        if column in formatted:
            formatted[column] = formatted[column].map(
                lambda value: format_metric(metric_name, value, currency)
            )
    return formatted
