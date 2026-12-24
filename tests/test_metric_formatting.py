import numpy as np

import pandas as pd

from portfolio.metric_formatting import format_metric, format_metric_frame
from research.baseline_comparison import (
    baseline_comparison_text,
    baselines_from_flat_metrics,
    compare_regression_baselines,
)


def test_unavailable_and_non_finite_metrics_are_not_formatted_as_numbers():
    for value in (None, np.nan, np.inf, -np.inf):
        assert format_metric("total_return", value) == "N/A"
    assert format_metric("missing_metric", None) == "N/A"


def test_percentages_ratios_turnover_currency_and_counts_keep_their_units():
    assert format_metric("total_return", -0.4299) == "-42.99%"
    assert format_metric("max_drawdown", -0.5136) == "-51.36%"
    assert format_metric("cagr", -0.4299) == "-42.99%"
    assert format_metric("sharpe_ratio", -0.903) == "-0.90"
    assert format_metric("profit_factor", 0.5118) == "0.51x"
    assert format_metric("turnover", 113.0) == "113.00x"
    assert format_metric("mae", 0.008813) == "0.008813"
    assert format_metric("mae", 0.008813, percentage=True) == "0.8813%"
    assert format_metric(
        "baseline_train_mean_mae", 0.008051, percentage=True
    ) == "0.8051%"
    assert format_metric("mae", 0.0123, currency="USD") == "USD 0.0123"
    assert format_metric("transaction_costs", 0.0, "USD") == "USD 0.00"
    assert format_metric("transaction_costs", 11300.0, "USD") == "USD 11,300.00"
    assert format_metric("observation_count", 252) == "252"
    assert format_metric("observation_count", 252.5) == "N/A"
    assert format_metric("average_exposure", 0.5) == "50.00%"
    assert format_metric("gross_total_return", 0.1) == "10.00%"
    assert format_metric("completed_trade_count", 3) == "3"
    assert format_metric("average_holding_period", 2.5) == "2.50 days"


def test_cli_and_dashboard_tables_share_formatted_metric_units():
    raw_metrics = pd.DataFrame({
        "sharpe_ratio": [-0.9],
        "profit_factor": [0.512],
        "transaction_costs": [11300.0],
        "turnover": [113.0],
    })
    formatted = format_metric_frame(
        raw_metrics,
        {name: name for name in raw_metrics.columns},
        "USD",
    )
    assert formatted.iloc[0].to_dict() == {
        "sharpe_ratio": "-0.90",
        "profit_factor": "0.51x",
        "transaction_costs": "USD 11,300.00",
        "turnover": "113.00x",
    }


def test_flattened_forecast_baselines_are_compared_and_underperformance_is_explicit():
    aggregate = {
        "mae": 0.008813,
        "rmse": 0.011631,
        "baseline_train_mean_mae": 0.008051,
        "baseline_train_mean_rmse": 0.010695,
        "baseline_zero_mae": 0.009,
        "baseline_zero_rmse": 0.012,
    }
    comparison = compare_regression_baselines(
        aggregate, baselines_from_flat_metrics(aggregate)
    )
    assert comparison["train_mean"] == {
        "mae": "underperforms",
        "rmse": "underperforms",
    }
    assert "underperforms train_mean on MAE, RMSE" in baseline_comparison_text(comparison)
    assert comparison["zero"]["mae"] == "outperforms"


def test_unavailable_baseline_values_do_not_create_a_performance_claim():
    comparison = compare_regression_baselines(
        {"mae": 0.1, "rmse": np.nan},
        {"baseline": {"mae": None, "rmse": 0.2}},
    )
    assert comparison == {"baseline": {"mae": "unavailable", "rmse": "unavailable"}}
    assert "unavailable for baseline on MAE, RMSE" in baseline_comparison_text(comparison)


def test_baseline_ties_are_reported_and_invalid_boolean_values_are_unavailable():
    comparison = compare_regression_baselines(
        {"mae": 0.1, "rmse": True},
        {"baseline": {"mae": 0.1, "rmse": 0.2}},
    )
    assert comparison == {"baseline": {"mae": "matches", "rmse": "unavailable"}}
    assert "matches baseline on MAE" in baseline_comparison_text(comparison)
    assert "unavailable for baseline on RMSE" in baseline_comparison_text(comparison)
