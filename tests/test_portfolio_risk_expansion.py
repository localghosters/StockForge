import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from portfolio.engine_v3 import historical_tail_risk as v3_tail_risk
from portfolio.risk import (
    analyze_portfolio,
    drawdown_durations,
    historical_tail_risk,
    parametric_tail_risk,
    rolling_risk_metrics,
)


def test_drawdown_duration_counts_underwater_observations_and_recovery():
    returns = pd.Series(
        [0.10, -0.10, -0.05, 0.20, -0.01],
        index=pd.bdate_range("2024-01-02", periods=5),
    )
    assert drawdown_durations(returns) == {
        "max_drawdown_duration": 2,
        "current_drawdown_duration": 1,
    }
    stats = analyze_portfolio(returns)
    assert stats["max_drawdown_duration"] == 2
    assert stats["current_drawdown_duration"] == 1
    assert drawdown_durations(pd.Series(dtype=float)) == {
        "max_drawdown_duration": 0,
        "current_drawdown_duration": 0,
    }


def test_historical_tail_estimator_is_shared_by_v3_and_risk_module():
    returns = pd.Series([-0.10, -0.02, 0.01, 0.04])
    assert historical_tail_risk(returns, 0.75) == v3_tail_risk(returns, 0.75)
    summary = historical_tail_risk(returns, 0.75)
    assert summary["var"] == pytest.approx(0.02)
    assert summary["cvar"] == pytest.approx(0.10)


def test_parametric_tail_risk_matches_normal_formula_and_constant_sample():
    returns = pd.Series([-0.02, -0.01, 0.0, 0.01, 0.02])
    confidence = 0.95
    result = parametric_tail_risk(returns, confidence)
    z = NormalDist().inv_cdf(confidence)
    sigma = returns.std(ddof=1)
    density = math.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    assert result["var"] == pytest.approx(z * sigma - returns.mean())
    assert result["cvar"] == pytest.approx(
        sigma * density / (1 - confidence) - returns.mean()
    )
    flat = parametric_tail_risk(pd.Series([0.01, 0.01, 0.01]))
    assert flat["var"] == pytest.approx(-0.01)
    assert flat["cvar"] == pytest.approx(-0.01)


def test_rolling_risk_uses_trailing_window_only_and_marks_warmup_missing():
    index = pd.bdate_range("2024-01-02", periods=8)
    returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, 0.04, -0.03, 0.01], index=index)
    result = rolling_risk_metrics(returns, window=4, periods_per_year=4, confidence=0.75)
    assert result.iloc[:3].isna().all(axis=None)
    expected = historical_tail_risk(returns.iloc[1:5], 0.75)
    assert result.iloc[4]["historical_var"] == pytest.approx(expected["var"])
    assert result.iloc[4]["historical_cvar"] == pytest.approx(expected["cvar"])
    assert result.iloc[4]["annualized_volatility"] == pytest.approx(
        returns.iloc[1:5].std(ddof=1) * 2
    )

    changed_future = returns.copy()
    changed_future.iloc[5:] = 0.5
    changed = rolling_risk_metrics(
        changed_future, window=4, periods_per_year=4, confidence=0.75
    )
    pd.testing.assert_series_equal(result.iloc[4], changed.iloc[4])
    assert rolling_risk_metrics(returns.iloc[:3], window=4).isna().all(axis=None)


def test_benchmark_relative_metrics_align_dates_and_handle_zero_variance():
    benchmark = pd.Series(
        [-0.02, -0.01, 0.01, 0.02],
        index=pd.bdate_range("2024-01-02", periods=4),
    )
    residual = pd.Series([0.002, -0.002, -0.002, 0.002], index=benchmark.index)
    portfolio = 1.5 * benchmark + residual
    result = analyze_portfolio(
        portfolio,
        benchmark_returns=benchmark,
        periods_per_year=4,
    )
    assert result["benchmark_beta"] == pytest.approx(1.5)
    assert result["annualized_tracking_error"] == pytest.approx(
        (portfolio - benchmark).std(ddof=1) * 2
    )
    assert result["information_ratio"] == pytest.approx(
        (portfolio - benchmark).mean()
        / (portfolio - benchmark).std(ddof=1) * 2
    )
    assert result["benchmark_observations"] == 4
    assert result["benchmark_total_return"] == pytest.approx((1 + benchmark).prod() - 1)

    constant = analyze_portfolio(
        pd.Series([0.0, 0.01, 0.0]),
        benchmark_returns=pd.Series([0.0, 0.0, 0.0]),
    )
    assert constant["benchmark_beta"] is None
    assert constant["annualized_alpha"] is None
    flat_active = analyze_portfolio(
        pd.Series([0.01, 0.01, 0.01]),
        benchmark_returns=pd.Series([0.0, 0.0, 0.0]),
    )
    assert flat_active["information_ratio"] is None
    with pytest.raises(ValueError, match="two aligned observations"):
        analyze_portfolio(
            pd.Series([0.01, 0.02]),
            benchmark_returns=pd.Series([np.nan, 0.0]),
        )


@pytest.mark.parametrize(
    "values, confidence, message",
    [
        ([0.0], 0.95, "at least two"),
        ([0.0, np.inf], 0.95, "finite"),
        ([0.0, -1.1], 0.95, "below -100%"),
        ([0.0, 0.1], 1.0, "confidence"),
    ],
)
def test_parametric_risk_rejects_invalid_samples(values, confidence, message):
    with pytest.raises(ValueError, match=message):
        parametric_tail_risk(pd.Series(values), confidence)


def test_rolling_risk_rejects_invalid_windows_and_confidence():
    returns = pd.Series([0.0, 0.01, -0.01])
    for window in (True, 1, 2.5):
        with pytest.raises(ValueError, match="window"):
            rolling_risk_metrics(returns, window=window)
    with pytest.raises(ValueError, match="confidence"):
        rolling_risk_metrics(returns, confidence=1.0)
