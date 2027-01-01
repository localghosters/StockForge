"""Advanced ratios: Omega, PSR, DSR, PBO and t-statistics of Sharpe and alpha."""

import math

import numpy as np
import pandas as pd
import pytest

from backtesting.pipeline import run_pipeline
from portfolio.metric_formatting import format_metric
from portfolio.ratios import (
    alpha_t_statistic,
    deflated_sharpe_ratio,
    omega_ratio,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    sharpe_t_statistic,
)


def _returns(seed=0, n=1000):
    return pd.Series(np.random.default_rng(seed).normal(0.0005, 0.01, n))


def test_omega_ratio_is_gains_over_losses_around_the_threshold():
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    assert omega_ratio(returns) == pytest.approx(0.05 / 0.03)
    # an annual threshold of 252/10 is 0.1 per period, here above every return
    assert omega_ratio(returns, threshold=252 / 10) == pytest.approx(0.0)
    assert omega_ratio(pd.Series([0.01, 0.02])) is None      # no losses: undefined
    assert omega_ratio(pd.Series([0.01])) is None


def test_probabilistic_sharpe_ratio_matches_the_closed_form():
    returns = _returns(1)
    n = len(returns)
    sr = returns.mean() / returns.std(ddof=1)
    skew = returns.skew()
    kurt = returns.kurtosis() + 3
    z = sr * math.sqrt(n - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    expected = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    assert probabilistic_sharpe_ratio(returns) == pytest.approx(expected)
    # a higher benchmark Sharpe can only lower the probability
    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe=2.0) < expected
    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe=100.0) == pytest.approx(0.0)


def test_psr_and_deflated_sharpe_are_unavailable_for_flat_or_tiny_samples():
    flat = pd.Series([0.0] * 10)
    assert probabilistic_sharpe_ratio(flat) is None
    assert deflated_sharpe_ratio(flat, [0.1, 0.2]) is None
    assert probabilistic_sharpe_ratio(pd.Series([0.01, 0.02])) is None


def test_deflated_sharpe_ratio_penalises_more_trials_and_zero_variance_changes_nothing():
    returns = _returns(2)
    plain = probabilistic_sharpe_ratio(returns)
    one_trial = deflated_sharpe_ratio(returns, [1.0])
    same_trials = deflated_sharpe_ratio(returns, [0.5, 0.5, 0.5])
    assert one_trial == pytest.approx(plain)
    assert same_trials == pytest.approx(plain)
    few = deflated_sharpe_ratio(returns, [0.2, 0.8])
    many = deflated_sharpe_ratio(returns, [0.1 * i for i in range(1, 50)])
    assert many < few < plain


def test_sharpe_t_statistic_is_per_period_sharpe_times_root_n():
    returns = _returns(3)
    sr = returns.mean() / returns.std(ddof=1)
    assert sharpe_t_statistic(returns) == pytest.approx(sr * math.sqrt(len(returns)))
    assert sharpe_t_statistic(pd.Series([0.0] * 5)) is None


def test_alpha_t_statistic_matches_ordinary_least_squares():
    rng = np.random.default_rng(4)
    benchmark = pd.Series(rng.normal(0.0003, 0.01, 500))
    noise = pd.Series(rng.normal(0.0, 0.005, 500))
    returns = 0.0002 + 1.2 * benchmark + noise
    x = benchmark.to_numpy()
    y = returns.to_numpy()
    design = np.column_stack([np.ones_like(x), x])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coefficients
    dof = len(y) - 2
    sigma2 = (residuals ** 2).sum() / dof
    covariance = sigma2 * np.linalg.inv(design.T @ design)
    expected = coefficients[0] / math.sqrt(covariance[0, 0])
    assert alpha_t_statistic(returns, benchmark) == pytest.approx(expected)
    assert alpha_t_statistic(returns, benchmark * 0.0) is None
    assert alpha_t_statistic(returns.iloc[:2], benchmark.iloc[:2]) is None


def test_pbo_is_zero_when_one_candidate_always_wins_and_high_for_noise():
    rng = np.random.default_rng(5)
    n = 800
    winner = pd.Series(rng.normal(0.002, 0.005, n))
    others = pd.DataFrame({f"c{i}": rng.normal(0.0, 0.01, n) for i in range(6)})
    clean = pd.concat([winner.rename("best"), others], axis=1)
    assert probability_of_backtest_overfitting(clean) == pytest.approx(0.0)
    noise = pd.DataFrame(rng.normal(0.0, 0.01, (n, 8)), columns=[f"c{i}" for i in range(8)])
    noisy_pbo = probability_of_backtest_overfitting(noise, n_splits=8)
    assert 0.2 < noisy_pbo < 0.9
    assert probability_of_backtest_overfitting(clean.iloc[:, :1]) is None
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(noise, n_splits=7)


def test_new_metrics_are_formatted_with_their_units():
    assert format_metric("omega_ratio", 1.2345) == "1.23"
    assert format_metric("probabilistic_sharpe_ratio", 0.9512) == "95.12%"
    assert format_metric("deflated_sharpe_ratio", 0.8) == "80.00%"
    assert format_metric("probability_of_backtest_overfitting", 0.25) == "25.00%"
    assert format_metric("sharpe_t_statistic", 2.345) == "2.35"
    assert format_metric("alpha_t_statistic", 1.5) == "1.50"


def test_pipeline_summary_contains_the_advanced_ratios():
    index = pd.bdate_range("2018-01-01", "2023-12-29")
    close = 100 * np.cumprod(
        1 + np.random.default_rng(6).normal(0.0004, 0.011, len(index))
    )
    open_ = np.r_[100, close[:-1]]
    prices = pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close),
         "low": np.minimum(open_, close), "close": close, "volume": 1e6},
        index=index,
    )
    summary = run_pipeline(prices, "2020-01-01", 100_000, 0.001, asset="SPY")["summary"]
    probabilities = ("probabilistic_sharpe_ratio", "deflated_sharpe_ratio",
                     "probability_of_backtest_overfitting")
    for key in (*probabilities, "omega_ratio", "sharpe_t_statistic", "alpha_t_statistic"):
        value = summary[key]
        assert isinstance(value, float) and math.isfinite(value), key
        if key in probabilities:
            assert 0.0 <= value <= 1.0, key
