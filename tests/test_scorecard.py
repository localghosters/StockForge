import secretshield

import numpy as np
import pandas as pd
import pytest
from portfolio.scorecard import (
    _aggregate_sleeve_paths, _timed_return_matrix, annualized_compound_return,
    equal_weight_sleeve_returns, sharpe, count_entries, grade, random_timing_p,
)
from strategies.registry import STRATEGIES


def _prices(n=700, seed=4):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame({
        "open": close * (1 + rng.normal(0, 0.003, n)),
        "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1000.0,
    }, index=pd.bdate_range("2021-01-04", periods=n))


def test_count_entries_counts_each_new_position():
    position = pd.Series([0, 1, 1, 0, -1, -1, 0, 1])
    assert count_entries(position) == 3


def test_sharpe_of_flat_returns_is_zero():
    assert sharpe(pd.Series([0.0, 0.0, 0.0])) == 0.0


def test_scorecard_sharpe_uses_sample_standard_deviation():
    values = np.array([0.01, -0.005, 0.002, 0.004])
    expected = values.mean() / values.std(ddof=1) * np.sqrt(252)
    assert sharpe(values) == pytest.approx(expected)


def test_equal_weight_sleeves_start_equal_and_then_drift():
    sleeve_returns = np.array([
        [0.0, 0.10, 0.0],
        [0.0, 0.0, 0.10],
    ])
    combined = equal_weight_sleeve_returns(sleeve_returns)
    assert combined[1] == pytest.approx(0.05)
    assert combined[2] == pytest.approx(1.10 / 1.05 - 1.0)
    assert combined[2] != pytest.approx(0.05)


def test_sleeve_aggregation_keeps_weights_when_asset_dates_differ():
    idx_a = pd.date_range("2024-01-01", periods=2, freq="D")
    idx_b = pd.date_range("2024-01-01", periods=3, freq="D").delete(1)
    returns, index = _aggregate_sleeve_paths(
        [np.array([[0.0, 0.10]]), np.array([[0.0, 0.20]])],
        [idx_a, idx_b],
    )
    assert index.tolist() == pd.date_range("2024-01-01", periods=3, freq="D").tolist()
    assert returns[0].tolist() == pytest.approx([0.0, 0.05, 1.15 / 1.05 - 1.0])


def test_random_timing_handles_assets_with_different_date_indexes():
    idx_a = pd.date_range("2024-01-01", periods=4, freq="D")
    idx_b = pd.date_range("2024-01-01", periods=4, freq="D").delete(1)
    parts = [
        (pd.Series([0.0, 1.0, 1.0, 0.0], index=idx_a), pd.Series(0.0, index=idx_a)),
        (pd.Series([0.0, 1.0, 0.0], index=idx_b), pd.Series(0.0, index=idx_b)),
    ]
    assert random_timing_p(parts, fee_rate=0.0, n=10, min_shift=1) == pytest.approx(1.0)


def test_annualized_compound_return_is_geometric():
    returns = pd.Series([0.0] * 251 + [0.10])
    assert annualized_compound_return(returns) == pytest.approx(0.10)


def test_short_borrow_is_deducted_from_next_open_returns():
    idx = pd.bdate_range("2024-01-01", periods=4)
    position = pd.Series([0.0, -1.0, -1.0, -1.0], index=idx)
    prices = pd.Series(100.0, index=idx)
    result = _timed_return_matrix(
        position.to_numpy()[None, :],
        pd.DataFrame({"open": prices, "close": prices}),
        fee_rate=0.0,
        cash_rate=0.0,
        borrow_rate=0.252,
    )
    assert result[0, 0] == pytest.approx(0.0)
    assert result[0, 1:].tolist() == pytest.approx([-0.001, -0.001, -0.001])


def test_every_registered_strategy_returns_a_signal_column():
    prices = _prices()
    for name, make in STRATEGIES.items():
        out = make(prices)
        assert "signal" in out.columns, name
        assert len(out) == len(prices), name


def test_grade_returns_six_checks_and_numeric_values():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2023-01-02", periods=500)
    net = pd.Series(rng.normal(0.0004, 0.01, 500), index=idx)
    position = pd.Series(rng.integers(0, 2, 500).astype(float), index=idx)
    asset = pd.Series(rng.normal(0.0003, 0.012, 500), index=idx)
    checks, info, passed, values = grade(net, asset, 150, net, [(position, asset)], 0.001)
    assert len(checks) == 6 and 0 <= passed <= 6
    assert set(values) >= {"sharpe", "sharpe_low", "trades", "random_p", "stressed_sharpe"}
    assert {"random_p_goal", "luck_bar"} <= set(values)


def test_next_open_returns_reproduce_engine_next_open_returns():
    from backtesting.engine import run_backtest
    from portfolio.scorecard import next_open_returns
    prices = _prices(n=400, seed=9)
    signal = prices.copy()
    signal["signal"] = (np.random.default_rng(2).random(len(prices)) > 0.6).astype(float)
    result = run_backtest(signal, 100_000, 0.001, 0.0, fill="next_open", cash_rate=0.03)
    approx = next_open_returns(result["position"], prices["open"], prices["close"], 0.001, 0.03)
    assert np.allclose(approx.iloc[1:], result["strategy_return"].iloc[1:], atol=5e-4)
    # The first bar is bought after the open, so it earns no overnight gap.
    assert approx.iloc[0] == pytest.approx(result["strategy_return"].iloc[0], abs=5e-4)


def test_random_timing_p_rewards_real_timing_and_never_returns_zero():
    from portfolio.scorecard import RANDOM_TIMING_RUNS
    prices = _prices(n=400, seed=11)
    asset_return = prices["close"].pct_change().fillna(0.0)
    # Hold only on up days: with close-to-close returns this is perfect timing.
    perfect = pd.Series((asset_return > 0).astype(float), index=prices.index)
    lucky_p = random_timing_p([(perfect, asset_return)], 0.001)
    assert lucky_p <= 2 / (RANDOM_TIMING_RUNS + 1)                  # add-one correction, never zero
    always_in = pd.Series(0.5, index=prices.index)                   # no timing at all
    assert random_timing_p([(always_in, asset_return)], 0.001) > 0.99
    assert np.isnan(random_timing_p([], 0.001))


def test_random_timing_p_accepts_plain_return_series_too():
    prices = _prices(n=300, seed=12)
    returns = prices["close"].pct_change().fillna(0.0)
    position = pd.Series(np.random.default_rng(3).integers(0, 2, len(prices)).astype(float),
                         index=prices.index)
    p = random_timing_p([(position, returns)], 0.001)
    assert 0.0 < p <= 1.0