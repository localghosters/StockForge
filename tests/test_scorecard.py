import secretshield

import numpy as np
import pandas as pd
import pytest
from portfolio.scorecard import sharpe, count_entries, grade, random_timing_p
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