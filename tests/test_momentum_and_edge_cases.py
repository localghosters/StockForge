import secretshield

import math

import pandas as pd
import pytest

from backtesting.engine import run_backtest
from live.rebalance import plan_rebalance
from live.signals_today import target_weights
from strategies.registry import STRATEGIES


def test_momentum_strategy_is_registered_and_warmup_is_flat():
    close = pd.Series(range(1, 300), dtype=float)
    prices = pd.DataFrame({"open": close, "high": close, "low": close,
                           "close": close}, index=pd.RangeIndex(len(close)))
    out = STRATEGIES["momentum_12_1"](prices)
    assert "signal" in out
    assert out["signal"].iloc[:252].eq(0).all()
    assert set(out["signal"].unique()) <= {0.0, 1.0}


def test_momentum_rejects_invalid_windows():
    from strategies.momentum import signal
    prices = pd.DataFrame({"close": [100.0, 101.0, 102.0]})
    with pytest.raises(ValueError):
        signal(prices, lookback=20, skip=20)
    with pytest.raises(ValueError):
        signal(prices, lookback=20.5, skip=2)


def test_backtest_rejects_invalid_fill_and_next_open_without_open():
    prices = pd.DataFrame({"close": [100.0], "signal": [1.0]})
    with pytest.raises(ValueError):
        run_backtest(prices, 1000, 0.001, fill="unknown")
    with pytest.raises(ValueError):
        run_backtest(prices, 1000, 0.001, fill="next_open")
    with pytest.raises(ValueError):
        run_backtest(prices, math.nan, 0.001)


def test_rebalance_rejects_bad_target_prices_and_weights():
    bad_close = pd.DataFrame({"ticker": ["A"], "close": [0.0], "weight": [1.0]})
    with pytest.raises(ValueError):
        plan_rebalance(bad_close, capital=1000)
    bad_weight = pd.DataFrame({"ticker": ["A"], "close": [100.0], "weight": [math.nan]})
    with pytest.raises(ValueError):
        plan_rebalance(bad_weight, capital=1000)


def test_target_weights_rejects_negative_vol_target():
    prices = pd.DataFrame({"close": [100.0] * 300}, index=pd.bdate_range("2025-01-01", periods=300))
    with pytest.raises(ValueError):
        target_weights({"A": prices}, vol_target=-0.1)
