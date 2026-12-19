import secretshield

import numpy as np
import pandas as pd
from portfolio.scorecard import sharpe, count_entries, grade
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