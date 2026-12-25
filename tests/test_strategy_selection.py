import numpy as np
import pandas as pd

from research.strategy_selection import _performance_table, evaluate_ticker
from strategies.registry import STRATEGIES


def test_strategy_selection_returns_per_ticker_oos_choices_and_benchmarks():
    rng = np.random.default_rng(12)
    index = pd.bdate_range("2005-01-03", "2016-12-31")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(index))))
    prices = pd.DataFrame({
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close,
    }, index=index)
    strategies = {
        "buy_and_hold": lambda frame: frame.assign(signal=1.0),
        "cash": lambda frame: frame.assign(signal=0.0),
    }

    result = evaluate_ticker(
        prices, 100_000, 0.001, 0.02, "next_open", 0.03,
        min_train_years=8, step_years=1, strategies=strategies,
    )

    selection = result["selection"]
    assert selection["oos"].index[0].year == 2013
    assert set(selection["choices"]["chosen"]) <= set(strategies)
    assert set(selection["frame"].columns) == set(strategies)
    assert (selection["choices"]["train_max_dd"] >=
            selection["choices"]["guardrail_max_dd"] - 1e-12).all()
    report = _performance_table(result, 0.03)
    assert {"annual", "sharpe", "max_dd", "exposure"} <= set(report.columns)
    assert "walk-forward selection" in report.index


def test_registry_includes_short_capable_donchian_candidate():
    close = [100] * 25 + list(range(99, 74, -1))
    prices = pd.DataFrame({
        "open": close, "high": close, "low": close, "close": close,
    }, index=pd.bdate_range("2020-01-01", periods=len(close)))

    signal = STRATEGIES["donchian_breakout_short"](prices)["signal"]

    assert (signal < 0).any()
