import secretshield

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import run_backtest
from backtesting.pipeline import run_pipeline
from portfolio.robustness import random_timing_test


def _prices(n=400, seed=2):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.003, n)), "close": close,
                         "high": close * 1.01, "low": close * 0.99, "volume": 1000},
                        index=pd.bdate_range("2019-01-01", periods=n))


def test_flat_portfolio_earns_the_cash_yield():
    df = _prices(); df["signal"] = 0.0
    res = run_backtest(df, 1000, 0.001, cash_rate=0.05)
    expected = 1000 * (1 + 0.05 / 252) ** (len(df) - 1)       # first bar has no return
    assert res["equity"].iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_default_cash_rate_changes_nothing():
    df = _prices(); df["signal"] = (np.arange(len(df)) % 40 < 20).astype(float)
    a = run_backtest(df, 1000, 0.001)["equity"]
    b = run_backtest(df, 1000, 0.001, cash_rate=0.0)["equity"]
    assert a.equals(b)


def test_fully_invested_earns_no_cash_yield():
    df = _prices(); df["signal"] = 1.0
    a = run_backtest(df, 1000, 0.001, cash_rate=0.0, fill="next_open")["equity"]
    b = run_backtest(df, 1000, 0.001, cash_rate=0.08, fill="next_open")["equity"]
    steady_ratios = (b / b.shift(1)).iloc[2:] / (a / a.shift(1)).iloc[2:]
    assert np.allclose(steady_ratios, 1.0, rtol=1e-12, atol=1e-12)


def test_partial_position_earns_yield_on_the_remainder():
    df = _prices(); df["signal"] = 0.5
    base = run_backtest(df, 1000, 0.0)["strategy_return"]
    cash = run_backtest(df, 1000, 0.0, cash_rate=0.04)["strategy_return"]
    assert np.allclose((cash - base).iloc[2:], 0.5 * 0.04 / 252, rtol=1e-9, atol=0)


def test_next_open_entry_splits_cash_across_old_and_new_exposure():
    df = _prices(40)
    df["signal"] = 0.0
    df.iloc[1, df.columns.get_loc("signal")] = 1.0

    base = run_backtest(df, 1000, 0.0, fill="next_open", cash_rate=0.0)
    cash = run_backtest(df, 1000, 0.0, fill="next_open", cash_rate=0.04)

    assert cash["strategy_return"].iloc[2] == pytest.approx(
        base["strategy_return"].iloc[2] + 0.5 * 0.04 / 252,
        rel=1e-9,
        abs=1e-12,
    )


def test_cash_does_not_apply_to_short_positions_as_extra_cash():
    df = _prices(); df["signal"] = -1.0                       # fully short: nothing uninvested
    a = run_backtest(df, 1000, 0.0, 0.02, cash_rate=0.0, fill="next_open")["equity"]
    b = run_backtest(df, 1000, 0.0, 0.02, cash_rate=0.05, fill="next_open")["equity"]
    steady_ratios = (b / b.shift(1)).iloc[2:] / (a / a.shift(1)).iloc[2:]
    assert np.allclose(steady_ratios, 1.0, rtol=1e-12, atol=1e-12)


def test_cash_yield_helps_a_low_exposure_strategy_through_the_pipeline():
    prices = _prices(1500)
    lo = run_pipeline(prices, "2021-01-01", 1000, 0.001, 0.0, False)["result"]["equity"].iloc[-1]
    hi = run_pipeline(prices, "2021-01-01", 1000, 0.001, 0.0, False, cash_rate=0.04)["result"]["equity"].iloc[-1]
    assert hi > lo


def test_random_timing_accepts_cash_rate():
    df = _prices(1500); rng = np.random.default_rng(4)
    df["signal"] = pd.Series(rng.integers(0, 2, len(df)), index=df.index).rolling(10).mean().round().fillna(0)
    res = run_backtest(df, 1000, 0.0005, cash_rate=0.03)
    out = random_timing_test(res, 0.0005, n=200, cash_rate=0.03)
    assert 0 <= out["p_value"] <= 1


def test_sharpe_rf_default_matches_plain_formula_and_subtracts_cash():
    from portfolio.metrics import sharpe_ratio
    r = pd.Series(np.random.default_rng(8).normal(0.0006, 0.01, 800))
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252), rel=1e-12)
    assert sharpe_ratio(r, rf=0.05) == pytest.approx((r.mean() - 0.05 / 252) / r.std() * np.sqrt(252), rel=1e-12)
    assert sharpe_ratio(r, rf=0.05) < sharpe_ratio(r)


def test_pipeline_summary_sharpe_is_excess_of_cash_rate():
    from portfolio.metrics import sharpe_ratio
    out = run_pipeline(_prices(1500), "2021-01-01", 1000, 0.001, 0.0, False, cash_rate=0.04)
    expected = sharpe_ratio(out["result"]["strategy_return"].iloc[1:].fillna(0), 0.04)
    assert out["summary"]["sharpe"] == pytest.approx(expected, rel=1e-12)


def test_cash_yield_alone_does_not_create_sharpe():
    # same strategy with and without cash yield: excess-of-cash Sharpe must not jump
    from portfolio.metrics import sharpe_ratio
    p = _prices(2500)
    a = run_pipeline(p, "2021-01-01", 1000, 0.001, 0.0, False, cash_rate=0.0)["summary"]["sharpe"]
    b = run_pipeline(p, "2021-01-01", 1000, 0.001, 0.0, False, cash_rate=0.04)["summary"]["sharpe"]
    assert abs(b - a) < 0.25
