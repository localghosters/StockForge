import secretshield

import contextlib
import io
import sys
import types

import numpy as np
import pandas as pd
import pytest

import config
from data.universe import ETF_ASSETS, UNIVERSES
from portfolio.scorecard import grade, sharpe, simple_returns
from strategies import trend_filter
from strategies.registry import DESCRIPTIONS, STRATEGIES


def _prices(seed, n=900):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.011, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.002, n)), "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1000.0},
                        index=pd.bdate_range(end="2026-11-27", periods=n))


def test_sharpe_subtracts_the_cash_rate_and_defaults_to_the_old_formula():
    x = np.random.default_rng(1).normal(0.0006, 0.01, 800)
    r = pd.Series(x)
    assert abs(sharpe(r) - x.mean() / x.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert abs(sharpe(r, 0.05) - (x.mean() - 0.05 / 252) / x.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert sharpe(r, 0.05) < sharpe(r)


def test_idle_capital_earns_the_cash_rate_in_the_random_timing_baseline():
    idx = pd.bdate_range("2020-01-01", periods=10)
    flat = pd.Series(0.0, idx)
    out = simple_returns(flat, pd.Series(0.01, idx), 0.001, cash_rate=0.05)
    assert np.allclose(out, 0.05 / 252)
    half = simple_returns(pd.Series(0.5, idx), pd.Series(0.0, idx), 0.0, cash_rate=0.05)
    assert np.allclose(half, 0.5 * 0.05 / 252)


def test_a_pure_cash_yield_does_not_create_a_sharpe_edge():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2021-01-01", periods=800)
    asset = pd.Series(rng.normal(0.0003, 0.01, 800), idx)
    position = pd.Series(0.0, idx)                                    # never invested
    net = simple_returns(position, asset, 0.001, cash_rate=0.04)
    checks, info, passed, values = grade(net, asset, 0, net, [(position, asset)], 0.001, cash_rate=0.04)
    assert values["sharpe"] < 1.0                                    # the raw Sharpe of pure cash would be huge
    assert values["sharpe_low"] <= values["sharpe"]


def test_registry_has_the_live_rule_and_it_matches_the_config():
    assert "live_rule" in STRATEGIES and "live_rule" in DESCRIPTIONS
    assert "regime_long" not in STRATEGIES and "regime_long_short" not in STRATEGIES
    prices = _prices(3)
    expected = trend_filter.signal(prices, lookbacks=tuple(config.LIVE_LOOKBACKS),
                                   target_vol=config.LIVE_VOL_TARGET or None, band=config.LIVE_BAND)
    assert STRATEGIES["live_rule"](prices)["signal"].equals(expected)
    assert set(STRATEGIES) == set(DESCRIPTIONS)


def test_etf_assets_universe_exists_and_matches_the_live_basket_default():
    assert UNIVERSES["etf_assets"] == ETF_ASSETS == [
        "SPY", "QQQ", "EFA", "TLT", "GLD", "IEF", "EEM", "VNQ", "DBC"
    ]
    assert set(UNIVERSES) == {"etf_assets"}


def _import_runner():
    saved = sys.modules.get("yfinance")
    sys.modules["yfinance"] = types.ModuleType("yfinance")
    for m in ("data.fetch", "research.scorecard"):
        sys.modules.pop(m, None)
    import research.scorecard as mod
    return mod, saved


def _restore(saved):
    for m in ("data.fetch", "research.scorecard"):
        sys.modules.pop(m, None)
    if saved is None:
        sys.modules.pop("yfinance", None)
    else:
        sys.modules["yfinance"] = saved


def test_scorecard_runs_end_to_end_on_the_etf_universe_with_a_cash_rate():
    mod, saved = _import_runner()
    try:
        mod.get_prices = lambda t: _prices(sum(map(ord, t)))
        mod.create_tables = lambda: None
        res = {s: mod.run_scorecard(s, "etf_assets", "2024-01-01", cash_rate=0.03)
               for s in ("buy_and_hold", "live_rule", "rsi2_mean_reversion", "donchian_breakout")}
        for name, r in res.items():
            assert r is not None and r["total"] == 6 and r["stocks"] == 9 and r["cash_rate"] == 0.03, name
            assert r["tickers"] == ETF_ASSETS
            assert set(r["per_asset"]) == set(ETF_ASSETS)
            assert any(m == "Cash yield" and v.startswith("3.00%") for m, v in r["info"])
        buy_and_hold = res["buy_and_hold"]
        assert buy_and_hold["values"]["sharpe"] == pytest.approx(
            buy_and_hold["values"]["bh_sharpe"]
        )
        assert buy_and_hold["values"]["strategy_annual"] == pytest.approx(
            buy_and_hold["values"]["bh_annual"]
        )
        random_row = [c for c in res["buy_and_hold"]["checks"] if c[0] == "Random timing p"][0]
        assert "goal" in random_row[2]                                 # the pass bar and the goal are both shown
        assert res["buy_and_hold"]["values"]["random_p_goal"] is False  # buy and hold meets no timing goal
        zero = mod.run_scorecard("live_rule", "etf_assets", "2024-01-01", cash_rate=0.0)
        assert res["live_rule"]["values"]["strategy_annual"] > zero["values"]["strategy_annual"]
        added = mod.run_scorecard(
            "live_rule", "etf_assets", "2024-01-01",
            extra_tickers=[" tlt ", "extra"],
        )
        assert added["tickers"] == ETF_ASSETS + ["EXTRA"]
        assert added["universe"] == "etf_assets + EXTRA"
        assert added["stocks"] == 10
        tuned = mod.run_scorecard(
            "donchian_breakout", "etf_assets", "2024-01-01",
            strategy_params={"entry_window": 30, "exit_window": 10},
            end="2025-12-31",
        )
        assert tuned["stocks"] == 9
        assert tuned["tickers"] == ETF_ASSETS
    finally:
        _restore(saved)


def test_cost_stress_doubles_both_fee_and_borrow_rate():
    mod, saved = _import_runner()
    try:
        mod.get_prices = lambda ticker: _prices(sum(map(ord, ticker)), n=130)
        mod.tickers_for = lambda universe, extra_tickers=None: ["SPY"]
        mod.create_tables = lambda: None
        calls = []
        run_backtest = mod.run_backtest

        def track_backtest(*args, **kwargs):
            calls.append((args[2], args[3]))
            return run_backtest(*args, **kwargs)

        mod.run_backtest = track_backtest
        mod.run_scorecard(
            "live_rule", "etf_assets", "2024-01-01", fee=0.001, borrow=0.02
        )
        assert calls[:3] == [(0.001, 0.02), (0.002, 0.04), (0.001, 0.0)]
    finally:
        _restore(saved)
def test_scorecard_cli_prints_the_honesty_caveats_and_returns_zero():
    mod, saved = _import_runner()
    try:
        mod.get_prices = lambda t: _prices(sum(map(ord, t)))
        mod.create_tables = lambda: None
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(["--strategy", "live_rule", "--universe", "etf_assets", "--start", "2024-01-01", "--cash-rate", "0.03"])
        out = buf.getvalue()
        assert code == 0 and "default nine-ETF basket" in out and "worth paper trading" in out and "Cash yield" in out
    finally:
        _restore(saved)


def test_report_lines_keep_a_space_between_label_and_value():
    from portfolio.scorecard import print_report
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_report([("Sharpe ratio", "0.63", "at least 1.0", False)], [("Cash yield", "3.00% (Sharpe is in excess of it)")], 0)
    line = [l for l in buf.getvalue().splitlines() if l.startswith("Cash yield")][0]
    assert line.startswith("Cash yield ") and "3.00%" in line


def test_live_lookbacks_and_band_defaults_are_sane_and_used():
    import live.signals_today as sg
    assert tuple(config.LIVE_LOOKBACKS) == (50, 100, 200)
    assert config.LIVE_VOL_TARGET == 0.0 and 0 <= config.LIVE_BAND <= 0.3
    prices = _prices(5)
    saved = config.LIVE_LOOKBACKS
    try:
        config.LIVE_LOOKBACKS = (50,)
        w = sg.target_weights({"AAA": prices}, vol_target=None)
        assert w["signal"].iloc[0] == trend_filter.signal(prices, lookbacks=(50,)).iloc[-1]
        assert STRATEGIES["live_rule"](prices)["signal"].equals(
            trend_filter.signal(prices, lookbacks=(50,), target_vol=config.LIVE_VOL_TARGET or None, band=config.LIVE_BAND))
    finally:
        config.LIVE_LOOKBACKS = saved
