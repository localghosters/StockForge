import secretshield

import numpy as np
import pandas as pd

from backtesting.pipeline import run_pipeline
from strategies import trend_filter
from strategies.trend_filter import apply_band


def _prices(n=1500, seed=4):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.002, n)), "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": 1000.0},
                        index=pd.bdate_range("2018-01-01", periods=n))


def test_band_zero_changes_nothing():
    df = _prices()
    plain = trend_filter.signal(df, target_vol=0.10)
    assert plain.equals(trend_filter.signal(df, target_vol=0.10, band=0.0))
    close = df["close"]
    manual = sum((close > close.rolling(n).mean()).astype(float) for n in (50, 100, 200)) / 3
    assert trend_filter.signal(df).equals(manual)                      # the original rule, untouched


def test_small_moves_are_held_and_big_moves_follow():
    idx = pd.bdate_range("2020-01-01", periods=6)
    out = apply_band(pd.Series([0.5, 0.52, 0.47, 0.65, 0.66, 0.30], idx), band=0.1)
    assert list(out.round(2)) == [0.5, 0.5, 0.5, 0.65, 0.65, 0.30]


def test_a_full_exit_is_never_held_back():
    idx = pd.bdate_range("2020-01-01", periods=3)
    out = apply_band(pd.Series([0.4, 0.38, 0.0], idx), band=0.5)
    assert list(out) == [0.4, 0.4, 0.0]


def test_held_signal_stays_within_the_band_of_the_target_and_turnover_falls():
    df = _prices()
    raw = trend_filter.signal(df, target_vol=0.10)
    held = trend_filter.signal(df, target_vol=0.10, band=0.10)
    nonzero = raw != 0
    assert ((held - raw).abs()[nonzero] <= 0.10 + 1e-12).all()
    assert held.diff().abs().sum() < raw.diff().abs().sum()


def test_band_cuts_trading_through_the_pipeline():
    prices = _prices()
    def turnover(band):
        out = run_pipeline(prices, "2019-06-01", 100_000, 0.001, 0.0, False,
                           {"trend_filter": {"target_vol": 0.10, "band": band}}, "next_open", [trend_filter])
        return out["result"]["trade"].sum()
    assert turnover(0.10) < turnover(0.0)


def _import_study():
    import sys, types
    saved = sys.modules.get("yfinance")
    sys.modules["yfinance"] = types.ModuleType("yfinance")
    for m in ("data.fetch", "research.robustness", "research.band_study"):
        sys.modules.pop(m, None)
    import research.band_study as mod
    return mod, saved


def _restore_study(saved):
    import sys
    for m in ("data.fetch", "research.robustness", "research.band_study"):
        sys.modules.pop(m, None)
    if saved is None:
        sys.modules.pop("yfinance", None)
    else:
        sys.modules["yfinance"] = saved


def test_band_study_runs_and_the_band_reduces_trading():
    import contextlib, io
    mod, saved = _import_study()
    try:
        def fake(t, s, e=None):
            rng = np.random.default_rng(sum(map(ord, t)))
            n = 5200
            c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
            return pd.DataFrame({"open": c * (1 + rng.normal(0, 0.002, n)), "high": c * 1.01, "low": c * 0.99,
                                 "close": c, "volume": 1000.0}, index=pd.bdate_range("2004-01-02", periods=n))
        mod.download_prices = fake
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(["AAA", "BBB"], cash_rate=0.03)
        text = buf.getvalue()
        assert code == 0 and "EQUAL-WEIGHT PORTFOLIO by band" in text and "buy & hold" in text
        rows = [l.split() for l in text.splitlines() if l.strip().startswith("2006-2014 10")]
        turnover = [float(r[-2]) for r in rows]
        assert len(turnover) == len(mod.BANDS) and turnover[0] > turnover[-1]
    finally:
        _restore_study(saved)
