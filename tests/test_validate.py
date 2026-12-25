import secretshield

import contextlib
import io
import sys
import types

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import run_backtest
from data.validate import validate_prices
from portfolio.metrics import max_drawdown


def _prices(n=600, seed=5):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.002, n)), "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": 1000.0},
                        index=pd.bdate_range("2020-01-01", periods=n))


def test_clean_data_is_unchanged_and_reports_nothing():
    df = _prices()
    out, issues = validate_prices(df)
    assert issues == [] and out.equals(df)


@pytest.mark.parametrize("invalid_open", [0.0, np.nan, np.inf])
def test_invalid_open_is_dropped_instead_of_using_the_future_close_as_a_fill(invalid_open):
    df = _prices(400)
    df["signal"] = 0.0
    df.iloc[299:, df.columns.get_loc("signal")] = 1.0          # position changes on bar 300
    invalid_date = df.index[300]
    df.iloc[300, df.columns.get_loc("open")] = invalid_open
    with pytest.raises(ValueError, match="open prices must be finite and positive"):
        run_backtest(df, 1000, 0.001, fill="next_open")
    clean, issues = validate_prices(df.drop(columns="signal"))
    clean["signal"] = df["signal"]
    assert invalid_date not in clean.index
    assert any("dropped 1 rows" in m and "non-positive open" in m for m in issues)
    assert np.isfinite(run_backtest(clean, 1000, 0.001, fill="next_open")["equity"]).all()


def test_one_day_spike_that_reverts_is_reported_but_retained():
    df = _prices()
    df.iloc[300, :4] = df.iloc[300, :4] * 0.01                  # bad print: 1% of the price for a day
    assert max_drawdown((1 + df["close"].pct_change().fillna(0)).cumprod()) < -0.9
    clean, issues = validate_prices(df)
    assert clean.equals(df)
    assert any("spike candidate" in m and "retained all rows" in m for m in issues)
    assert max_drawdown((1 + clean["close"].pct_change().fillna(0)).cumprod()) < -0.9


def test_persistent_big_move_is_kept_but_reported():
    df = _prices()
    df.iloc[400:, :4] = df.iloc[400:, :4] * 0.5                 # looks like an unadjusted 2:1 split
    clean, issues = validate_prices(df)
    assert len(clean) == len(df) and any("remain" in m for m in issues)


def test_nan_and_nonpositive_rows_are_dropped_and_duplicates_removed():
    df = _prices()
    df.iloc[10, df.columns.get_loc("close")] = np.nan
    df.iloc[20, df.columns.get_loc("low")] = -1.0
    df = pd.concat([df, df.iloc[[30]]])                          # duplicate date
    clean, issues = validate_prices(df)
    assert len(clean) == 600 - 2 and clean.index.is_unique and clean.index.is_monotonic_increasing
    assert any("duplicate" in m for m in issues)


def test_download_prices_applies_validation_and_prints_messages():
    glitchy = _prices(300).rename(columns=str.capitalize)
    glitchy.iloc[100, glitchy.columns.get_loc("Open")] = 0.0
    fake = types.ModuleType("yfinance")
    fake.download = lambda *a, **k: glitchy
    saved = sys.modules.get("yfinance")
    sys.modules["yfinance"] = fake
    sys.modules.pop("data.fetch", None)
    try:
        import data.fetch as fetch
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = fetch.download_prices("XYZ", "2020-01-01")
        assert (out["open"] > 0).all()
        assert "[data] XYZ:" in buf.getvalue()
    finally:
        sys.modules.pop("data.fetch", None)
        if saved is None:
            sys.modules.pop("yfinance", None)
        else:
            sys.modules["yfinance"] = saved


def test_multi_day_reverted_window_is_reported_but_retained():
    df = _prices()
    df.iloc[300:302, :4] = df.iloc[300:302, :4] * 0.01          # two bad days, like a data-vendor glitch
    clean, issues = validate_prices(df)
    assert clean.equals(df)
    assert any("spike candidate" in m and "retained all rows" in m for m in issues)
    assert max_drawdown((1 + clean["close"].pct_change().fillna(0)).cumprod()) < -0.9


def test_window_longer_than_the_limit_is_not_treated_as_a_glitch():
    from data.validate import MAX_BAD_DAYS
    df = _prices()
    k = MAX_BAD_DAYS + 3
    df.iloc[300:300 + k, :4] = df.iloc[300:300 + k, :4] * 0.4   # a long, real-looking drawdown that recovers late
    clean, _ = validate_prices(df)
    assert len(clean) == len(df)


def test_several_separate_windows_are_all_found():
    df = _prices()
    for start in (100, 250, 400):
        df.iloc[start:start + 3, :4] = df.iloc[start:start + 3, :4] * 5.0   # +400% bad prints
    clean, issues = validate_prices(df)
    assert clean.equals(df)
    assert any("3 price spike candidate(s)" in m and "retained all rows" in m for m in issues)


def test_internally_inconsistent_ohlc_is_dropped():
    df = _prices(20)
    df.iloc[10, df.columns.get_loc("high")] = 90.0
    df.iloc[10, df.columns.get_loc("low")] = 110.0
    clean, issues = validate_prices(df)
    assert len(clean) == len(df) - 1
    assert df.index[10] not in clean.index
    assert any("internally inconsistent OHLC" in message for message in issues)
