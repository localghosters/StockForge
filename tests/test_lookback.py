import secretshield

import contextlib
import io
import sys
import types

import numpy as np
import pandas as pd


def _fake_prices(seed=1, n=3500):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.002, n)), "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": 1000.0},
                        index=pd.bdate_range("2005-01-03", periods=n))


def _import_script():
    fake = types.ModuleType("yfinance")
    saved = sys.modules.get("yfinance")
    sys.modules["yfinance"] = fake
    for m in ("data.fetch", "research.robustness", "research.lookback_sensitivity"):
        sys.modules.pop(m, None)
    import research.lookback_sensitivity as mod
    return mod, saved


def _restore(saved):
    for m in ("data.fetch", "research.robustness", "research.lookback_sensitivity"):
        sys.modules.pop(m, None)
    if saved is None:
        sys.modules.pop("yfinance", None)
    else:
        sys.modules["yfinance"] = saved


def test_sma_signal_is_one_above_the_average_and_zero_below():
    mod, saved = _import_script()
    try:
        df = _fake_prices()
        sig = mod.sma_builder(100)(df)["signal"]
        manual = (df["close"] > df["close"].rolling(100).mean()).astype(float)
        assert sig.equals(manual) and set(sig.unique()) <= {0.0, 1.0}
    finally:
        _restore(saved)


def test_script_runs_end_to_end_on_synthetic_data_and_prints_every_window():
    mod, saved = _import_script()
    try:
        mod.download_prices = lambda t, s, e=None: _fake_prices(seed=sum(map(ord, t)))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.main(["AAA", "BBB"], cash_rate=0.03)
        text = buf.getvalue()
        assert "AVERAGE ACROSS TICKERS" in text and "EQUAL-WEIGHT PORTFOLIO" in text
        for n in mod.WINDOWS:
            assert f" {n} " in text
    finally:
        _restore(saved)
