import secretshield

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import live.signals_today as sig
from live.log import LOG_COLUMNS


def _uptrend(n=400, seed=0):
    close = 100 * 1.002 ** np.arange(n) * (1 + 0.0005 * seed)             # steady, deterministic climb
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
                        index=pd.bdate_range(end="2026-11-27", periods=n))


def test_weights_split_equally_across_the_basket_in_a_clear_uptrend():
    out = sig.target_weights({t: _uptrend(seed=i) for i, t in enumerate("ABCDE")}, vol_target=None)
    assert np.allclose(out["weight"], 0.2) and np.allclose(out["signal"], 1.0)


def test_build_signals_uses_the_loader_and_skips_short_histories():
    def loader(t, start, end=None):
        return _uptrend(50) if t == "SHORT" else _uptrend()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = sig.build_signals(["AAA", "SHORT", "BBB"], loader=loader)
    assert list(out["ticker"]) == ["AAA", "BBB"] and "skipping SHORT" in buf.getvalue()


def test_log_keeps_a_stable_schema_and_flags_real_changes_only():
    p = Path(tempfile.mkdtemp()) / "log.csv"
    first = pd.DataFrame({"ticker": ["AAA", "BBB"], "last_date": ["2026-11-27"] * 2, "close": [1.0, 2.0],
                          "sma200_gap": [0.1, 0.2], "signal": [1.0, 0.5], "weight": [0.5, 0.25]})
    for _ in range(3):                                                    # three runs: the old bug broke the third
        second = first.assign(weight=[0.5, 0.30])
        shown = sig.log_signals(second, p)
    assert list(pd.read_csv(p).columns) == LOG_COLUMNS and len(pd.read_csv(p)) == 6
    assert bool(shown.loc[shown["ticker"] == "BBB", "changed"].iloc[0]) is False   # 0.30 vs 0.30
    shown2 = sig.log_signals(first.assign(weight=[0.5, 0.10]), p)
    flags = dict(zip(shown2["ticker"], shown2["changed"]))
    assert flags == {"AAA": False, "BBB": True}


def test_main_respects_no_log_and_zero_vol_target_means_off():
    p = Path(tempfile.mkdtemp()) / "log.csv"
    seen = {}
    def fake_build(tickers, vol_target=None, **k):
        seen["vol"] = vol_target
        return sig.target_weights({t: _uptrend(seed=i) for i, t in enumerate(tickers)}, vol_target)
    old_build, old_log = sig.build_signals, sig.LOG
    sig.build_signals, sig.LOG = fake_build, p
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sig.main(["AAA", "BBB", "--vol-target", "0", "--no-log"])
        assert seen["vol"] is None and not p.exists() and "Invested:" in buf.getvalue()
    finally:
        sig.build_signals, sig.LOG = old_build, old_log


def test_build_signals_reports_loader_errors_and_skips_invalid_tickers():
    def loader(t, start, end=None):
        if t == "BAD":
            raise RuntimeError("offline")
        return _uptrend()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = sig.build_signals(["AAA", "BAD"], loader=loader)
    assert list(out["ticker"]) == ["AAA"]
    assert "download failed: offline" in buf.getvalue()
