import secretshield

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import live.signals_today as sig
from live.log import LOG_COLUMNS, read_previous_signals, read_previous_weights


def _out(signals, tickers=("AAA", "BBB")):
    n = len(tickers)
    return pd.DataFrame({"ticker": list(tickers), "last_date": ["2026-11-27"] * n, "close": [1.0] * n,
                         "sma200_gap": [0.1] * n, "signal": signals, "weight": [s / n for s in signals]})


def _log(rows):
    p = Path(tempfile.mkdtemp()) / "log.csv"
    p.write_text(",".join(LOG_COLUMNS) + "\n" + "".join(rows))
    return p


def test_previous_signals_and_weights_read_from_current_and_legacy_rows():
    p = _log(["AAA,2026-11-24,1,0.1,0.50,0.25,2026-11-25\n",
              "AAA,2026-11-27,1,0.1,0.60,0.30,0.25,True,2026-11-27\n"])      # legacy 9-field row
    assert read_previous_signals(p) == {"AAA": 0.60} and read_previous_weights(p) == {"AAA": 0.30}


def test_band_zero_or_no_log_changes_nothing():
    out = _out([0.52, 0.30])
    assert sig.apply_live_band(out, 0.0, Path("/nope.csv")).equals(out)
    assert sig.apply_live_band(out, 0.1, Path(tempfile.mkdtemp()) / "missing.csv")["signal"].tolist() == [0.52, 0.30]


def test_small_moves_are_held_large_moves_and_exits_go_through():
    p = _log(["AAA,2026-11-26,1,0.1,0.50,0.25,2026-11-26\n", "BBB,2026-11-26,1,0.1,0.50,0.25,2026-11-26\n"])
    held = sig.apply_live_band(_out([0.55, 0.0]), 0.10, p)            # AAA small move, BBB exits fully
    assert held["signal"].tolist() == [0.50, 0.0] and held["band_held"].tolist() == [True, False]
    assert np.isclose(held["weight"].iloc[0], 0.25)                   # weight follows the held signal
    moved = sig.apply_live_band(_out([0.80, 0.51]), 0.10, p)
    assert moved["signal"].tolist() == [0.80, 0.50] and moved["band_held"].tolist() == [False, True]


def test_logged_signal_is_the_held_one_so_the_band_follows_the_log():
    p = Path(tempfile.mkdtemp()) / "log.csv"
    first = sig.apply_live_band(_out([0.50, 0.50]), 0.10, p)          # no log yet: written as is
    sig.log_signals(first, p)
    second = sig.apply_live_band(_out([0.56, 0.62]), 0.10, p)         # +0.06 held, +0.12 moves
    sig.log_signals(second, p)
    assert second["signal"].tolist() == [0.50, 0.62]
    assert read_previous_signals(p) == {"AAA": 0.50, "BBB": 0.62}


def test_main_accepts_band_and_reports_held_rows():
    p = Path(tempfile.mkdtemp()) / "log.csv"
    state = {"n": 0}
    def fake_build(tickers, vol_target=None, **k):
        state["n"] += 1
        sg = [0.50, 0.50] if state["n"] == 1 else [0.55, 0.50]
        return _out(sg, tuple(tickers))
    old_build, old_log, old_tracker = sig.build_signals, sig.LOG, sig.run_tracker
    sig.build_signals, sig.LOG = fake_build, p
    sig.run_tracker = lambda *args, **kwargs: {
        "sim": pd.DataFrame({"paper_equity": [1.0] * sig.MIN_DAYS_TO_JUDGE})
    }
    try:
        for _ in range(2):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sig.main(["AAA", "BBB", "--band", "0.10"])
        assert "band_held" in buf.getvalue()
        assert read_previous_signals(p) == {"AAA": 0.50, "BBB": 0.50}   # AAA's 0.55 was held at 0.50
    finally:
        sig.build_signals, sig.LOG, sig.run_tracker = old_build, old_log, old_tracker


def test_drawdown_guard_reduces_targets_until_recovery():
    out = _out([0.8, 0.6])
    equity = pd.Series([1.0, 0.92] + [0.95] * (sig.MIN_DAYS_TO_JUDGE - 2))
    guarded = sig.apply_live_drawdown_guard(out, equity)
    assert guarded["weight"].tolist() == [0.2, 0.15]
    assert guarded["signal"].tolist() == [0.8, 0.6]
    assert guarded["drawdown_scale"].eq(0.5).all()
    assert guarded["drawdown_guard_active"].all()


def test_drawdown_guard_waits_for_history_and_reactivates_after_recovery():
    out = _out([0.8, 0.6])
    short_history = sig.apply_live_drawdown_guard(out, pd.Series([1.0, 0.9]))
    assert short_history["weight"].tolist() == [0.4, 0.3]
    assert not short_history["drawdown_guard_active"].any()

    recovered_equity = pd.Series(
        [1.0, 0.92] + [0.97] * (sig.MIN_DAYS_TO_JUDGE - 2)
    )
    recovered = sig.apply_live_drawdown_guard(out, recovered_equity)
    assert recovered["weight"].tolist() == [0.4, 0.3]
    assert not recovered["drawdown_guard_active"].any()
