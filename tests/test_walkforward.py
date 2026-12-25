import secretshield

import contextlib
import io
import sys
import types

import numpy as np
import pandas as pd

import config
from portfolio.walkforward import summarize, walk_forward


def _regime_streams(flip_year=2013, start="2005-01-03", end="2020-12-31"):
    """A earns +0.1%/day before flip_year then loses 0.1%/day; B is the mirror image; C only wakes up later."""
    idx = pd.bdate_range(start, end)
    noise = np.where(np.arange(len(idx)) % 2 == 0, 0.0002, -0.0002)        # keeps std > 0, mean 0
    after = idx.year >= flip_year
    a = np.where(after, -0.001, 0.001) + noise
    b = np.where(after, 0.001, -0.001) + noise
    c = np.where(after, 0.01, 0.0)
    return {"A": pd.Series(a, idx), "B": pd.Series(b, idx), "C": pd.Series(c, idx)}


def test_the_choice_uses_only_data_from_before_the_test_year():
    wf = walk_forward(_regime_streams(), min_train_years=8)
    first = wf["choices"].iloc[0]
    assert first["from"] == 2013 and first["chosen"] == "A"          # A won 2005-2012 ...
    in_2013 = wf["oos"].loc["2013"]
    assert in_2013["wf_return"].mean() < 0                            # ... even though A loses in 2013
    # C is the best performer from 2013 on, but nothing in the past told you that
    assert "C" not in set(wf["oos"].loc["2013", "chosen"])


def test_expanding_and_rolling_windows_choose_differently_after_a_regime_change():
    two = {k: v for k, v in _regime_streams().items() if k in ("A", "B")}      # C would win both after 2013
    expanding = walk_forward(two, min_train_years=8, rolling=False)["choices"].set_index("from")
    rolling = walk_forward(two, min_train_years=8, rolling=True)["choices"].set_index("from")
    assert expanding.loc[2018, "chosen"] == "A"       # long memory still remembers the good early years
    assert rolling.loc[2018, "chosen"] == "B"         # the last 8 years favour B


def test_blocks_dates_and_step_size():
    wf = walk_forward(_regime_streams(), min_train_years=8, step_years=2)
    ch = wf["choices"]
    assert list(ch["from"])[:3] == [2013, 2015, 2017] and ch["to"].iloc[0] == 2014
    assert wf["oos"].index[0] >= pd.Timestamp("2013-01-01") and wf["oos"].index[-1].year == 2020
    assert wf["frame"].index.equals(wf["oos"].index)


def test_not_enough_history_gives_a_clear_error():
    short = {"A": pd.Series(0.001, pd.bdate_range("2018-01-01", "2020-12-31"))}
    try:
        walk_forward(short, min_train_years=8)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "not enough history" in str(e)


def test_summarize_known_series():
    idx = pd.bdate_range("2020-01-01", periods=4)
    s = summarize(pd.Series([0.0, -0.5, 1.0, 0.0], idx))              # equity 1 -> 0.5 -> 1.0
    assert abs(s["max_dd"] - (-0.5)) < 1e-12
    flat = summarize(pd.Series(0.001, pd.bdate_range("2020-01-01", periods=252)))
    assert abs(flat["annual"] - (1.001 ** 252 - 1)) < 1e-9


def test_summarize_includes_starting_capital_in_drawdown_peak():
    idx = pd.bdate_range("2020-01-01", periods=2)
    result = summarize(pd.Series([-0.1, 0.02], index=idx))
    assert abs(result["max_dd"] + 0.1) < 1e-12


def test_rf_is_subtracted_before_ranking():
    # a stream that merely earns the cash rate has an excess Sharpe near zero, so it must lose to a real edge
    idx = pd.bdate_range("2005-01-03", "2016-12-31")
    rng = np.random.default_rng(3)
    cash_like = pd.Series(0.05 / 252 + rng.normal(0, 1e-5, len(idx)), idx)
    edge = pd.Series(0.05 / 252 + 0.0004 + rng.normal(0, 0.005, len(idx)), idx)
    wf = walk_forward({"cash": cash_like, "edge": edge}, min_train_years=8, rf=0.05)
    assert (wf["choices"]["chosen"] == "edge").all()


def test_drawdown_guardrail_rejects_high_sharpe_candidate_with_deeper_drawdown():
    idx = pd.bdate_range("2005-01-03", "2016-12-31")
    noise = np.where(np.arange(len(idx)) % 2 == 0, 0.001, -0.001)
    benchmark = pd.Series(0.0002 + noise, index=idx)
    risky = pd.Series(0.005 + noise * 0.1, index=idx)
    risky.iloc[100] = -0.5
    streams = {
        "risky": risky,
        "safe": benchmark,
        "buy_and_hold": benchmark,
    }

    unguarded = walk_forward(streams, min_train_years=8)
    guarded = walk_forward(
        streams, min_train_years=8, drawdown_guardrail="buy_and_hold",
    )

    assert unguarded["choices"].iloc[0]["chosen"] == "risky"
    assert guarded["choices"].iloc[0]["chosen"] == "safe"
    assert guarded["choices"].iloc[0]["train_max_dd"] >= (
        guarded["choices"].iloc[0]["guardrail_max_dd"] - 1e-12
    )


def _fake_prices(seed, n=5200):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, n)))
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.002, n)), "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": 1000.0},
                        index=pd.bdate_range("2004-01-02", periods=n))


def _import_script():
    saved = sys.modules.get("yfinance")
    sys.modules["yfinance"] = types.ModuleType("yfinance")
    for m in ("data.fetch", "research.robustness", "research.lookback_sensitivity", "research.walk_forward"):
        sys.modules.pop(m, None)
    import research.walk_forward as mod
    return mod, saved


def _restore(saved):
    for m in ("data.fetch", "research.robustness", "research.lookback_sensitivity", "research.walk_forward"):
        sys.modules.pop(m, None)
    if saved is None:
        sys.modules.pop("yfinance", None)
    else:
        sys.modules["yfinance"] = saved


def test_script_runs_end_to_end_and_reports_every_section():
    mod, saved = _import_script()
    try:
        mod.download_prices = lambda t, s, e=None: _fake_prices(sum(map(ord, t)))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(["AAA", "BBB"], cash_rate=0.03)
        text = buf.getvalue()
        assert code == 0
        for needle in ("RULE CHOSEN EACH PERIOD", "OUT-OF-SAMPLE COMPARISON", "walk-forward (re-chosen)",
                       "fixed 200-day", "buy & hold", "PAIRED BOOTSTRAP", "times chosen"):
            assert needle in text, needle
    finally:
        _restore(saved)


def test_script_reports_when_history_is_too_short():
    mod, saved = _import_script()
    try:
        mod.download_prices = lambda t, s, e=None: _fake_prices(7, n=1500)     # about 6 years
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(["AAA"], min_train_years=8)
        assert code == 1 and "not enough history" in buf.getvalue()
    finally:
        _restore(saved)


def test_vote_mode_runs_end_to_end_and_includes_the_live_rule():
    mod, saved = _import_script()
    try:
        mod.download_prices = lambda t, s, e=None: _fake_prices(sum(map(ord, t)))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(["AAA", "BBB"], cash_rate=0.03, rule="vote")
        text = buf.getvalue()
        assert code == 0 and "rule family: vote" in text and "12 candidates" in text
        live_label = "50/100/200 no vt" if not config.LIVE_VOL_TARGET else (
            "50/100/200 vt" + str(int(round(config.LIVE_VOL_TARGET * 100)))
        )
        for needle in ("fixed " + live_label, "fixed 50/100/200 no vt", "RULE CHOSEN EACH PERIOD",
                       "walk-forward minus", "buy & hold"):
            assert needle in text, needle
    finally:
        _restore(saved)


def test_vote_candidates_are_the_documented_twelve_and_the_live_rule_matches_the_config():
    mod, saved = _import_script()
    try:
        cands = mod.vote_candidates()
        assert len(cands) == 12 and mod.LIVE_LABEL in cands
        live_vol_label = (
            "no vt" if not config.LIVE_VOL_TARGET
            else "vt" + str(int(round(config.LIVE_VOL_TARGET * 100)))
        )
        assert mod.LIVE_LABEL == "50/100/200 " + live_vol_label
    finally:
        _restore(saved)
