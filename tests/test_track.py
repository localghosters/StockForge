import secretshield

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from live.log import LOG_COLUMNS, read_log
from live.track import MIN_DAYS_TO_JUDGE, run_tracker, simulate, summarize, target_schedule

HEADER = ",".join(LOG_COLUMNS) + "\n"


def _tmp():
    return Path(tempfile.mkdtemp())


def _gappy_prices(n=14, start="2026-01-05"):
    """Each day: +2% overnight gap, then open-to-close fall so the close rises exactly 1%."""
    idx = pd.bdate_range(start, periods=n)
    close = 100 * 1.01 ** np.arange(n)
    open_ = np.r_[100.0, close[:-1] * 1.02]
    return pd.DataFrame({"open": open_, "close": close}, index=idx)


def _targets(index, rows):
    return pd.DataFrame(rows, index=pd.to_datetime(index), columns=["AAA"])


def test_read_log_handles_current_and_legacy_rows():
    p = _tmp() / "log.csv"
    p.write_text(HEADER
                 + "AAA,2026-01-07,100,0.01,1.0,0.5,2026-01-08\n"
                 + "AAA,2026-01-08,101,0.02,1.0,0.4,0.5,True,2026-01-09\n"      # legacy 9-field row
                 + "garbage\n")
    df = read_log(p)
    assert list(df["weight"]) == [0.5, 0.4]
    assert df["last_date"].iloc[0] == pd.Timestamp("2026-01-07")


def test_target_schedule_latest_run_wins_and_missing_ticker_keeps_old_weight():
    log = pd.DataFrame({
        "ticker": ["AAA", "AAA", "BBB", "AAA"],
        "last_date": pd.to_datetime(["2026-01-07", "2026-01-07", "2026-01-07", "2026-01-08"]),
        "weight": [0.1, 0.3, 0.2, 0.5],
        "run_date": ["2026-01-08", "2026-01-09", "2026-01-08", "2026-01-09"]})
    sched = target_schedule(log)
    assert sched.loc["2026-01-07", "AAA"] == 0.3            # the later run of the same signal date wins
    assert sched.loc["2026-01-08", "BBB"] == 0.2            # BBB not logged that day: keeps its weight


def test_signal_takes_effect_at_next_open_and_exits_keep_the_overnight_gap():
    px = _gappy_prices()
    days = px.index
    fee = 0.001
    # enter after day 3's close, exit after day 7's close
    targets = _targets([days[3], days[7]], [[1.0], [0.0]])
    sim = simulate(targets, {"AAA": px}, fee_rate=fee)

    intraday = px["close"] / px["open"] - 1
    overnight = px["open"] / px["close"].shift(1) - 1
    # day 4: old weight 0 earns the overnight gap (nothing), new weight 1 earns open->close; pays the entry fee
    assert np.isclose(sim["paper_return"].iloc[0], intraday.iloc[4] - fee)
    # day 5: fully invested all day: earns the full close-to-close 1%
    assert np.isclose(sim.loc[days[5], "paper_return"], 0.01)
    # day 8: the exit is at the open, so the overnight gap is still earned; pays the exit fee
    assert np.isclose(sim.loc[days[8], "paper_return"], overnight.iloc[8] - fee)
    # after the exit nothing is held
    assert np.isclose(sim.loc[days[9], "paper_return"], 0.0)
    # the benchmark just holds: it earns the 1% every day
    assert np.allclose(sim["bh_return"], 0.01)


def test_uninvested_portfolio_earns_the_cash_rate():
    px = _gappy_prices()
    targets = _targets([px.index[1]], [[0.0]])
    sim = simulate(targets, {"AAA": px}, fee_rate=0.0, cash_rate=0.05)
    assert np.allclose(sim["paper_return"], 0.05 / 252)


def test_next_open_rebalance_splits_cash_across_old_and_new_exposure():
    px = _gappy_prices()
    targets = _targets([px.index[1]], [[1.0]])
    sim = simulate(targets, {"AAA": px}, fee_rate=0.0, cash_rate=0.05)

    entry_day = px.index[2]
    assert np.isclose(
        sim.loc[entry_day, "paper_return"],
        px.loc[entry_day, "close"] / px.loc[entry_day, "open"] - 1
        + 0.5 * 0.05 / 252,
    )


def test_different_trading_calendars_do_not_create_nans():
    a = _gappy_prices(20)
    b = _gappy_prices(20).drop(_gappy_prices(20).index[[6, 7, 12]])      # B has holidays A does not
    log = pd.DataFrame({"ticker": ["AAA", "BBB"], "last_date": pd.to_datetime([a.index[2]] * 2),
                        "weight": [0.5, 0.5], "run_date": ["x", "x"]})
    sim = simulate(target_schedule(log), {"AAA": a, "BBB": b}, 0.001)
    assert np.isfinite(sim[["paper_return", "bh_return", "paper_equity", "bh_equity"]].to_numpy()).all()


def test_run_tracker_end_to_end_flags_short_history_and_not_long_history():
    def loader_for(n):
        return lambda t, start, end=None: _gappy_prices(n, "2025-09-01")
    p = _tmp() / "log.csv"
    idx = _gappy_prices(5, "2025-09-01").index
    p.write_text(HEADER + f"AAA,{idx[1].date()},100,0.01,1.0,1.0,{idx[2].date()}\n")
    short = run_tracker(p, fee_rate=0.001, loader=loader_for(30))
    assert not short["summary"]["enough_data"] and any("too early" in w for w in short["warnings"])
    long_ = run_tracker(p, fee_rate=0.001, loader=loader_for(MIN_DAYS_TO_JUDGE + 40))
    assert long_["summary"]["enough_data"] and long_["summary"]["days"] > MIN_DAYS_TO_JUDGE
    assert set(long_["summary"]) >= {"paper_total", "bh_total", "paper_max_dd", "bh_max_dd", "turnover_per_year"}


def test_dashboard_tracker_reconstructs_history_before_first_logged_signal():
    prices = _gappy_prices(900, "2023-01-02")
    prices.index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(prices))
    first_log_date = prices.index[-3].date()
    p = _tmp() / "log.csv"
    p.write_text(HEADER + f"AAA,{first_log_date},100,0.01,1.0,0.25,{first_log_date}\n")
    requested_starts = []

    def loader(ticker, start, end=None):
        requested_starts.append(start)
        return prices

    result = run_tracker(p, fee_rate=0.001, loader=loader, reconstruct_history=True)

    assert requested_starts and requested_starts[0] < str(first_log_date)
    assert result["reconstructed_signal_dates"] > 300
    assert result["signal_dates"] == 1
    assert result["summary"]["days"] > MIN_DAYS_TO_JUDGE
    assert any("hypothetical" in warning for warning in result["warnings"])


def test_missing_or_future_log_gives_clear_errors():
    missing = _tmp() / "nope.csv"
    try:
        run_tracker(missing, loader=lambda *a, **k: None)
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as e:
        assert "signals" in str(e)
    px = _gappy_prices(5, "2025-09-01")
    targets = _targets([px.index[-1] + pd.Timedelta(days=30)], [[1.0]])
    try:
        simulate(targets, {"AAA": px})
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "no price data after" in str(e)


def test_cli_gives_a_friendly_message_instead_of_a_traceback():
    import contextlib
    import io
    from live.track import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(["--log", str(_tmp() / "does_not_exist.csv")])
    assert code == 1 and "Cannot track yet" in buf.getvalue() and "signals" in buf.getvalue()
