import secretshield

import contextlib
import io
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from live.log import LOG_COLUMNS, read_latest
from live.rebalance import main, parse_holdings, plan_rebalance

TODAY = date(2026, 11, 30)


def _targets(weights, closes=None, last_date="2026-11-27"):
    tickers = list("ABCDE")[:len(weights)]
    closes = closes or [100.0] * len(weights)
    return pd.DataFrame({"ticker": tickers, "close": closes, "weight": weights, "last_date": [last_date] * len(weights)})


def test_parse_holdings_ignores_header_blank_and_junk_lines():
    assert parse_holdings("ticker,shares\nspy, 10\n\nqqq;5.5\nbad,line\nx") == {"SPY": 10.0, "QQQ": 5.5}


def test_initial_purchase_uses_whole_shares_and_reports_cash_and_cost():
    plan = plan_rebalance(_targets([0.123, 0.20], [70.0, 33.0]), capital=10_000, fee_rate=0.001, today=TODAY)
    t = plan["table"].set_index("ticker")
    assert t.loc["A", "target_shares"] == 17            # 1230 / 70 = 17.57 -> 17 whole shares
    assert t.loc["B", "target_shares"] == 60            # 2000 / 33 = 60.6 -> 60
    s = plan["summary"]
    assert abs(s["invested_after"] - (17 * 70 + 60 * 33)) < 1e-9
    assert abs(s["est_cost"] - s["traded_amount"] * 0.001) < 1e-9
    assert abs(s["cash_after"] - (10_000 - s["invested_after"] - s["est_cost"])) < 1e-9


def test_trades_are_the_difference_and_tiny_ones_are_skipped():
    targets = _targets([0.20, 0.20, 0.20])                                   # 100 each, capital 100k -> 200 shares each
    plan = plan_rebalance(targets, 100_000, {"A": 150, "B": 300, "C": 199}, min_trade_frac=0.005, today=TODAY)
    t = plan["table"].set_index("ticker")
    assert (t.loc["A", "action"], t.loc["A", "trade_shares"]) == ("BUY", 50)
    assert (t.loc["B", "action"], t.loc["B", "trade_shares"]) == ("SELL", -100)
    assert t.loc["C", "action"] == "below min trade" and t.loc["C", "trade_shares"] == 0   # 1 share = 0.1% of capital
    assert plan["summary"]["n_trades"] == 2


def test_capital_can_come_from_holdings_plus_cash_and_missing_inputs_are_errors():
    plan = plan_rebalance(_targets([0.5, 0.5]), None, {"A": 100}, cash=5_000, today=TODAY)
    assert plan["summary"]["capital"] == 15_000                              # 100 shares * 100 + 5000 cash
    for args in ((None, None), (0, None)):
        try:
            plan_rebalance(_targets([0.5]), *args, today=TODAY)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_warnings_for_unknown_holdings_and_stale_prices():
    plan = plan_rebalance(_targets([0.5, 0.5], last_date="2026-11-10"), 10_000, {"ZZZ": 5}, today=TODAY)
    text = " ".join(plan["warnings"])
    assert "ZZZ" in text and "2026-11-10" in text


def test_read_latest_takes_the_newest_run_per_ticker_including_the_close():
    p = Path(tempfile.mkdtemp()) / "log.csv"
    p.write_text(",".join(LOG_COLUMNS) + "\n"
                 "A,2026-11-24,90,0.1,0.5,0.25,2026-11-25\n"
                 "A,2026-11-27,95,0.1,0.6,0.30,2026-11-28\n"
                 "B,2026-11-27,10,0.1,1.0,0.50,2026-11-28\n")
    df = read_latest(p).set_index("ticker")
    assert df.loc["A", "close"] == 95 and df.loc["A", "weight"] == 0.30 and df.loc["B", "close"] == 10


def test_cli_end_to_end_and_friendly_errors():
    d = Path(tempfile.mkdtemp())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["--capital", "1000", "--log", str(d / "none.csv")]) == 1
    assert "Cannot plan yet" in buf.getvalue()
    log = d / "log.csv"
    log.write_text(",".join(LOG_COLUMNS) + "\nA,2026-11-27,100,0.1,1.0,0.5,2026-11-28\nB,2026-11-27,50,0.1,1.0,0.5,2026-11-28\n")
    holdings = d / "h.csv"
    holdings.write_text("ticker,shares\nA,8\n")          # holds 8 of A (target 5) -> SELL 3; B -> BUY 10
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(["--capital", "1000", "--holdings", str(holdings), "--log", str(log)])
    out = buf.getvalue()
    assert code == 0 and "BUY" in out and "SELL" in out and "No orders are placed" in out
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["--log", str(log)]) == 1                               # neither capital nor holdings
    assert "Cannot plan" in buf.getvalue()


def test_cli_can_export_the_plan_as_csv():
    d = Path(tempfile.mkdtemp())
    log = d / "log.csv"
    log.write_text(",".join(LOG_COLUMNS) + "\n"
                   "A,2026-11-27,100,0.1,1.0,0.5,2026-11-28\n")
    output = d / "exports" / "rebalance.csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(["--capital", "1000", "--log", str(log), "--output", str(output)])
    assert code == 0 and output.exists()
    exported = pd.read_csv(output)
    assert "trade_shares" in exported.columns
