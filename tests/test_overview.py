"""The Backtest Overview table and the default / Advanced dashboard split."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.pipeline import run_pipeline
from visualisation.overview import COLUMNS, capital_allocation, per_asset_table

DASHBOARD = Path(__file__).parents[1] / "dashboard.py"
DEFAULT_TABS = ["Backtest Overview", "Paper tracking", "Scorecard"]
ADVANCED_TABS = [
    "Today's signals", "Portfolio research", "Predictive & risk", "Market data",
    "Validation & reports", "All metrics", "Ticker detail", "Trades & export",
    "Parameter sweep", "Strategy research & optimisation", "Market intelligence",
    "Forecasting lab", "Portfolio intelligence", "Research reports", "Monitoring",
]


def _prices(seed, start="2018-01-01", end="2023-12-29"):
    index = pd.bdate_range(start, end)
    close = 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0004, 0.011, len(index)))
    open_ = np.r_[100, close[:-1]]
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
        "close": close, "volume": 1e6,
    }, index=index)


def _backtest(seed, asset):
    return run_pipeline(_prices(seed), "2020-01-01", 100_000, 0.001, asset=asset)


@pytest.fixture(scope="module")
def out():
    return {"SPY": _backtest(1, "SPY"), "TCS.NS": _backtest(2, "TCS.NS")}


def test_columns_are_the_requested_ones():
    assert list(per_asset_table([], {}).columns) == [
        "Ticker", "Total Return", "Buy & Hold Return", "Sharpe Ratio", "Sortino Ratio",
        "Calmar Ratio", "Maximum Drawdown", "Buy & Hold Maximum Drawdown",
        "Annualized Volatility", "Win Rate", "Profit Factor", "Turnover",
        "Average Holding Period",
    ]


def test_values_are_the_canonical_ones_formatted_by_unit(out):
    row = per_asset_table(["SPY"], out).iloc[0]
    summary = out["SPY"]["summary"]
    canonical = summary["canonical_report"]["metrics"]
    assert row["Total Return"] == f"{summary['total_return']:.2%}"
    assert row["Sharpe Ratio"] == f"{canonical['sharpe_ratio']:.2f}"
    assert row["Sortino Ratio"] == f"{canonical['sortino_ratio']:.2f}"
    assert row["Calmar Ratio"] == f"{canonical['calmar_ratio']:.2f}"
    assert row["Annualized Volatility"] == f"{canonical['annualized_volatility']:.2%}"
    assert row["Turnover"] == f"{canonical['turnover']:,.2f}x"
    assert row["Average Holding Period"] == f"{canonical['average_holding_period']:.2f} days"


def test_every_selected_ticker_appears_once_in_order(out):
    table = per_asset_table(["TCS.NS", "MISSING", "SPY", "SPY"], out)
    assert list(table["Ticker"]) == ["TCS.NS", "MISSING", "SPY"]
    assert set(table.iloc[1][list(COLUMNS)]) == {"N/A"}


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_undefined_metrics_show_as_not_available_never_zero(value):
    out = {"A": {"summary": {key: value for key in COLUMNS.values()}}}
    assert set(per_asset_table(["A"], out).iloc[0][list(COLUMNS)]) == {"N/A"}


def test_a_backtest_that_never_trades_has_no_trade_metrics():
    flat = _prices(3)
    flat[["open", "high", "low", "close"]] = 100.0
    result = run_pipeline(flat, "2020-01-01", 100_000, 0.001, asset="FLAT")
    row = per_asset_table(["FLAT"], {"FLAT": result}).iloc[0]
    for column in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Win Rate", "Profit Factor",
                   "Average Holding Period"):
        assert row[column] == "N/A", column
    assert row["Turnover"] == "0.00x"          # a real zero stays a zero


def test_capital_allocation_reuses_backtest_exposure(out):
    allocation = capital_allocation(out)
    average = np.mean([o["summary"]["average_exposure"] for o in out.values()])
    latest = np.mean([abs(o["result"]["position"].iloc[-1]) for o in out.values()])
    assert allocation["average"] == pytest.approx({"invested": average, "cash": 1 - average})
    assert allocation["latest"] == pytest.approx({"invested": latest, "cash": 1 - latest})
    assert capital_allocation({})["average"] == {"invested": None, "cash": None}


# ------------------------------------------------------------------ the whole page
@pytest.fixture
def app(monkeypatch, tmp_path):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import data.fetch
    import database.db
    import live.signals_today
    import live.track
    import research.scorecard
    import visualisation.scorecard_tab

    def prices(ticker, *args, **kwargs):
        if ticker == "NODATA":
            return pd.DataFrame()
        return _prices(sum(map(ord, ticker)), "2008-01-01")

    monkeypatch.setattr(data.fetch, "download_prices", prices)
    monkeypatch.setattr(database.db, "create_tables", lambda: None)
    monkeypatch.setattr(database.db, "save_prices", lambda ticker, frame: None)
    monkeypatch.setattr(database.db, "load_prices", prices)
    monkeypatch.setattr(research.scorecard, "create_tables", lambda: None)
    monkeypatch.setattr(research.scorecard, "get_prices", prices)
    scorecard_globals = visualisation.scorecard_tab.run_scorecard.__globals__
    monkeypatch.setitem(scorecard_globals, "create_tables", lambda: None)
    monkeypatch.setitem(scorecard_globals, "get_prices", prices)
    monkeypatch.setattr(visualisation.scorecard_tab, "create_tables", lambda: None)
    monkeypatch.setattr(visualisation.scorecard_tab, "save_scorecard_run", lambda run: None)
    monkeypatch.setattr(visualisation.scorecard_tab, "load_scorecard_runs", pd.DataFrame)
    log = tmp_path / "signals_log.csv"
    monkeypatch.setattr(live.signals_today, "LOG", log)
    monkeypatch.setattr(live.track, "LOG", log)
    st.cache_data.clear()
    yield AppTest.from_file(str(DASHBOARD), default_timeout=120)
    st.cache_data.clear()


def _click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception, [e.value for e in app.exception]


def _table(app):
    return next(d.value for d in app.dataframe if "Buy & Hold Maximum Drawdown" in d.value)


def test_default_tabs_are_three_and_monitoring_is_in_the_advanced_dashboard(app):
    app.run()
    assert not app.exception
    advanced = next(e for e in app.expander if e.label == "Advanced Dashboard")
    assert [t.label for t in advanced.tabs] == ADVANCED_TABS
    assert [t.label for t in app.tabs] == DEFAULT_TABS + ADVANCED_TABS


def test_overview_lists_every_selected_ticker_including_failed_ones(app):
    app.run()
    next(m for m in app.multiselect if m.label == "Tickers").set_value(["SPY", "QQQ", "TLT"])
    next(t for t in app.sidebar.text_input if t.label.startswith("Extra tickers")).set_value("nodata")
    app.run()
    _click(app, "Run backtest")

    assert list(_table(app)["Ticker"]) == ["SPY", "QQQ", "TLT", "NODATA"]
    assert _table(app).set_index("Ticker").loc["NODATA"].eq("N/A").all()
    assert any("NODATA has no results" in c.value for c in app.caption)
    shown = {m.label: m.value for m in app.metric}
    invested, cash = (float(shown[k].rstrip("%")) for k in ("Invested", "Cash"))
    assert invested + cash == pytest.approx(100, abs=0.02)


def test_default_and_advanced_workflows_still_work_together(app):
    import live.signals_today

    app.run()
    next(m for m in app.multiselect if m.label == "Tickers").set_value(["SPY", "TLT"])
    app.run()
    _click(app, "Run backtest")
    # Monitoring and the advanced views are filled from the same run.
    assert any(m.value == "**Price, equity and drawdown**" for m in app.markdown)
    assert any(s.value == "Portfolio monitoring and risk alerts" for s in app.subheader)

    # Today's signals (advanced) writes the log that Paper tracking (default) reads.
    next(n for n in app.number_input if n.label == "Vol target (0 = off)").set_value(0.10)
    app.run()
    _click(app, "Compute today's signals")
    # The tracker needs sessions after the signal date, so date the fresh log earlier.
    log = live.signals_today.LOG
    logged = pd.read_csv(log)
    assert len(logged) > 0
    logged.assign(last_date="2023-01-03").to_csv(log, index=False)
    _click(app, "Update tracker")
    assert any(m.label == "Paper total return" for m in app.metric)

    _click(app, "Run scorecard")
    assert any(m.value == "**Comparison**" for m in app.markdown)

    # Results and settings survive the reruns caused by other sections.
    assert list(_table(app)["Ticker"]) == ["SPY", "TLT"]
    assert next(n for n in app.number_input if n.label == "Vol target (0 = off)").value == 0.10
