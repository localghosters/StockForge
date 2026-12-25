import pytest
from pathlib import Path


def test_collect_backtest_results_keeps_valid_assets_and_excludes_failures():
    pytest.importorskip("streamlit")
    import pandas as pd
    from dashboard import collect_backtest_results

    valid_frame = pd.DataFrame({"equity": [100.0, 101.0]})
    valid_frame.attrs["integrity"] = {"status": "verified"}
    valid = {"result": valid_frame}

    def runner(ticker):
        if ticker == "GOOD":
            return valid
        if ticker == "NONE":
            return None
        raise ValueError("equity reconciliation failed")

    out, failed = collect_backtest_results(["GOOD", "NONE", "BAD"], runner)
    assert set(out) == {"GOOD"}
    assert failed["NONE"] == "no data found"
    assert "equity reconciliation failed" in failed["BAD"]


def test_dashboard_app_starts_with_streamlit_apptest():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py")
    app.run(timeout=30)
    assert not app.exception
    assert any(widget.label == "Allocation method" for widget in app.selectbox)
    assert any(widget.label == "Asset groups (optional)" for widget in app.text_input)
    assert any(widget.label == "Maximum group weights (optional)" for widget in app.text_input)


def test_dashboard_profit_stop_simulation_runs(monkeypatch):
    pytest.importorskip("streamlit")
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    import data.fetch
    import database.db

    prices = pd.DataFrame(
        {
            "open": [100, 106, 108, 100, 98],
            "high": [100, 106, 108, 100, 98],
            "low": [100, 106, 108, 100, 98],
            "close": [100, 106, 108, 100, 98],
        },
        index=pd.bdate_range("2024-01-01", periods=5),
    )
    monkeypatch.setattr(database.db, "create_tables", lambda: None)
    monkeypatch.setattr(database.db, "save_prices", lambda ticker, data: None)
    monkeypatch.setattr(database.db, "load_prices", lambda ticker: prices)
    monkeypatch.setattr(data.fetch, "download_prices", lambda ticker, start, end: prices)

    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py")
    app.run(timeout=30)
    next(button for button in app.button if button.label == "Simulate trailing stop").click().run(
        timeout=30
    )

    assert not app.exception
    assert any(metric.label == "Simulated stop strategy total return" for metric in app.metric)
