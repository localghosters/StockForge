"""Intraday backtests, annualization and optional FOSS cross-checks (synthetic data)."""

import sys

import numpy as np
import pandas as pd
import pytest

from backtesting.intraday import backtest_candles
from data.timeframes import resample_session
from portfolio.annualization import annualization, periods_per_year
from portfolio.metrics import sharpe_ratio
from research import candles_cli, crosscheck


def candles(days=40):
    index = pd.DatetimeIndex([t for d in pd.bdate_range("2024-01-02", periods=days)
                              for t in pd.date_range(d + pd.Timedelta(hours=14.5), periods=7,
                                                     freq="1h")], tz="UTC")
    close = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0.001, 0.004, len(index)))
    return pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                         "close": close, "volume": 1e7}, index=index)


def test_annualization_scales_and_resets():
    returns = pd.Series([0.01, -0.005, 0.007])
    daily = sharpe_ratio(returns)
    with annualization(1764):
        assert sharpe_ratio(returns) == pytest.approx(daily * 7 ** 0.5)
    assert periods_per_year() == 252


def test_intraday_backtest_has_no_look_ahead():
    data = candles()
    full = backtest_candles(data, "1h", "SPY")[0]
    cut = backtest_candles(data.iloc[:200], "1h", "SPY")[0]
    assert full["position"].max() > 0
    pd.testing.assert_series_equal(cut["equity"], full["equity"].iloc[:len(cut)])


def test_short_history_and_bad_timeframe_are_refused():
    with pytest.raises(ValueError, match="complete candles"):
        backtest_candles(candles(2), "1h", "SPY")
    with pytest.raises(ValueError, match="timeframe"):
        backtest_candles(candles(), "5m", "SPY")


def test_wholly_missing_candle_is_counted():
    index = pd.date_range("2024-06-03 09:30", periods=26, freq="15min", tz="America/New_York")
    data = pd.DataFrame(1.0, index=index, columns=["open", "high", "low", "close", "volume"])
    frame, dropped = resample_session(data.drop(index[4:8]), "1h", now="2030-01-01T00:00Z")
    assert (len(frame), dropped) == (6, 1)


def test_empyrical_agrees():
    pytest.importorskip("empyrical")
    equity = candles()["close"]
    assert crosscheck.check_metrics(equity)["difference"].abs().max() < 1e-8


def test_pypfopt_agrees_on_minimum_variance():
    pytest.importorskip("pypfopt")
    returns = pd.DataFrame(np.random.default_rng(2).normal(0, [0.01, 0.012, 0.02], (300, 3)),
                           columns=list("abc"))
    assert crosscheck.check_min_variance(returns)["difference"].abs().max() < 1e-4


@pytest.mark.parametrize("module,call", [
    ("empyrical", lambda: crosscheck.check_metrics(pd.Series([1.0, 2.0, 1.5]))),
    ("pypfopt", lambda: crosscheck.check_min_variance(pd.DataFrame())),
])
def test_missing_optional_library_is_explained(monkeypatch, module, call):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(crosscheck.OptionalDependencyError, match="requirements-optional"):
        call()


def test_cli_runs_on_a_csv(tmp_path, capsys):
    path = tmp_path / "bars.csv"
    candles().rename_axis("timestamp").to_csv(path)
    candles_cli.main(["SPY", "--csv", str(path)])
    assert "Exposure-matched" in capsys.readouterr().out


def test_dashboard_candle_backtest(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from data import credentials
    from data.providers import ProviderResponse
    from visualisation import alpaca_section

    class Fake:
        def __init__(self, feed):
            pass

        def fetch_bars(self, symbol, timeframe, start):
            return ProviderResponse(symbol, candles(), "alpaca", "t", "s", None, "all",
                                    {"feed": "iex", "timeframe": "1h", "dropped_candles": 1,
                                     "rows": 280, "first": "a", "last": "b"})

    monkeypatch.setattr(credentials, "load", lambda: ("k", "s", "local file"))
    monkeypatch.setattr(alpaca_section, "AlpacaProvider", Fake)
    app = AppTest.from_string(
        "from visualisation.alpaca_section import render_alpaca\nrender_alpaca()",
        default_timeout=60).run()
    app.selectbox(key="data_provider").select("Alpaca").run()
    app.selectbox(key="alpaca_timeframe").select("1h")
    app.toggle(key="candle_backtest").set_value(True).run()
    app.button(key="alpaca_load").click().run()
    assert not app.exception and "Backtest not run" in app.error[0].value
    app.toggle(key="candle_gaps").set_value(True)
    app.button(key="alpaca_load").click().run()
    assert not app.exception and len(app.dataframe) == 1
