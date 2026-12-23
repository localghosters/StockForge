import secretshield

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import research.portfolio as portfolio_cli
import stockforge


def test_stockforge_dispatches_portfolio_help():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = stockforge.main(["portfolio", "--help"])
    assert code == 0
    assert "--method" in output.getvalue()
    assert "--rebalance" in output.getvalue()
    assert "--cash-reserve" in output.getvalue()


def test_portfolio_command_runs_without_network_and_exports_daily_series(monkeypatch, tmp_path):
    index = pd.bdate_range("2018-01-02", periods=320)
    rng = np.random.default_rng(7)
    prices = {}
    for ticker in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(index))))
        prices[ticker] = pd.DataFrame({
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 10000,
        }, index=index)
    monkeypatch.setattr(portfolio_cli, "create_tables", lambda: None)
    monkeypatch.setattr(portfolio_cli, "_get_prices", lambda ticker: prices[ticker])
    output_path = tmp_path / "portfolio.csv"
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        code = portfolio_cli.main([
            "AAA", "BBB", "--lookback", "60", "--min-observations", "30",
            "--start", index[100].date().isoformat(), "--output", str(output_path),
        ])
    assert code == 0
    assert "Performance comparison" in captured.getvalue()
    assert output_path.exists()
    daily = pd.read_csv(output_path)
    assert {"portfolio_equity", "equal_weight_equity", "buy_hold_equity"}.issubset(daily.columns)


def test_price_alignment_marks_closed_market_with_prior_close_and_rejects_long_gaps():
    index = pd.bdate_range("2024-01-02", periods=30)
    all_dates = pd.DataFrame({"close": np.arange(100.0, 130.0)}, index=index)
    closed_market = all_dates.drop(index[10])
    returns = portfolio_cli.prices_to_returns({"AAA": all_dates, "BBB": closed_market})
    assert returns.loc[index[10], "BBB"] == 0.0
    assert returns.loc[index[11], "BBB"] == (
        all_dates.loc[index[11], "close"] / all_dates.loc[index[9], "close"] - 1
    )

    sparse = pd.DataFrame({"close": [100.0, 101.0]}, index=[index[0], index[-1]])
    with pytest.raises(ValueError, match="gap longer than 10"):
        portfolio_cli.prices_to_returns({"SPARSE": sparse})
    stale = all_dates.iloc[:5]
    with pytest.raises(ValueError, match="stale for more than 10"):
        portfolio_cli.prices_to_returns({"AAA": all_dates, "STALE": stale})
