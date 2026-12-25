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
    assert "momentum" in output.getvalue()
    assert "--rebalance" in output.getvalue()
    assert "--cash-reserve" in output.getvalue()
    assert "--asset-group" in output.getvalue()
    assert "--group-limit" in output.getvalue()
    assert "--risk-budget" in output.getvalue()
    assert "--benchmark-alignment" in output.getvalue()


def test_portfolio_group_assignment_parser_is_strict_and_reusable():
    assert portfolio_cli.parse_mapping_assignments(
        "SPY=Equities, IEF=Rates", name="asset groups"
    ) == {"SPY": "Equities", "IEF": "Rates"}
    assert portfolio_cli.parse_mapping_assignments(
        ["Equities=0.6", "Rates=0.5"],
        name="group limits",
        value_parser=float,
    ) == {"Equities": 0.6, "Rates": 0.5}
    assert portfolio_cli.parse_mapping_assignments(
        "SPY=0.6, IEF=0.4", name="risk budgets", value_parser=float
    ) == {"SPY": 0.6, "IEF": 0.4}
    for assignments in ("SPY", "SPY=", "SPY=Equities, SPY=Rates"):
        with pytest.raises(ValueError):
            portfolio_cli.parse_mapping_assignments(assignments, name="asset groups")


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
            "AAA", "BBB", "--method", "momentum",
            "--asset-group", "AAA=Growth", "--asset-group", "BBB=Growth",
            "--group-limit", "Growth=0.8",
            "--lookback", "60", "--min-observations", "30",
            "--start", index[100].date().isoformat(), "--output", str(output_path),
            "--no-drawdown-control",
        ])
    assert code == 0
    assert "Performance comparison" in captured.getvalue()
    assert output_path.exists()
    daily = pd.read_csv(output_path)
    assert {"portfolio_equity", "equal_weight_equity", "buy_hold_equity"}.issubset(daily.columns)


def test_portfolio_cli_executes_custom_risk_budget_method(monkeypatch):
    index = pd.bdate_range("2020-01-02", periods=180)
    rng = np.random.default_rng(16)
    prices = {}
    for ticker, volatility in (("AAA", 0.008), ("BBB", 0.02)):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0002, volatility, len(index))))
        prices[ticker] = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 10000,
            },
            index=index,
        )
    monkeypatch.setattr(portfolio_cli, "create_tables", lambda: None)
    monkeypatch.setattr(portfolio_cli, "_get_prices", lambda ticker: prices[ticker])
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        code = portfolio_cli.main([
            "AAA", "BBB",
            "--method", "risk_budget",
            "--risk-budget", "AAA=0.7",
            "--risk-budget", "BBB=0.3",
            "--lookback", "50",
            "--min-observations", "25",
            "--start", index[80].date().isoformat(),
            "--no-drawdown-control",
        ])
    assert code == 0
    assert "Portfolio method: risk_budget" in captured.getvalue()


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


def test_price_research_integrates_grouped_momentum_and_benchmark_risk():
    index = pd.bdate_range("2022-01-03", periods=180)
    rng = np.random.default_rng(92)
    prices = {}
    for ticker, drift in (("AAA", 0.0005), ("BBB", 0.0001)):
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.009, len(index))))
        prices[ticker] = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
            },
            index=index,
        )
    benchmark_close = 100 * np.exp(
        np.cumsum(rng.normal(0.0002, 0.008, len(index)))
    )
    benchmark = pd.DataFrame(
        {
            "open": benchmark_close,
            "high": benchmark_close * 1.01,
            "low": benchmark_close * 0.99,
            "close": benchmark_close,
        },
        index=index,
    )

    result = portfolio_cli.evaluate_portfolio_prices(
        prices,
        method="momentum",
        lookback=40,
        min_observations=25,
        rebalance="monthly",
        start=index[75],
        asset_groups={"AAA": "growth", "BBB": "growth"},
        group_limits={"growth": 0.8},
        benchmark_prices=benchmark,
    )

    assert result["assumptions"]["group_limits"] == {"growth": 0.8}
    assert result["risk"]["benchmark_observations"] > 2
    assert result["risk"]["historical_tail_risk"]["method"] == "historical"
    assert result["risk"]["parametric_tail_risk"]["method"] == "normal_parametric"
    assert result["rolling_risk"]["annualized_volatility"].notna().any()
    assert result["daily"]["portfolio_equity"].notna().all()
    assert result["assumptions"]["benchmark_alignment"] == "strict"


def test_portfolio_benchmark_intersection_is_explicit_and_reports_coverage():
    index = pd.bdate_range("2022-01-03", periods=180)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(31).normal(0.0002, 0.008, len(index))))
    prices = {
        "AAA": pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close},
            index=index,
        )
    }
    benchmark = prices["AAA"].drop(index[120])
    with pytest.raises(ValueError, match="benchmark missing"):
        portfolio_cli.evaluate_portfolio_prices(
            prices,
            lookback=30,
            min_observations=20,
            start=index[60],
            benchmark_prices=benchmark,
        )

    result = portfolio_cli.evaluate_portfolio_prices(
        prices,
        lookback=30,
        min_observations=20,
        start=index[60],
        benchmark_prices=benchmark,
        benchmark_alignment="intersection",
    )
    alignment = result["risk"]["benchmark_alignment"]
    assert alignment["alignment_mode"] == "intersection"
    assert alignment["portfolio_coverage_pct"] < 100
    assert result["canonical_report"]["benchmark"]["alignment"]["alignment_mode"] == "intersection"


def test_portfolio_rejects_unknown_benchmark_alignment_without_benchmark_data():
    index = pd.bdate_range("2022-01-03", periods=80)
    close = np.linspace(100, 120, len(index))
    prices = {
        "AAA": pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close},
            index=index,
        )
    }
    with pytest.raises(ValueError, match="benchmark_alignment"):
        portfolio_cli.evaluate_portfolio_prices(
            prices,
            lookback=20,
            min_observations=10,
            benchmark_alignment="partial",
        )
