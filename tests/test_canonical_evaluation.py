import json

import numpy as np
import pandas as pd
import pytest

from backtesting.execution import ExecutionCostModel, LiquidityConstraints
from data.costs import CostComponent, MarketCostSchedule
from data.evaluation import benchmark_definition
from portfolio.diagnostics import trade_log
from research.canonical_evaluation_examples import generate_example_reports
from research.canonical_evaluation import (
    EvaluationConfig,
    evaluate_portfolio,
    evaluate_strategy,
    evaluate_walk_forward,
    write_evaluation_report,
)
from research.validation import WalkForwardStrategyConfig


def _prices():
    index = pd.bdate_range("2024-01-02", periods=6)
    return pd.DataFrame(
        {
            "open": [100, 100, 105, 110, 100, 100],
            "high": [101, 102, 111, 111, 101, 101],
            "low": [99, 99, 104, 99, 99, 99],
            "close": [100, 100, 110, 110, 100, 101],
            "volume": [10000] * 6,
        },
        index=index,
    )


def test_next_open_and_next_close_execute_only_after_the_signal_bar():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index)
    realistic = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        config=EvaluationConfig("United States", "USD"),
    )
    result = realistic["result"]
    assert result["position"].tolist()[:5] == [0, 1, 1, 1, 0]
    assert result["strategy_return"].iloc[1] == pytest.approx(0.0)
    assert result["strategy_return"].iloc[2] == pytest.approx(0.10)
    assert realistic["report"]["assumptions"]["fill_label"] == "next_available_open"
    assert realistic["report"]["integrity"]["status"] == "verified"
    assert realistic["report"]["integrity"]["checks"]["equity_reconciliation"] == "passed"

    next_close = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        config=EvaluationConfig("United States", "USD", fill="close"),
    )
    close_result = next_close["result"]
    assert next_close["report"]["assumptions"]["fill_label"] == "next_available_close"
    assert "Close-fill evaluation is optimistic." not in next_close["report"]["warnings"]
    assert close_result["position"].tolist()[:5] == [0, 1, 1, 1, 0]
    assert close_result["strategy_return"].iloc[1] == pytest.approx(0.0)
    assert close_result["strategy_return"].iloc[2] == pytest.approx(0.10)
    assert close_result["strategy_return"].iloc[4] == pytest.approx(100 / 110 - 1)


def test_failed_cost_reconciliation_is_preserved_in_canonical_report(monkeypatch):
    import backtesting.engine as engine

    original_reconcile = engine.reconcile_backtest_accounting

    def tampered_reconcile(result, **kwargs):
        first_trade = result.index[result["trade"].gt(0)][0]
        audit = dict(result.at[first_trade, "execution_audit"])
        audit["execution_cost"] += 123.0
        result.at[first_trade, "execution_audit"] = audit
        return original_reconcile(result, **kwargs)

    monkeypatch.setattr(engine, "reconcile_backtest_accounting", tampered_reconcile)
    prices = _prices()
    evaluation = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=pd.Series([1.0] * len(prices), index=prices.index),
        config=EvaluationConfig("United States", "USD"),
        costs=ExecutionCostModel(commission_percent=0.01),
    )

    integrity = evaluation["report"]["integrity"]
    assert integrity["checks"]["cost_reconciliation"] == "failed"
    assert integrity["status"] == "failed"
    assert evaluation["result"].attrs["integrity"]["status"] == "failed"


def test_effective_dated_market_fees_and_category_breakdown():
    schedule = MarketCostSchedule(
        market="India",
        currency="INR",
        source="offline test assumptions",
        components=(
            CostComponent("brokerage", "brokerage", 0.001, effective_from="2024-01-01"),
            CostComponent("exchange", "exchange", 0.0001, effective_from="2024-01-01"),
            CostComponent(
                "gst", "tax", 0.18, basis="brokerage_and_exchange",
                effective_from="2024-01-01",
            ),
            CostComponent(
                "stamp_duty", "tax", 0.00015, applies_to="buy",
                effective_from="2024-01-01",
            ),
            CostComponent(
                "stt", "tax", 0.00025, applies_to="sell",
                effective_from="2024-01-01",
            ),
            CostComponent(
                "brokerage", "brokerage", 0.002, effective_from="2025-01-01",
            ),
        ),
    )
    buy = schedule.execution_model("2024-06-01", "buy")
    sell = schedule.execution_model("2024-06-01", "sell")
    later = schedule.execution_model("2025-06-01", "buy")
    assert buy.commission_percent == pytest.approx(0.001 + 0.0001 + 0.18 * 0.0011 + 0.00015)
    assert sell.commission_percent == pytest.approx(0.001 + 0.0001 + 0.18 * 0.0011 + 0.00025)
    assert later.commission_percent > buy.commission_percent

    prices = _prices()
    report = evaluate_strategy(
        prices,
        market="India",
        asset="RELIANCE.NS",
        signal=pd.Series([1, 1, 1, 0, 0, 0], index=prices.index),
        config=EvaluationConfig("India", "INR", fee_rate=0.0),
        costs=schedule,
    )["report"]
    assert report["assumptions"]["transaction_cost_classification"] == "simulated_estimate"
    assert report["assumptions"]["cost_schedule_source"] == "offline test assumptions"
    assert report["cost_breakdown"]["brokerage"] > 0
    assert report["cost_breakdown"]["stamp_duty"] > 0
    assert report["cost_breakdown"]["stt"] > 0


def test_us_cost_profile_applies_execution_assumptions_and_rejects_india_schedule():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index)
    us_schedule = MarketCostSchedule(
        market="United States",
        currency="USD",
        source="offline US assumptions",
        spread_bps=8,
        slippage_bps=4,
        components=(
            CostComponent("commission", "brokerage", 0.0005),
            CostComponent("regulatory", "regulatory", 0.00002),
        ),
    )
    result = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        costs=us_schedule,
    )
    assert result["report"]["currency"] == "USD"
    assert result["report"]["assumptions"]["cost_schedule_source"] == "offline US assumptions"
    assert result["report"]["cost_breakdown"]["commission"] > 0
    with pytest.raises(ValueError, match="market/currency"):
        evaluate_strategy(
            prices,
            market="US",
            asset="AAPL",
            signal=signal,
            costs=MarketCostSchedule("India", "INR"),
        )


def test_benchmark_requires_matched_observations_and_reports_relative_return():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index)
    evaluation = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        config=EvaluationConfig("United States", "USD"),
        benchmark_prices=prices,
        benchmark_name="S&P 500 fixture",
    )
    assert evaluation["report"]["benchmark"]["start"] == prices.index[0].isoformat()
    assert evaluation["report"]["benchmark"]["end"] == prices.index[-1].isoformat()
    assert evaluation["report"]["metrics"]["benchmark_relative_performance"] is not None
    with pytest.raises(ValueError, match="matched-period"):
        evaluate_strategy(
            prices,
            market="US",
            asset="AAPL",
            signal=signal,
            benchmark_prices=prices.iloc[:-1],
        )


def test_benchmark_intersection_mode_reports_partial_coverage_and_period():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index)
    benchmark = prices.drop(index=prices.index[[2, 4]])
    result = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        benchmark_prices=benchmark,
        benchmark_alignment="intersection",
    )
    alignment = result["report"]["benchmark"]["alignment"]

    assert alignment["alignment_mode"] == "intersection"
    assert alignment["portfolio_observation_count"] == len(prices) - 1
    assert alignment["matched_date_count"] < alignment["portfolio_observation_count"]
    assert alignment["portfolio_coverage_pct"] < 100
    assert alignment["covers_full_portfolio_period"] is False
    assert result["report"]["benchmark"]["portfolio_comparison_metrics"] is not None
    assert any("intersection" in warning for warning in result["report"]["warnings"])
    assert result["unified_report"]["schema_version"] == 1


def test_benchmark_intersection_rejects_empty_or_invalid_coverage():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index)
    with pytest.raises(ValueError, match="at least two common price observations"):
        evaluate_strategy(
            prices,
            market="US",
            asset="AAPL",
            signal=signal,
            benchmark_prices=prices.iloc[[0]],
            benchmark_alignment="intersection",
        )
    with pytest.raises(ValueError, match="benchmark_alignment"):
        evaluate_strategy(
            prices,
            market="US",
            asset="AAPL",
            signal=signal,
            benchmark_alignment="forward_fill",
        )


def test_portfolio_evaluation_intersection_scopes_relative_metrics_to_coverage():
    prices = _prices()
    benchmark = prices.drop(index=prices.index[[2]])
    targets = pd.DataFrame(
        {"AAPL": [1.0] * len(prices)},
        index=prices.index,
    )
    result = evaluate_portfolio(
        {"AAPL": prices},
        targets,
        market="United States",
        benchmark_prices=benchmark,
        benchmark_alignment="intersection",
    )

    alignment = result["report"]["benchmark"]["alignment"]
    assert alignment["alignment_mode"] == "intersection"
    assert alignment["matched_date_count"] < alignment["portfolio_observation_count"]
    assert result["report"]["benchmark"]["portfolio_comparison_metrics"] is not None
    assert result["unified_report"]["report_schema"] == "stockforge.research-report"


def test_metrics_are_explicit_when_undefined_and_report_is_reproducible(tmp_path):
    prices = _prices()
    signal = pd.Series(0.0, index=prices.index)
    first = evaluate_strategy(
        prices, market="US", asset="AAPL", signal=signal,
        config=EvaluationConfig("United States", "USD"),
    )
    second = evaluate_strategy(
        prices, market="US", asset="AAPL", signal=signal,
        config=EvaluationConfig("United States", "USD"),
    )
    report = first["report"]
    assert report["evaluation_id"] == second["report"]["evaluation_id"]
    assert len(report["dataset_fingerprint"]) == 64
    assert len(report["signal_fingerprint"]) == 64
    assert report["metrics"]["sharpe_ratio"] is None
    assert report["metrics"]["profit_factor"] is None
    assert "sharpe_ratio" in report["metrics"]["undefined_metrics"]
    path = write_evaluation_report(tmp_path / "report.json", report)
    assert json.loads(path.read_text()) == report


def test_zero_cost_negative_return_metrics_reconcile_with_equity_and_benchmark():
    prices = _prices().copy()
    prices.loc[:, "open"] = [100, 100, 95, 90, 85, 80]
    prices.loc[:, "high"] = prices["open"] + 1
    prices.loc[:, "low"] = prices["open"] - 1
    prices.loc[:, "close"] = prices["open"]
    evaluation = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=pd.Series(1.0, index=prices.index),
        config=EvaluationConfig("United States", "USD", fee_rate=0.0),
    )
    result = evaluation["result"]
    metrics = evaluation["report"]["metrics"]
    assert metrics["transaction_costs"] == 0.0
    assert metrics["borrow_costs"] == 0.0
    assert metrics["total_return"] < 0
    assert metrics["total_return"] == pytest.approx(
        result["equity"].iloc[-1] / result["equity"].iloc[0] - 1
    )
    assert metrics["maximum_drawdown"] == pytest.approx(
        (result["equity"] / result["equity"].cummax() - 1).min()
    )
    assert result["buy_hold"].iloc[-1] < result["buy_hold"].iloc[0]


def test_risk_cost_and_turnover_metrics_match_independent_recomputations():
    prices = _prices().reindex(pd.bdate_range("2024-01-02", periods=7)).copy()
    prices["open"] = [100, 100, 110, 100, 105, 90, 120]
    prices["high"] = prices["open"] + 1
    prices["low"] = prices["open"] - 1
    prices["close"] = prices["open"]
    prices["volume"] = 10000
    signal = pd.Series([1, 1, -1, -1, 0, 1, 1], index=prices.index)
    capital, fee_rate, borrow_rate = 10000.0, 0.001, 0.02
    evaluation = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        config=EvaluationConfig(
            "United States", "USD", initial_capital=capital, fee_rate=fee_rate,
            borrow_rate=borrow_rate, allow_short=True,
        ),
    )
    result = evaluation["result"]
    metrics = evaluation["report"]["metrics"]
    returns = result["strategy_return"].iloc[1:].fillna(0.0)
    wealth = (1 + returns).cumprod()
    std = returns.std(ddof=1)
    downside = np.minimum(returns.to_numpy(), 0.0)
    previous_equity = result["equity"].shift(1).fillna(capital)
    short_exposure = (-result["position"]).clip(lower=0)
    episodes = trade_log(result.assign(regime="TEST"))
    closed_episodes = episodes[~episodes["is_open"]]
    gross_wins = closed_episodes.loc[closed_episodes["return"] > 0, "return"].sum()
    gross_losses = -closed_episodes.loc[closed_episodes["return"] < 0, "return"].sum()

    assert metrics["cagr"] == pytest.approx(wealth.iloc[-1] ** (252 / len(returns)) - 1)
    assert metrics["annualized_volatility"] == pytest.approx(std * np.sqrt(252))
    assert metrics["sharpe_ratio"] == pytest.approx(returns.mean() / std * np.sqrt(252))
    assert metrics["sortino_ratio"] == pytest.approx(
        returns.mean() * np.sqrt(252) / np.sqrt(np.mean(downside ** 2))
    )
    assert metrics["maximum_drawdown"] == pytest.approx(
        (result["equity"] / result["equity"].cummax() - 1).min()
    )
    assert metrics["profit_factor"] == pytest.approx(gross_wins / gross_losses)
    assert metrics["turnover"] == pytest.approx(result["position"].diff().abs().fillna(
        result["position"].abs()
    ).sum())
    assert metrics["transaction_costs"] == pytest.approx(
        result["transaction_cost"].sum()
    )
    assert metrics["borrow_costs"] == pytest.approx(
        (short_exposure * borrow_rate / 252 * previous_equity).sum()
    )
    assert metrics["gross_total_return"] == pytest.approx(
        result["gross_equity"].iloc[-1] / capital - 1
    )
    assert metrics["net_total_return"] == pytest.approx(
        result["equity"].iloc[-1] / capital - 1
    )
    assert metrics["completed_trade_count"] == int((~episodes["is_open"]).sum())
    assert metrics["open_trade_count"] == int(episodes["is_open"].sum())


def test_portfolio_and_single_asset_strategy_share_execution_results():
    prices = _prices()
    signal = pd.Series([1, 1, 1, 0, 0, 0], index=prices.index, name="signal")
    strategy = evaluate_strategy(
        prices,
        market="US",
        asset="AAPL",
        signal=signal,
        config=EvaluationConfig("United States", "USD"),
    )
    targets = pd.DataFrame({"AAPL": signal.shift(1).fillna(0)}, index=prices.index)
    portfolio = evaluate_portfolio(
        {"AAPL": prices},
        targets,
        market="US",
    )
    pd.testing.assert_series_equal(
        strategy["result"]["strategy_return"].fillna(0).rename("portfolio_return"),
        portfolio["daily"]["portfolio_return"],
        check_exact=False,
        check_freq=False,
        atol=1e-10,
        rtol=1e-10,
    )
    for metric in ("total_return", "cagr", "annualized_volatility", "sharpe_ratio"):
        assert portfolio["report"]["metrics"][metric] == pytest.approx(
            strategy["report"]["metrics"][metric]
        )


def test_portfolio_next_close_targets_are_delayed_until_the_next_close():
    index = pd.bdate_range("2024-01-02", periods=3)
    prices = pd.DataFrame({
        "open": [100.0, 110.0, 121.0],
        "close": [100.0, 110.0, 121.0],
    }, index=index)
    targets = pd.DataFrame({"AAPL": [1.0, 1.0, 1.0]}, index=index)

    portfolio = evaluate_portfolio(
        {"AAPL": prices},
        targets,
        market="US",
        fill="close",
    )

    assert portfolio["weights"]["AAPL"].tolist() == pytest.approx([0.0, 1.0, 1.0])
    assert portfolio["daily"]["portfolio_return"].tolist() == pytest.approx(
        [0.0, 0.0, 0.1]
    )
    assert portfolio["report"]["assumptions"]["fill_label"] == "next_available_close"


def test_portfolio_liquidity_limits_and_currency_isolation():
    prices = _prices()
    targets = pd.DataFrame({"AAPL": [1.0] * len(prices)}, index=prices.index)
    limited = evaluate_portfolio(
        {"AAPL": prices},
        targets,
        market="US",
        liquidity=LiquidityConstraints(max_participation=0.0001),
    )
    assert limited["daily"]["gross_exposure"].max() < 1.0
    with pytest.raises(ValueError, match="market boundary"):
        evaluate_portfolio(
            {"AAPL": prices, "RELIANCE.NS": prices},
            pd.DataFrame(
                {"AAPL": 0.5, "RELIANCE.NS": 0.5}, index=prices.index
            ),
            market="US",
        )


def test_walk_forward_uses_prior_validation_and_retains_causal_warmup():
    index = pd.bdate_range("2020-01-02", periods=80)
    close = 100 + np.cumsum(np.sin(np.arange(80) / 3) + 0.1)
    prices = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1000,
        },
        index=index,
    )
    config = WalkForwardStrategyConfig(
        train_size=30, validation_size=20, test_size=10, step_size=10
    )
    parameters = [
        {"short_window": 2, "long_window": 5},
        {"short_window": 3, "long_window": 8},
    ]
    first = evaluate_walk_forward(
        prices,
        market="US",
        strategy="sma_crossover",
        parameter_grid=parameters,
        walk_forward_config=config,
        asset="AAPL",
        selection_metric="total_return",
    )
    altered = prices.copy()
    altered.loc[first["folds"][0]["testing"]["start"]:, ["open", "high", "low", "close"]] *= 3
    second = evaluate_walk_forward(
        altered,
        market="US",
        strategy="sma_crossover",
        parameter_grid=parameters,
        walk_forward_config=config,
        asset="AAPL",
        selection_metric="total_return",
    )
    assert first["folds"][0]["parameters"] == second["folds"][0]["parameters"]
    fold = first["folds"][0]
    assert fold["training"]["end"] < fold["validation"]["start"]
    assert fold["validation"]["end"] < fold["testing"]["start"]


def test_benchmark_registry_includes_markets_and_marks_unavailable_sources():
    assert benchmark_definition("India", "nifty50").symbol == "^NSEI"
    assert benchmark_definition("India", "nifty500_tri").symbol is None
    assert benchmark_definition("US", "sp500").symbol == "^GSPC"
    assert benchmark_definition("US", "russell3000").symbol is None


def test_cost_inputs_reject_non_finite_values_and_invalid_annualization():
    with pytest.raises(ValueError, match="finite"):
        CostComponent("bad", "tax", float("nan"))
    with pytest.raises(ValueError, match="finite"):
        MarketCostSchedule("India", "INR", spread_bps=float("inf"))
    with pytest.raises(ValueError, match="positive integer"):
        EvaluationConfig("India", "INR", periods_per_year=252.5)
    with pytest.raises(ValueError, match="market/currency"):
        evaluate_strategy(
            _prices(),
            market="India",
            asset="RELIANCE.NS",
            signal=pd.Series(0.0, index=_prices().index),
            config=EvaluationConfig("India", "USD"),
        )


def test_offline_market_examples_are_deterministic(tmp_path):
    first = generate_example_reports(tmp_path / "first")
    second = generate_example_reports(tmp_path / "second")
    assert [path.read_text() for path in first] == [path.read_text() for path in second]
    for path in first:
        report = json.loads(path.read_text())
        assert report["data_classification"].startswith("synthetic")
        assert report["market"] in {"India", "United States"}
        assert len(report["dataset_fingerprint"]) == 64
