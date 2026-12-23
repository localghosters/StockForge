import json

import numpy as np
import pandas as pd
import pytest

from research.validation import (
    WalkForwardStrategyConfig,
    block_bootstrap,
    bootstrap_drawdown_distribution,
    bootstrap_sharpe_ci,
    cost_sensitivity,
    deflated_sharpe_ratio,
    export_research_report,
    make_research_report,
    paired_strategy_comparison,
    parameter_sensitivity,
    render_research_report_markdown,
    slippage_sensitivity,
    walk_forward_strategy_splits,
    walk_forward_strategy_validation,
)


def test_walk_forward_splits_are_chronological_expanding_and_embargoed():
    index = pd.date_range("2024-01-01", periods=25)
    config = WalkForwardStrategyConfig(
        train_size=8,
        validation_size=3,
        test_size=4,
        step_size=4,
        expanding=True,
        embargo=2,
    )
    folds = list(walk_forward_strategy_splits(index, config))
    assert len(folds) >= 2
    train, validation, test = folds[0]
    assert len(train) == 8
    assert len(validation) == 3
    assert len(test) == 4
    assert train[-1] < validation[0]
    assert validation[-1] < test[0]
    rolling = WalkForwardStrategyConfig(
        train_size=8,
        test_size=4,
        step_size=4,
        expanding=False,
    )
    first, _, _ = list(walk_forward_strategy_splits(index, rolling))[0]
    second, _, _ = list(walk_forward_strategy_splits(index, rolling))[1]
    assert first[0] == index[0]
    assert second[0] == index[4]


def test_strategy_validation_selects_only_on_validation_and_reports_test():
    index = pd.date_range("2024-01-01", periods=30)
    config = WalkForwardStrategyConfig(
        train_size=12,
        validation_size=6,
        test_size=6,
        step_size=6,
    )

    def validate(period, params):
        return {"sharpe": float(params["speed"]), "observations": len(period)}

    def test(period, params):
        assert params["speed"] in {1.0, 2.0}
        return {"sharpe": 0.25, "return": 0.03, "observations": len(period)}

    def benchmark(period):
        return {"sharpe": 0.10, "return": 0.01}

    result = walk_forward_strategy_validation(
        index,
        config,
        [{"speed": 1.0}, {"speed": 2.0}],
        validate,
        test,
        benchmark,
    )
    assert result["folds"]
    assert all(fold["parameters"]["speed"] == 2.0 for fold in result["folds"])
    assert all(fold["testing"]["observations"] == 6 for fold in result["folds"])
    assert result["aggregate"]["sharpe"] == pytest.approx(0.25)


def test_block_bootstrap_is_deterministic_and_preserves_length():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    first = block_bootstrap(values, block_size=2, n_samples=10, seed=7)
    second = block_bootstrap(values, block_size=2, n_samples=10, seed=7)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (10, 4)
    assert set(first.ravel()) <= set(values)


def test_statistical_results_have_independent_hand_calculations():
    returns = pd.Series([0.10, -0.20, 0.10])
    sharpe = bootstrap_sharpe_ci(
        returns,
        block_size=1,
        n_samples=200,
        seed=3,
        periods_per_year=1,
    )
    mean = float(returns.mean())
    std = float(returns.std(ddof=1))
    assert sharpe["observed"] == pytest.approx(mean / std)
    assert sharpe["method"] == "circular-moving-block-bootstrap"

    drawdown = bootstrap_drawdown_distribution(
        returns,
        block_size=1,
        n_samples=200,
        seed=3,
    )
    assert drawdown["observed"] == pytest.approx(-0.2)
    assert drawdown["method"] == "circular-moving-block-bootstrap"

    paired = paired_strategy_comparison(
        [1.0, 2.0, 3.0],
        [0.0, 1.0, 1.0],
        block_size=1,
        n_samples=200,
        seed=3,
    )
    assert paired["observed_mean_difference"] == pytest.approx(1 + 1 / 3)
    assert paired["method"] == "circular-moving-block-bootstrap"


def test_deflated_sharpe_and_sensitivity_surfaces_are_valid():
    returns = pd.Series(np.tile([0.01, -0.005, 0.002, -0.001], 25))
    result = deflated_sharpe_ratio(1.0, returns, number_of_trials=20)
    assert 0 <= result["deflated_sharpe_probability"] <= 1

    sensitivity = parameter_sensitivity(
        [{"window": 20}, {"window": 50}],
        lambda params: {"return": float(params["window"]) / 100},
    )
    assert len(sensitivity["rows"]) == 2

    costs = cost_sensitivity(
        lambda fee: {"net_return": 0.10 - fee},
        [0.0, 0.001, 0.005],
    )
    assert costs["rows"][1]["fee_rate"] == pytest.approx(0.001)
    assert costs["rows"][1]["net_return"] == pytest.approx(0.099)
    slippage = slippage_sensitivity(
        lambda bps: {"net_return": 0.10 - bps / 10000},
        [0, 5, 10],
    )
    assert slippage["rows"][1]["slippage_bps"] == pytest.approx(5)
    assert slippage["rows"][1]["net_return"] == pytest.approx(0.0995)


def test_deflated_sharpe_single_trial_and_trial_count_validation():
    returns = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02, -0.005])
    one = deflated_sharpe_ratio(0.0, returns, number_of_trials=1, periods_per_year=1)
    assert one["expected_max_sharpe"] == pytest.approx(0.0)
    assert one["deflated_sharpe_probability"] == pytest.approx(0.5)

    two = deflated_sharpe_ratio(0.5, returns, number_of_trials=2, periods_per_year=1)
    many = deflated_sharpe_ratio(0.5, returns, number_of_trials=20, periods_per_year=1)
    assert two["expected_max_sharpe"] > one["expected_max_sharpe"]
    assert many["expected_max_sharpe"] > two["expected_max_sharpe"]
    assert many["deflated_sharpe_probability"] < two["deflated_sharpe_probability"]

    for trials in (0, -1, 1.5, 2.0, True, "2", np.inf):
        with pytest.raises(ValueError, match="number_of_trials"):
            deflated_sharpe_ratio(0.5, returns, trials)


def test_deflated_sharpe_extremes_and_nonfinite_inputs():
    returns = pd.Series([0.01, -0.01, 0.02, -0.005, 0.005])
    low = deflated_sharpe_ratio(-1e6, returns, 1)
    high = deflated_sharpe_ratio(1e6, returns, 1)
    assert low["deflated_sharpe_probability"] == 0.0
    assert high["deflated_sharpe_probability"] == 1.0
    boundary = deflated_sharpe_ratio(1.0, returns, 10**300)
    assert np.isfinite(boundary["expected_max_sharpe"])
    assert 0 <= boundary["deflated_sharpe_probability"] <= 1
    with pytest.raises(ValueError, match="too large"):
        deflated_sharpe_ratio(1.0, returns, 10**400)
    for observed, series, trials, periods in (
        (np.inf, returns, 2, 252),
        (1.0, [0.1, np.nan, -0.1], 2, 252),
        (1.0, returns, 2, np.inf),
    ):
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(observed, series, trials, periods)


def test_block_bootstrap_is_labeled_circular_moving_blocks_and_handles_edges():
    one = block_bootstrap([4.0], block_size=1, n_samples=3, seed=1)
    np.testing.assert_array_equal(one, [[4.0], [4.0], [4.0]])
    wrapped = block_bootstrap([1, 2, 3], block_size=4, n_samples=1, seed=0)
    assert wrapped.shape == (1, 3)
    assert set(wrapped.ravel()) <= {1, 2, 3}
    for block_size, n_samples in ((0, 1), (-1, 1), (1.1, 1), (1, 0), (1, 1.2), (True, 1)):
        with pytest.raises(ValueError):
            block_bootstrap([1, 2], block_size, n_samples)


def test_research_report_is_machine_readable_and_reproducible(tmp_path):
    report = make_research_report(
        strategy_config={"name": "test", "parameters": {"window": 20}},
        data_period={"start": "2020-01-01", "end": "2024-01-01"},
        assets=["AAA"],
        execution_assumptions={"fill": "next_open"},
        costs={"fee_rate": 0.001},
        benchmark={"name": "buy_hold"},
        performance={"return": 0.05},
        risk={"max_drawdown": -0.10},
        validation={"folds": 4},
        robustness={"parameter_sensitivity": []},
        warnings=["small out-of-sample period"],
    )
    path = export_research_report(report, tmp_path / "report.json")
    loaded = json.loads(path.read_text())
    assert loaded["assets"] == ["AAA"]
    assert loaded["limitations"]
    markdown = render_research_report_markdown(report)
    assert "# StockForge Research Report" in markdown
    assert "Warnings and limitations" in markdown


def test_validate_command_is_registered_and_help_works(capsys):
    from stockforge import main

    assert main(["validate", "--help"]) == 0
    assert "chronologically" in capsys.readouterr().out.lower()


def test_end_to_end_research_workflow_preserves_assumptions(tmp_path):
    from research.workflow import export_workflow_report, run_research_workflow

    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, 260)))
    index = pd.bdate_range("2020-01-01", periods=260)
    prices = pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.integers(1000, 5000, 260),
    }, index=index)
    result = run_research_workflow(
        prices,
        "2020-10-01",
        fee_rate=0.001,
        strategy_params={"trend_breakout": {"entry_window": 20, "exit_window": 10}},
    )
    assert result["predictive"]["folds"]
    assert "equity" in result["backtest"]["result"]
    assert result["report"]["assets"]
    path = export_workflow_report(result, tmp_path / "workflow.json")
    assert path.exists()


def test_validation_cli_retains_only_prior_history_for_indicator_warmup(monkeypatch, tmp_path):
    from research import validation_cli

    index = pd.bdate_range("2020-01-01", periods=100)
    close = pd.Series(100 + np.arange(len(index), dtype=float), index=index)
    prices = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close},
        index=index,
    )
    calls = []
    config = WalkForwardStrategyConfig(
        train_size=20, validation_size=10, test_size=10, step_size=10
    )
    period_ends = {}
    for _, validation, test in walk_forward_strategy_splits(index, config):
        for period in (validation, test):
            if len(period):
                period_ends[period[0]] = period[-1]

    monkeypatch.setattr(validation_cli, "download_prices", lambda ticker, start, end: prices)

    def fake_run_pipeline(frame, eval_start, *args, **kwargs):
        start = pd.Timestamp(eval_start)
        calls.append((frame.index[0], frame.index[-1], start))
        assert frame.index[0] < start
        assert frame.index[-1] == period_ends[start]
        return {"summary": {"sharpe": 0.5, "total_return": 0.02, "max_drawdown": -0.05}}

    monkeypatch.setattr(validation_cli, "run_pipeline", fake_run_pipeline)
    result = validation_cli.main([
        "SYN",
        "--train-size", "20",
        "--validation-size", "10",
        "--test-size", "10",
        "--step-size", "10",
        "--entry-windows", "10,20",
        "--start", "2020-01-01",
        "--json", str(tmp_path / "validation.json"),
        "--markdown", str(tmp_path / "validation.md"),
    ])

    assert result == 0
    assert calls
    assert (tmp_path / "validation.json").exists()
