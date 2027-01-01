import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel, LiquidityConstraints
from optimisation.algorithms import BayesianProposer, valid_grid_candidates
from optimisation.chronology import (
    ChronologySettings,
    chronological_partition,
    nested_walk_forward_folds,
)
from optimisation.comparison import rank_experiments
from optimisation.engine import reproduce_experiment, run_experiment
from optimisation.evaluation import (
    BacktestSettings,
    FoldSpec,
    build_signal_series,
    dataset_fingerprint,
    evaluate_candidate,
    evaluate_period,
    evaluate_test_period,
)
from optimisation.experiment import ExperimentConfig, make_experiment_id
from optimisation.objectives import (
    ObjectiveSpec,
    evaluate_objectives,
    pareto_front,
    strategy_metrics,
)
from optimisation.robustness import (
    cost_sensitivity,
    out_of_sample_degradation,
    parameter_sensitivity,
    portfolio_context,
)
from optimisation.space import (
    ParameterConstraint,
    ParameterSpec,
    SearchSpace,
    SearchSpaceError,
    canonical_config_key,
    constraint_failure,
    constraints_from_dicts,
    greater_than,
    less_than,
    search_space_from_dict,
)
from optimisation.store import ExperimentStore


def synthetic_prices(n=420, seed=7, start="2021-01-01"):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, periods=n)
    drift = np.linspace(0.0, 0.0008, n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n) + drift))
    open_ = close * (1 + rng.normal(0.0, 0.002, n))
    high = np.maximum.reduce([close, open_]) * (1 + rng.uniform(0.001, 0.015, n))
    low = np.minimum.reduce([close, open_]) * (1 - rng.uniform(0.001, 0.015, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1000, 5000, n),
        },
        index=index,
    )


def sma_space():
    return SearchSpace((
        ParameterSpec("short_window", "choice", values=(5, 10, 15)),
        ParameterSpec("long_window", "choice", values=(20, 30)),
        ParameterSpec("adx_min", "choice", values=(None,)),
        ParameterSpec("min_gap_atr", "choice", values=(0,)),
        ParameterSpec("use_rsi", "choice", values=(False,)),
        ParameterSpec("use_macd", "choice", values=(False,)),
        ParameterSpec("use_volume", "choice", values=(False,)),
    ))


def make_config(**overrides):
    base = dict(
        experiment_id=make_experiment_id("test"),
        name="test experiment",
        strategy="sma_crossover",
        search_space=sma_space(),
        assets=("SYN",),
        start="2021-01-01",
        end=None,
        backtest=BacktestSettings(fill="close", fee_rate=0.001),
        chronology=ChronologySettings(
            test_fraction=0.2, n_validation_folds=2, validation_size=30
        ),
        objectives=(ObjectiveSpec("sharpe"),),
        algorithm="grid",
        budget=6,
        seed=11,
        constraints=(less_than("short_window", "long_window"),),
        robustness=False,
    )
    base.update(overrides)
    return ExperimentConfig(**base)


# ---------------------------------------------------------------- search space


def test_parameter_spec_and_search_space_validation_reject_bad_configurations():
    with pytest.raises(SearchSpaceError):
        ParameterSpec("x", "choice")
    with pytest.raises(SearchSpaceError):
        ParameterSpec("x", "choice", values=(1, 1))
    with pytest.raises(SearchSpaceError):
        ParameterSpec("x", "int", low=5, high=2)
    with pytest.raises(SearchSpaceError):
        ParameterSpec("x", "int", low=1.5, high=3)
    with pytest.raises(SearchSpaceError):
        ParameterSpec("x", "float", low=1, high=2, step=0)
    with pytest.raises(SearchSpaceError):
        SearchSpace((ParameterSpec("x", "int", low=1, high=2),
                     ParameterSpec("x", "int", low=1, high=2)))
    space = SearchSpace((ParameterSpec("a", "int", low=1, high=3),))
    assert space.grid_configurations() == [{"a": 1}, {"a": 2}, {"a": 3}]
    with pytest.raises(SearchSpaceError, match="missing"):
        space.validate({})
    with pytest.raises(SearchSpaceError, match="unknown"):
        space.validate({"a": 1, "b": 2})
    with pytest.raises(SearchSpaceError, match="outside"):
        space.validate({"a": 4})
    with pytest.raises(SearchSpaceError, match="outside"):
        space.validate({"a": True})
    # bools are not integers for validation
    with pytest.raises(SearchSpaceError, match="outside"):
        SearchSpace((ParameterSpec("b", "int", low=0, high=2),)).validate({"b": True})
    assert Space_bool_ok() is True


def Space_bool_ok():
    space = SearchSpace((ParameterSpec("flag", "choice", values=(True, False)),))
    return space.validate({"flag": False}) == {"flag": False}


def test_search_space_from_dict_and_constraints_round_trip():
    space = search_space_from_dict({
        "short_window": [5, 10],
        "long_window": {"low": 20, "high": 40, "step": 10, "kind": "int"},
    })
    assert [spec.kind for spec in space.parameters] == ["choice", "int"]
    assert space.grid_configurations()[-1] == {"short_window": 10, "long_window": 40}
    constraint = less_than("short_window", "long_window")
    assert constraint.check({"short_window": 5, "long_window": 20})
    assert not constraint.check({"short_window": 30, "long_window": 20})
    assert constraint_failure({"short_window": 30, "long_window": 20}, (constraint,))
    assert constraint_failure({"short_window": 5, "long_window": 20}, (constraint,)) is None
    restored = constraints_from_dicts([constraint.to_dict()])
    assert restored[0].check({"short_window": 5, "long_window": 20})
    with pytest.raises(SearchSpaceError, match="boolean"):
        ParameterConstraint("bad", lambda params: "yes").check({})
    with pytest.raises(SearchSpaceError, match="serialisable"):
        constraints_from_dicts([{"name": "custom", "description": "x", "serializable": False}])
    assert greater_than("b", "a").check({"a": 1, "b": 2})


def test_random_sampling_is_seeded_unique_and_respects_constraints():
    space = SearchSpace((
        ParameterSpec("short_window", "int", low=2, high=6),
        ParameterSpec("long_window", "int", low=5, high=10),
    ))
    constraint = less_than("short_window", "long_window")
    first, rejected = space.sample_configurations(8, seed=3, constraints=(constraint,))
    second, _ = space.sample_configurations(8, seed=3, constraints=(constraint,))
    assert first == second
    keys = [canonical_config_key(item) for item in first]
    assert len(keys) == len(set(keys))
    assert all(item["short_window"] < item["long_window"] for item in first)
    assert rejected and all("constraint failed" in entry["reason"] for entry in rejected)
    # Exhausting a small space never returns duplicates.
    small = SearchSpace((ParameterSpec("x", "choice", values=(1, 2, 3)),))
    sampled, _ = small.sample_configurations(20, seed=1)
    assert len(sampled) == 3
    with pytest.raises(SearchSpaceError):
        space.sample_configurations(0)


# ---------------------------------------------------------------- objectives / metrics


def test_strategy_metrics_match_independent_numeric_calculation():
    returns = np.array([0.01, -0.02, 0.03, 0.01])
    position = np.array([1.0, 1.0, 0.5, 0.0])
    trade = np.abs(np.diff(position, prepend=0.0))
    equity = 100.0 * np.cumprod(1.0 + returns)
    frame = pd.DataFrame(
        {
            "strategy_return": returns,
            "equity": equity,
            "position": position,
            "trade": trade,
        },
        index=pd.bdate_range("2024-01-01", periods=4),
    )
    metrics = strategy_metrics(frame, fee_rate=0.01, risk_free_rate=0.0)

    mean = returns.mean()
    std = returns.std(ddof=1)
    expected_sharpe = mean / std * math.sqrt(252)
    downside = np.minimum(returns, 0.0)
    expected_sortino = mean / math.sqrt(np.mean(downside ** 2)) * math.sqrt(252)
    peaks = np.maximum.accumulate(equity)
    expected_drawdown = (equity / peaks - 1).min()
    expected_total = equity[-1] / equity[0] - 1
    expected_annual = (equity[-1] / equity[0]) ** (252 / 4) - 1
    assert metrics["sharpe"] == pytest.approx(expected_sharpe, rel=1e-12)
    assert metrics["sortino"] == pytest.approx(expected_sortino, rel=1e-12)
    assert metrics["max_drawdown"] == pytest.approx(expected_drawdown, rel=1e-12)
    assert metrics["total_return"] == pytest.approx(expected_total, rel=1e-12)
    assert metrics["annual_return"] == pytest.approx(expected_annual, rel=1e-12)
    assert metrics["volatility"] == pytest.approx(std * math.sqrt(252), rel=1e-12)
    assert metrics["calmar"] == pytest.approx(expected_annual / abs(expected_drawdown), rel=1e-12)
    assert metrics["turnover"] == pytest.approx(2.0)
    assert metrics["transaction_cost"] == pytest.approx(0.02)
    assert metrics["exposure"] == pytest.approx(0.625)
    assert metrics["concentration"] == pytest.approx(0.5625)
    assert metrics["robustness"] == pytest.approx(expected_sharpe, rel=1e-12)


def test_objective_constraints_feasibility_score_and_weighting_are_transparent():
    objectives = (
        ObjectiveSpec("sharpe", "max", weight=2.0, minimum=-0.5),
        ObjectiveSpec("max_drawdown", "max", weight=1.0, maximum=0.0),
        ObjectiveSpec("turnover", "min", weight=1.0, maximum=50.0),
    )
    evaluated = evaluate_objectives(
        {"sharpe": 1.0, "max_drawdown": -0.2, "turnover": 10.0}, objectives,
    )
    assert evaluated["feasible"] is True
    assert evaluated["score"] == pytest.approx((2.0 * 1.0 + 1.0 * -0.2 + 1.0 * -10.0) / 4.0)
    assert set(evaluated["details"]) == {"sharpe", "max_drawdown", "turnover"}
    infeasible = evaluate_objectives(
        {"sharpe": -1.0, "max_drawdown": -0.2, "turnover": 10.0}, objectives,
    )
    assert infeasible["feasible"] is False and infeasible["score"] is None
    assert "below minimum" in infeasible["violations"][0]
    with pytest.raises(ValueError, match="unknown objective"):
        ObjectiveSpec("not_a_metric")
    with pytest.raises(ValueError, match="weights"):
        evaluate_objectives({"sharpe": 1.0}, (ObjectiveSpec("sharpe", weight=0.0),))
    with pytest.raises(ValueError, match="missing"):
        evaluate_objectives({"sharpe": 1.0}, (ObjectiveSpec("sortino"),))


def test_pareto_front_correctness_with_mixed_directions_and_duplicates():
    objectives = (
        ObjectiveSpec("sharpe", "max"),
        ObjectiveSpec("max_drawdown", "max"),
        ObjectiveSpec("turnover", "min"),
    )
    rows = [
        {"metrics": {"sharpe": 0.5, "max_drawdown": -0.40, "turnover": 10.0}},  # 0 dominated by 1
        {"metrics": {"sharpe": 1.2, "max_drawdown": -0.25, "turnover": 6.0}},  # 1 frontier
        {"metrics": {"sharpe": 0.8, "max_drawdown": -0.10, "turnover": 2.0}},  # 2 frontier
        {"metrics": {"sharpe": 1.2, "max_drawdown": -0.25, "turnover": 6.0}},  # 3 duplicate of 1 (not dominated)
        {"metrics": {"sharpe": 9.0, "max_drawdown": 0.0, "turnover": 0.0}, "feasible": False},
        {"metrics": {"sharpe": 0.9, "max_drawdown": -0.35, "turnover": 8.0}},  # 5 dominated by 1
    ]
    assert pareto_front(rows, objectives) == [1, 2, 3]


# ---------------------------------------------------------------- chronology / leakage


def test_chronological_partition_separates_research_and_final_test():
    index = pd.bdate_range("2021-01-01", periods=200)
    chronology = ChronologySettings(
        test_start="2021-08-01", n_validation_folds=2, validation_size=20, embargo=5
    )
    partition = chronological_partition(index, chronology)
    assert partition.research_end < partition.test_start
    assert partition.test_start == index[index >= pd.Timestamp("2021-08-01")][0]
    assert all(fold.end < partition.test_start for fold in partition.folds)
    assert partition.folds[0].end < partition.folds[1].start
    # embargo: validation starts at least 5 observations after the history boundary
    assert (partition.folds[0].start - partition.research_start).days > 0
    rolling = chronological_partition(
        index, ChronologySettings(test_fraction=0.2, n_validation_folds=1, validation_size=20,
                                  expanding=False, train_size=50)
    )
    assert rolling.test_start > rolling.folds[0].end
    with pytest.raises(ValueError, match="insufficient research"):
        chronological_partition(index[:20], ChronologySettings(validation_size=20))
    with pytest.raises(ValueError, match="no final test"):
        chronological_partition(index, ChronologySettings(test_start="2030-01-01"))


def test_nested_outer_folds_stay_inside_research_period():
    index = pd.bdate_range("2021-01-01", periods=300)
    chronology = ChronologySettings(
        test_fraction=0.2, n_validation_folds=2, validation_size=20,
        outer_test_size=20, outer_step_size=20,
    )
    partition = chronological_partition(index, chronology)
    research = index[index < partition.test_start]
    folds = nested_walk_forward_folds(research, chronology)
    assert len(folds) >= 2
    for fold in folds:
        assert fold.train_end < fold.validation_start
        assert fold.validation_end < fold.test_start
        assert fold.test_end <= partition.research_end
    assert all(fold.test_end < partition.test_start for fold in folds)


def test_evaluation_never_reads_prices_after_the_period_end():
    prices = synthetic_prices()
    settings = BacktestSettings(fill="close")
    objective_start = prices.index[200]
    objective_end = prices.index[280]
    first = evaluate_period(prices, "sma_crossover", {"short_window": 5, "long_window": 20,
                                                       "adx_min": None, "min_gap_atr": 0,
                                                       "use_rsi": False, "use_macd": False,
                                                       "use_volume": False},
                            settings, start=objective_start, end=objective_end)
    changed = prices.copy()
    changed.iloc[281:, changed.columns.get_loc("close")] *= 5.0
    changed.iloc[281:, changed.columns.get_loc("open")] *= 5.0
    second = evaluate_period(changed, "sma_crossover", {"short_window": 5, "long_window": 20,
                                                        "adx_min": None, "min_gap_atr": 0,
                                                        "use_rsi": False, "use_macd": False,
                                                        "use_volume": False},
                             settings, start=objective_start, end=objective_end)
    assert first["metrics"] == second["metrics"]
    pd.testing.assert_frame_equal(first["result"], second["result"])


def test_final_test_data_cannot_influence_parameter_selection():
    prices = synthetic_prices()
    config = make_config()
    base = run_experiment(config, {"SYN": prices})
    altered = prices.copy()
    test_start = pd.Timestamp(base.chronology["test_start"])
    mask = altered.index >= test_start
    # Strongly reverse the held-out period: selection must be identical.
    altered.loc[mask, "close"] = altered.loc[mask, "close"] * 0.4
    altered.loc[mask, "high"] = altered.loc[mask, ["open", "high", "close"]].max(axis=1)
    altered.loc[mask, "low"] = altered.loc[mask, ["open", "low", "close"]].min(axis=1)
    opposite = run_experiment(config, {"SYN": altered})
    assert opposite.selected_params == base.selected_params
    assert opposite.validation_metrics == base.validation_metrics
    assert opposite.test_metrics != base.test_metrics
    assert [trial.params for trial in opposite.trials] == [trial.params for trial in base.trials]
    assert [trial.score for trial in opposite.trials] == [trial.score for trial in base.trials]


# ---------------------------------------------------------------- algorithms / engine


def test_grid_search_selects_best_validation_score_and_keeps_test_separate():
    prices = synthetic_prices()
    config = make_config(algorithm="grid", budget=6)
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    assert len(result.trials) == 6
    assert all(trial.status == "completed" for trial in result.trials)
    # Independently select the trial with the highest validation objective score.
    best = max(result.trials, key=lambda trial: trial.score)
    assert result.selected_params == best.params
    assert result.validation_metrics == best.metrics
    selected_score = evaluate_objectives(result.validation_metrics, config.objectives)
    assert selected_score["feasible"]
    assert best.score == pytest.approx(selected_score["score"])
    # The final test metrics exist separately and are not the validation metrics.
    assert result.test_metrics is not None
    assert result.chronology["test_start"] > result.chronology["research_end"]
    # test metrics for the selected configuration match a direct single evaluation
    test_start = pd.Timestamp(result.chronology["test_start"])
    test_end = pd.Timestamp(result.chronology["test_end"])
    direct = evaluate_test_period(
        {"SYN": prices}, config.strategy, result.selected_params, config.backtest,
        test_start, test_end,
    )
    assert direct["metrics"] == pytest.approx(result.test_metrics)


def test_grid_budget_and_constraints_record_rejections():
    prices = synthetic_prices()
    space = SearchSpace((
        ParameterSpec("short_window", "choice", values=(10, 20)),
        ParameterSpec("long_window", "choice", values=(20, 30)),
        ParameterSpec("adx_min", "choice", values=(None,)),
        ParameterSpec("min_gap_atr", "choice", values=(0,)),
        ParameterSpec("use_rsi", "choice", values=(False,)),
        ParameterSpec("use_macd", "choice", values=(False,)),
        ParameterSpec("use_volume", "choice", values=(False,)),
    ))
    config = make_config(search_space=space, algorithm="grid", budget=3)
    result = run_experiment(config, {"SYN": prices})
    assert len(result.trials) == 3
    assert result.rejected_configurations
    assert all("constraint failed" in entry["reason"] for entry in result.rejected_configurations)
    assert all(trial.params["short_window"] < trial.params["long_window"] for trial in result.trials)
    too_small = make_config(search_space=space, algorithm="grid", budget=2)
    with pytest.raises(ValueError, match="exceeds budget"):
        run_experiment(too_small, {"SYN": prices})


def test_random_search_is_deterministic_and_never_duplicates_configurations():
    prices = synthetic_prices()
    config = make_config(algorithm="random", budget=4, seed=23)
    first = run_experiment(config, {"SYN": prices})
    second = run_experiment(config, {"SYN": prices})
    assert [trial.params for trial in first.trials] == [trial.params for trial in second.trials]
    assert [trial.score for trial in first.trials] == [trial.score for trial in second.trials]
    keys = [canonical_config_key(trial.params) for trial in first.trials]
    assert len(keys) == len(set(keys))
    assert len(first.trials) <= 4
    different = run_experiment(make_config(algorithm="random", budget=4, seed=99), {"SYN": prices})
    assert [trial.params for trial in different.trials] != [trial.params for trial in first.trials]


def test_bayesian_search_runs_within_budget_is_deterministic_and_unique():
    prices = synthetic_prices()
    config = make_config(algorithm="bayesian", budget=5, seed=13)
    first = run_experiment(config, {"SYN": prices})
    second = run_experiment(config, {"SYN": prices})
    assert first.status == "completed"
    assert len(first.trials) == 5
    assert [trial.params for trial in first.trials] == [trial.params for trial in second.trials]
    assert [trial.score for trial in first.trials] == [trial.score for trial in second.trials]
    keys = [canonical_config_key(trial.params) for trial in first.trials]
    assert len(keys) == len(set(keys))
    best = max(first.trials, key=lambda trial: trial.score)
    assert first.selected_params == best.params
    # Proposer surrogate is deterministic and never proposes an evaluated point.
    space = search_space_from_dict({"x": {"low": 0, "high": 10, "kind": "int"}})
    proposer = BayesianProposer(space, (), seed=5, budget=4, pool_size=50)
    trials = [
        {"status": "completed", "feasible": True, "score": 1.0, "params": {"x": 3}},
        {"status": "completed", "feasible": True, "score": 0.5, "params": {"x": 7}},
    ]
    candidate = proposer.next_configuration(trials, {canonical_config_key({"x": 3}),
                                                     canonical_config_key({"x": 7})})
    assert candidate is not None and candidate["x"] not in {3, 7}


def test_walk_forward_optimisation_records_nested_folds_without_touching_final_test():
    prices = synthetic_prices(n=480)
    config = make_config(
        algorithm="walk_forward",
        budget=4,
        chronology=ChronologySettings(
            test_fraction=0.2, n_validation_folds=2, validation_size=30,
            outer_test_size=30, outer_step_size=30,
        ),
    )
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    assert len(result.nested_walk_forward) >= 2
    final_test_start = pd.Timestamp(result.chronology["test_start"])
    for fold in result.nested_walk_forward:
        assert fold["selected_params"] is not None
        assert pd.Timestamp(fold["train"]["end"]) < pd.Timestamp(fold["validation"]["start"])
        assert pd.Timestamp(fold["validation"]["end"]) < pd.Timestamp(fold["test"]["start"])
        assert pd.Timestamp(fold["test"]["end"]) < final_test_start
        assert fold["test_metrics"] is not None
    assert result.test_metrics is not None


def test_parameter_constraints_are_enforced_by_all_algorithms():
    prices = synthetic_prices()
    for algorithm in ("random", "bayesian"):
        result = run_experiment(make_config(algorithm=algorithm, budget=3, seed=4), {"SYN": prices})
        assert result.status == "completed"
        for trial in result.trials:
            assert trial.params["short_window"] < trial.params["long_window"]
        assert all(entry["reason"] != "duplicate configuration"
                   for entry in result.rejected_configurations)


def test_early_termination_stops_after_stagnation_with_reason():
    prices = synthetic_prices()
    # target_vol=0 makes vol_window unused, so all three configurations score identically.
    space = SearchSpace((
        ParameterSpec("target_vol", "choice", values=(0.0,)),
        ParameterSpec("vol_window", "choice", values=(40, 60, 80)),
        ParameterSpec("band", "choice", values=(0.0,)),
    ))
    config = make_config(
        strategy="trend_filter", search_space=space, algorithm="random", budget=3, seed=2,
        constraints=(), early_stop_patience=1,
        chronology=ChronologySettings(test_fraction=0.2, n_validation_folds=2, validation_size=30),
    )
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    assert result.early_stop_reason is not None
    assert "patience" in result.early_stop_reason
    assert len(result.trials) == 2  # first completed, second equal -> stagnation stop


def test_failed_trials_are_recorded_without_corrupting_other_results():
    prices = synthetic_prices()
    space = SearchSpace((
        ParameterSpec("lookback", "choice", values=(10, 20)),
        ParameterSpec("skip", "choice", values=(5, 15)),
    ))
    config = make_config(
        strategy="momentum_12_1", search_space=space, algorithm="grid", budget=4, constraints=(),
        objectives=(ObjectiveSpec("sharpe"),),
    )
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    failed = [trial for trial in result.trials if trial.status == "failed"]
    completed = [trial for trial in result.trials if trial.status == "completed"]
    assert failed and completed
    assert all("lookback must be greater than skip" in trial.error for trial in failed)
    assert result.selected_params is not None
    assert result.test_metrics is not None
    # All candidates fail -> the experiment is recorded as failed, not hidden.
    broken_space = SearchSpace((
        ParameterSpec("lookback", "choice", values=(10,)),
        ParameterSpec("skip", "choice", values=(20,)),
    ))
    broken = make_config(
        experiment_id=make_experiment_id("broken"), strategy="momentum_12_1",
        search_space=broken_space, algorithm="grid", budget=1, constraints=(), robustness=False,
    )
    failed_result = run_experiment(broken, {"SYN": prices})
    assert failed_result.status == "failed"
    assert failed_result.test_metrics is None
    assert any("no feasible configuration" in error for error in failed_result.errors)
    assert len(failed_result.trials) == 1 and failed_result.trials[0].status == "failed"


def test_invalid_experiments_are_rejected_clearly():
    prices = synthetic_prices()
    with pytest.raises(ValueError, match="unknown strategy"):
        make_config(strategy="does_not_exist")
    with pytest.raises(ValueError, match="algorithm"):
        make_config(algorithm="magic")
    with pytest.raises(ValueError, match="budget"):
        make_config(budget=0)
    with pytest.raises(ValueError, match="seed"):
        make_config(seed=-1)
    with pytest.raises(ValueError, match="whitespace"):
        make_config(experiment_id="bad id")
    with pytest.raises(ValueError, match="asset"):
        make_config(assets=())
    with pytest.raises(ValueError, match="end"):
        make_config(start="2022-01-01", end="2020-01-01")
    config = make_config()
    with pytest.raises(ValueError, match="missing price data"):
        run_experiment(config, {"OTHER": prices})
    with pytest.raises(ValueError, match="fewer than"):
        run_experiment(config, {"SYN": prices.iloc[:5]})


# ---------------------------------------------------------------- multi-objective / robustness


def test_multi_objective_experiment_exposes_tradeoffs_and_pareto_front():
    prices = synthetic_prices()
    objectives = (
        ObjectiveSpec("sharpe", "max", weight=1.0),
        ObjectiveSpec("max_drawdown", "max", weight=1.0),
        ObjectiveSpec("turnover", "min", weight=0.5, maximum=200.0),
    )
    config = make_config(objectives=objectives, algorithm="grid", budget=6)
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    rows = [{"metrics": trial.metrics, "feasible": trial.feasible} for trial in result.trials]
    front = pareto_front(rows, objectives)
    assert front
    assert any(trial.status == "infeasible" for trial in result.trials) or all(
        trial.feasible for trial in result.trials
    )
    # Infeasible trials are kept with violations, not removed or scored.
    for trial in result.trials:
        if trial.status == "infeasible":
            assert trial.metrics is not None and trial.score is None and trial.warnings
    # Selected trial must be feasible with the best transparent weighted score.
    feasible = [trial for trial in result.trials if trial.status == "completed"]
    assert result.selected_params == max(feasible, key=lambda trial: trial.score).params


def test_robustness_sensitivity_and_degradation_are_computed_from_existing_engine():
    prices = synthetic_prices()
    config = make_config(robustness=True, objectives=(ObjectiveSpec("sharpe"),),
                         algorithm="grid", budget=6)
    result = run_experiment(config, {"SYN": prices})
    assert result.status == "completed"
    robustness = result.robustness
    sensitivity = robustness["parameter_sensitivity"]
    assert sensitivity["evaluation_period"] == "validation_folds"
    assert sensitivity["rows"]
    assert any(row["status"] == "completed" and "delta_primary" in row for row in sensitivity["rows"])
    assert sensitivity["ranking"][0] in sensitivity["max_abs_delta"]
    # Cost sensitivity: independently verify the fee level and effect direction/fields.
    cost_rows = robustness["cost_sensitivity"]
    assert [row["multiplier"] for row in cost_rows] == [0.0, 0.5, 1.0, 2.0, 3.0]
    assert all(row["status"] == "completed" for row in cost_rows)
    assert {round(row["fee_rate"], 8) for row in cost_rows} == {0.0, 0.0005, 0.001, 0.002, 0.003}
    zero_cost, triple_cost = cost_rows[0], cost_rows[-1]
    assert triple_cost["turnover"] == pytest.approx(zero_cost["turnover"])
    if zero_cost["turnover"] > 0:
        assert triple_cost["transaction_cost"] > zero_cost["transaction_cost"]
        assert triple_cost["total_return"] < zero_cost["total_return"]
    slippage_rows = robustness["slippage_sensitivity"]
    assert [row["slippage_bps"] for row in slippage_rows] == [0.0, 5.0, 10.0, 25.0]
    assert all("execution_cost_from_dict" not in row for row in slippage_rows)
    assert robustness["period_comparison"]
    degradation = robustness["out_of_sample_degradation"]["metrics"]
    for name, item in degradation.items():
        assert item["validation"] == pytest.approx(result.validation_metrics[name])
        assert item["test"] == pytest.approx(result.test_metrics[name])
        assert item["delta"] == pytest.approx(item["test"] - item["validation"])
    assert "attachment" not in json.dumps(robustness)  # no raw price frames serialised


def test_cost_sensitivity_uses_selected_config_on_test_period():
    prices = synthetic_prices()
    config = make_config()
    partition = chronological_partition(
        prices.index, config.chronology
    )
    rows = cost_sensitivity(
        {"SYN": prices}, config, {"short_window": 5, "long_window": 20, "adx_min": None,
                                  "min_gap_atr": 0, "use_rsi": False, "use_macd": False,
                                  "use_volume": False},
        partition, multipliers=(1.0, 2.0),
    )
    assert rows[0]["fee_rate"] == pytest.approx(0.001)
    assert rows[1]["fee_rate"] == pytest.approx(0.002)
    assert rows[1]["transaction_cost"] == pytest.approx(2.0 * rows[0]["transaction_cost"])


def test_cross_asset_portfolio_context_and_degradation():
    prices = synthetic_prices()
    other = synthetic_prices(seed=99)
    other.index = prices.index
    config = make_config(assets=("SYN", "ALT"), robustness=True, budget=2,
                         algorithm="grid")
    # budget must cover the 6 valid grid configurations unless constraints remove some;
    # use a two-value search space instead.
    space = SearchSpace((
        ParameterSpec("short_window", "choice", values=(5, 10)),
        ParameterSpec("long_window", "choice", values=(20,)),
        ParameterSpec("adx_min", "choice", values=(None,)),
        ParameterSpec("min_gap_atr", "choice", values=(0,)),
        ParameterSpec("use_rsi", "choice", values=(False,)),
        ParameterSpec("use_macd", "choice", values=(False,)),
        ParameterSpec("use_volume", "choice", values=(False,)),
    ))
    config = make_config(search_space=space, assets=("SYN", "ALT"), robustness=True,
                         budget=2, algorithm="grid", constraints=())
    result = run_experiment(config, {"SYN": prices, "ALT": other})
    assert result.status == "completed"
    assert set(result.test_asset_metrics) == {"SYN", "ALT"}
    portfolio = result.robustness["portfolio_context"]
    assert portfolio["available"] is True
    assert portfolio["asset_count"] == 2
    assert portfolio["weights"] == {"ALT": 0.5, "SYN": 0.5}
    assert portfolio["max_abs_pairwise_correlation"] is not None
    consistency = result.robustness["cross_asset_consistency"]
    assert set(consistency["test_asset_metrics"]) == {"SYN", "ALT"}
    assert consistency["test"]["assets"] == 2


def test_backtesting_integration_preserves_costs_slippage_liquidity_and_fill():
    prices = synthetic_prices()
    cost_model = ExecutionCostModel(commission_percent=0.001, spread_bps=2.0, slippage_bps=5.0,
                                    impact_bps=10.0)
    liquidity = LiquidityConstraints(max_participation=0.001, allow_partial_fills=True)
    settings = BacktestSettings(
        initial_capital=50000.0, fee_rate=0.0, cash_rate=0.01, fill="next_open",
        allow_short=False, execution_cost=cost_model, liquidity=liquidity,
    )
    params = {"short_window": 5, "long_window": 20, "adx_min": None, "min_gap_atr": 0,
              "use_rsi": False, "use_macd": False, "use_volume": False}
    evaluation = evaluate_period(prices, "sma_crossover", params, settings,
                                 start=prices.index[60], end=prices.index[200])
    # Independently drive the existing engine with the same signal and settings.
    window = prices.loc[: prices.index[200]]
    signal = build_signal_series("sma_crossover", window, params, False)
    frame = window.copy()
    frame["signal"] = signal
    frame = frame.loc[frame.index >= prices.index[60]]
    direct = run_backtest(frame, 50000.0, 0.0, 0.0, "next_open", 0.01,
                          execution_cost=cost_model, liquidity=liquidity)
    pd.testing.assert_frame_equal(evaluation["result"], direct)
    assert direct["execution_cost_fraction"].sum() > 0
    assert any(record is not None and record["state"] in {"partially_filled", "filled"}
               for record in direct["execution_audit"])
    metrics = evaluation["metrics"]
    assert metrics["transaction_cost"] == pytest.approx(direct["execution_cost_fraction"].sum())
    # Next-open fill must differ from close fill under the same costs.
    close_settings = BacktestSettings(initial_capital=50000.0, fee_rate=0.0, cash_rate=0.01,
                                      fill="close", execution_cost=cost_model, liquidity=liquidity)
    close_eval = evaluate_period(prices, "sma_crossover", params, close_settings,
                                 start=prices.index[60], end=prices.index[200])
    assert close_eval["metrics"]["total_return"] != pytest.approx(metrics["total_return"])


def test_donchian_and_rsi_baselines_accept_optimizer_parameters():
    from strategies import mean_reversion, trend_breakout

    prices = synthetic_prices()
    donchian_params = {"entry_window": 30, "exit_window": 10}
    rsi_params = {"rsi_entry": 15, "exit_window": 7}
    pd.testing.assert_series_equal(
        build_signal_series("donchian_breakout", prices, donchian_params),
        trend_breakout.signal(prices, **donchian_params),
        check_dtype=False,
    )
    pd.testing.assert_series_equal(
        build_signal_series("rsi2_mean_reversion", prices, rsi_params),
        mean_reversion.signal(prices, **rsi_params),
        check_dtype=False,
    )


def test_parameter_and_slippage_helpers_handle_multi_asset_and_constraints():
    prices = synthetic_prices(n=480)
    space = SearchSpace((
        ParameterSpec("short_window", "choice", values=(5, 10, 15)),
        ParameterSpec("long_window", "choice", values=(10, 20)),
        ParameterSpec("adx_min", "choice", values=(None,)),
        ParameterSpec("min_gap_atr", "choice", values=(0,)),
        ParameterSpec("use_rsi", "choice", values=(False,)),
        ParameterSpec("use_macd", "choice", values=(False,)),
        ParameterSpec("use_volume", "choice", values=(False,)),
    ))
    config = make_config(search_space=space, constraints=(less_than("short_window", "long_window"),),
                         budget=2, robustness=False,
                         chronology=ChronologySettings(test_fraction=0.2, n_validation_folds=1,
                                                       validation_size=30))
    partition = chronological_partition(prices.index, config.chronology)
    params = {"short_window": 15, "long_window": 20, "adx_min": None, "min_gap_atr": 0,
              "use_rsi": False, "use_macd": False, "use_volume": False}
    sensitivity = parameter_sensitivity({"SYN": prices}, config, params, partition)
    rows = {(row["parameter"], row["value"]): row for row in sensitivity["rows"]}
    # short_window has only lower neighbour 10 (valid); long_window 10 is rejected by constraint.
    assert rows[("short_window", 10)]["status"] == "completed"
    assert rows[("long_window", 10)]["status"] == "rejected"
    assert "constraint failed" in rows[("long_window", 10)]["reason"]


# ---------------------------------------------------------------- persistence / comparison / reproduce


def test_experiment_persistence_status_listing_and_reproducibility(tmp_path):
    prices = synthetic_prices()
    store = ExperimentStore(tmp_path / "research.db")
    config = make_config(algorithm="grid", budget=6, robustness=True)
    result = run_experiment(config, {"SYN": prices}, store=store)
    assert result.status == "completed"
    stored = store.load_experiment(config.experiment_id)
    assert stored["status"] == "completed"
    assert stored["strategy"] == "sma_crossover"
    assert stored["config"]["experiment_id"] == config.experiment_id
    assert stored["selected_params"] == result.selected_params
    assert stored["validation_metrics"] == pytest.approx(result.validation_metrics)
    assert stored["test_metrics"] == pytest.approx(result.test_metrics)
    assert len(stored["trials"]) == len(result.trials)
    assert stored["dataset_fingerprint"] == result.dataset_fingerprint
    assert stored["software"]["stockforge"]
    assert stored["robustness"]["parameter_sensitivity"]
    assert stored["chronology"]["test_start"] == result.chronology["test_start"]
    # Reloading from a fresh store instance works.
    reopened = ExperimentStore(tmp_path / "research.db")
    assert reopened.load_experiment(config.experiment_id)["config_hash"] == result.config_hash
    listed = reopened.list_experiments(limit=5)
    assert listed[0]["experiment_id"] == config.experiment_id
    # Reproduce from the stored configuration.
    reproduced = reproduce_experiment(stored["config"], {"SYN": prices})
    assert reproduced.selected_params == result.selected_params
    assert reproduced.validation_metrics == pytest.approx(result.validation_metrics)
    assert reproduced.test_metrics == pytest.approx(result.test_metrics)
    assert reproduced.dataset_fingerprint == result.dataset_fingerprint
    # Config round-trip keeps constraints and objectives.
    round_trip = ExperimentConfig.from_dict(config.to_dict())
    assert round_trip.to_dict() == config.to_dict()
    assert round_trip.config_hash == config.config_hash
    assert round_trip.constraints[0].check({"short_window": 5, "long_window": 20})
    with pytest.raises(KeyError, match="not found"):
        reopened.load_experiment("missing")
    # Failed experiments are persisted too.
    broken = make_config(experiment_id="failed-one", strategy="momentum_12_1",
                         search_space=SearchSpace((
                             ParameterSpec("lookback", "choice", values=(10,)),
                             ParameterSpec("skip", "choice", values=(20,)),
                         )), constraints=(), budget=1, robustness=False)
    run_experiment(broken, {"SYN": prices}, store=store)
    failed = store.load_experiment("failed-one")
    assert failed["status"] == "failed"
    assert failed["trials"][0]["status"] == "failed"
    assert failed["errors"]


def test_compare_rejects_mismatched_experiments_and_ranking_is_explicit(tmp_path):
    prices = synthetic_prices()
    store = ExperimentStore(tmp_path / "compare.db")
    config_a = make_config(experiment_id="exp-a", algorithm="grid", budget=6, robustness=False)
    config_b = make_config(experiment_id="exp-b", algorithm="grid", budget=6, robustness=False,
                           objectives=(ObjectiveSpec("sharpe"), ObjectiveSpec("max_drawdown")))
    run_experiment(config_a, {"SYN": prices}, store=store)
    run_experiment(config_b, {"SYN": prices}, store=store)
    compared = store.compare_experiments(["exp-a", "exp-b"])
    assert len(compared) == 2
    ranked = rank_experiments(compared, metric="sharpe", source="test_metrics")
    values = [row["value"] for row in ranked]
    assert values == sorted(values, reverse=True)
    validation_ranked = rank_experiments(compared, metric="sharpe", source="validation_metrics")
    assert all(row["source"] == "validation_metrics" for row in validation_ranked)
    assert rank_experiments(compared, metric="sharpe", source="test_metrics",
                            maximize=False)[0]["value"] == min(values)
    # Different data periods must not be compared silently.
    later = prices.loc["2021-06-01":]
    config_c = make_config(experiment_id="exp-c", algorithm="grid", budget=6, robustness=False,
                           start="2021-06-01")
    run_experiment(config_c, {"SYN": later}, store=store)
    with pytest.raises(ValueError, match="cannot compare"):
        store.compare_experiments(["exp-a", "exp-c"])
    allowed = store.compare_experiments(["exp-a", "exp-c"], allow_mismatched=True)
    assert allowed[1]["comparable"] is False and allowed[1]["comparison_warnings"]


def test_progress_callback_and_intermediate_trials_are_persisted(tmp_path):
    prices = synthetic_prices()
    store = ExperimentStore(tmp_path / "progress.db")
    config = make_config(algorithm="grid", budget=6, robustness=False)
    seen = []
    result = run_experiment(config, {"SYN": prices}, store=store,
                            progress=lambda trial, done, total: seen.append((trial.index, done, total)))
    assert seen == [(index, index + 1, 6) for index in range(6)]
    stored = store.load_experiment(config.experiment_id)
    assert stored["status"] == "completed"
    assert len(stored["trials"]) == 6
    # A pending experiment can be created and listed with status created.
    pending = make_config(experiment_id="pending-one")
    from optimisation.experiment import ExperimentResult
    store.save_experiment(ExperimentResult(config=pending, status="created",
                                           config_hash=pending.config_hash), include_trials=False)
    assert store.load_experiment("pending-one")["status"] == "created"
    assert any(row["experiment_id"] == "pending-one" for row in store.list_experiments())
    # Saving the same experiment twice does not duplicate trials.
    store.save_experiment(result, include_trials=True)
    store.save_experiment(result, include_trials=True)
    assert len(store.load_experiment(config.experiment_id)["trials"]) == 6


def test_dataset_fingerprint_changes_with_data_and_not_with_experiment_id():
    prices = synthetic_prices()
    first = dataset_fingerprint({"SYN": prices})
    second = dataset_fingerprint({"SYN": prices.copy()})
    assert first == second
    changed = prices.copy()
    changed.iloc[10, changed.columns.get_loc("close")] *= 1.1
    assert dataset_fingerprint({"SYN": changed}) != first
    for column in ("high", "volume"):
        changed = prices.copy()
        changed.iloc[10, changed.columns.get_loc(column)] += 1
        assert dataset_fingerprint({"SYN": changed}) != first


# ---------------------------------------------------------------- CLI / dashboard


def _run_cli(argv):
    from optimisation import cli
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = cli.main(argv)
    return code, buffer.getvalue()


def _write_csv(path: Path):
    prices = synthetic_prices(n=360)
    frame = prices.reset_index().rename(columns={"index": "date"})
    frame.to_csv(path, index=False)


def test_cli_create_run_status_show_compare_export_and_reproduce(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    _write_csv(csv_path)
    db_path = str(tmp_path / "cli.db")
    common_args = [
        "--db", db_path, "--csv", str(csv_path), "--asset", "SYN",
        "--strategy", "trend_filter", "--start", "2021-01-01",
        "--space", '{"target_vol": [0.0, 0.1], "vol_window": [40], "band": [0.0]}',
        "--fill", "close", "--objective" if False else "--objectives",
        '[{"metric": "sharpe", "direction": "max"}]',
        "--validation-size", "30", "--folds", "2", "--no-robustness",
    ]
    code, out = _run_cli(["create", "--experiment-id", "cli-created"] + common_args)
    assert code == 0 and "cli-created" in out
    code, out = _run_cli(["status", "--db", db_path, "cli-created"])
    assert code == 0 and "created" in out

    code, out = _run_cli(["run", "--experiment-id", "cli-a", "--algorithm", "grid",
                          "--budget", "2"] + common_args)
    assert code == 0, out
    assert "Status: completed" in out
    assert "Validation metrics" in out and "Final test metrics" in out
    code, out = _run_cli(["run", "--experiment-id", "cli-b", "--algorithm", "random",
                          "--budget", "2", "--seed", "7"] + common_args)
    assert code == 0, out
    code, out = _run_cli(["status", "--db", db_path, "cli-a"])
    assert code == 0 and "Progress:" in out
    code, out = _run_cli(["show", "--db", db_path, "cli-a"])
    assert code == 0 and "Selected parameters" in out and "Trials:" in out
    code, out = _run_cli(["list", "--db", db_path])
    assert code == 0 and "cli-a" in out
    code, out = _run_cli(["compare", "--db", db_path, "cli-a", "cli-b"])
    assert code == 0 and "Ranking by sharpe" in out and "final test sharpe" in out.lower()
    code, out = _run_cli(["compare", "--db", db_path, "cli-a", "cli-b",
                          "--source", "validation_metrics", "--json"])
    assert code == 0 and json.loads(out)[0]["source"] == "validation_metrics"
    export_path = tmp_path / "report.md"
    code, out = _run_cli(["export", "--db", db_path, "cli-a", "--format", "markdown",
                          "--output", str(export_path)])
    assert code == 0 and export_path.exists()
    assert "# StockForge Optimisation Experiment" in export_path.read_text()
    json_path = tmp_path / "report.json"
    code, out = _run_cli(["export", "--db", db_path, "cli-a", "--format", "json",
                          "--output", str(json_path)])
    assert code == 0 and json.loads(json_path.read_text())["experiment_id"] == "cli-a"
    code, out = _run_cli(["reproduce", "--db", db_path, "cli-a", "--csv", str(csv_path),
                          "--asset", "SYN"])
    assert code == 0, out
    assert "Selected parameters match: True" in out
    assert "Final test metrics match: True" in out
    # Invalid input and unknown experiments fail cleanly with a message.
    code, out = _run_cli(["show", "--db", db_path, "missing"])
    assert code == 1 and "Optimisation failed" in out
    code, out = _run_cli(["run", "--db", db_path, "--csv", str(csv_path), "--asset", "SYN",
                          "--strategy", "sma_crossover", "--space", '{"short_window": []}',
                          "--budget", "1"])
    assert code == 1 and "Optimisation failed" in out
    code, out = _run_cli(["run", "--db", db_path, "--experiment-id", "bad-grid",
                          "--algorithm", "grid", "--budget", "1"] + common_args)
    assert code == 1 and "exceeds budget" in out


def test_stockforge_exposes_optimise_command_and_dashboard_tab():
    import stockforge
    assert "optimise" in stockforge.MODULES
    assert "optimise" in stockforge.HELP
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = stockforge.main(["optimise", "--help"])
    assert code == 0 and "optimisation experiments" in buffer.getvalue()


def test_dashboard_contains_optimisation_workspace_and_keeps_existing_tabs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py")
    app.run(timeout=30)
    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert "Strategy research & optimisation" in labels
    for existing in ("Today's signals", "Paper tracking", "Portfolio research",
                     "Predictive & risk", "Scorecard", "Backtest Overview"):
        assert existing in labels
