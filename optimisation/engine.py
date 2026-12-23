"""Experiment runner: deterministic search, chronological selection and held-out test."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from optimisation.algorithms import BayesianProposer, valid_grid_candidates
from optimisation.chronology import (
    ChronologySettings,
    ChronologicalPartition,
    chronological_partition,
    nested_walk_forward_folds,
)
from optimisation.evaluation import (
    BacktestSettings,
    FoldSpec,
    dataset_fingerprint,
    evaluate_candidate,
    evaluate_test_period,
    filter_prices_to_range,
)
from optimisation.experiment import ExperimentConfig, ExperimentResult, Trial
from optimisation.objectives import evaluate_objectives
from optimisation.robustness import parameter_stability, run_robustness_analysis
from optimisation.space import (
    SearchSpaceError,
    canonical_config_key,
    constraint_failure,
)


EXPECTED_EVALUATION_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError)


def _failure(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _prepare_prices(
    config: ExperimentConfig,
    prices_by_asset: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.Index]:
    filtered = filter_prices_to_range(prices_by_asset, config.start, config.end)
    missing = [asset for asset in config.assets if asset not in filtered]
    if missing:
        raise ValueError(f"missing price data for assets: {', '.join(missing)}")
    prices = {asset: filtered[asset] for asset in config.assets}
    common = None
    for frame in prices.values():
        common = frame.index if common is None else common.intersection(frame.index)
    common = common.sort_values()
    if len(common) < 8:
        raise ValueError("fewer than eight common dated observations across assets")
    aligned = {asset: frame.loc[common] for asset, frame in prices.items()}
    return aligned, common


def _trial_result(
    index: int,
    params: Mapping[str, Any],
    status: str,
    feasible: bool | None,
    score: float | None,
    metrics: dict[str, float] | None = None,
    fold_metrics: list[dict[str, Any]] | None = None,
    asset_metrics: dict[str, dict[str, float]] | None = None,
    error: str | None = None,
    warnings: Sequence[str] = (),
) -> Trial:
    return Trial(
        index=index,
        params=dict(params),
        params_key=canonical_config_key(params),
        status=status,
        feasible=feasible,
        score=score,
        metrics=metrics,
        fold_metrics=list(fold_metrics or []),
        asset_metrics=dict(asset_metrics or {}),
        error=error,
        warnings=list(warnings),
    )


def run_experiment(
    config: ExperimentConfig,
    prices_by_asset: Mapping[str, pd.DataFrame],
    store: Any = None,
    progress: Callable[[Trial, int, int], None] | None = None,
) -> ExperimentResult:
    """Run an optimisation experiment and return a complete result record.

    Parameter selection uses only research-data validation folds. The final test period is
    evaluated once after selection. Expected strategy/backtest failures are recorded on the
    trial or experiment without discarding other results. Invalid configurations are
    rejected explicitly; duplicates are never evaluated twice.
    """
    if not isinstance(config, ExperimentConfig):
        raise ValueError("config must be an ExperimentConfig")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None")
    prices, common = _prepare_prices(config, prices_by_asset)
    partition = chronological_partition(common, config.chronology)
    fingerprint = dataset_fingerprint(prices)
    result = ExperimentResult(
        config=config,
        status="running",
        dataset_fingerprint=fingerprint,
        data_periods={
            asset: {
                "start": frame.index[0].isoformat(),
                "end": frame.index[-1].isoformat(),
                "observations": int(len(frame)),
            }
            for asset, frame in prices.items()
        },
        chronology=partition.to_dict(),
        config_hash=config.config_hash,
    )
    if store is not None:
        store.save_experiment(result, include_trials=False)

    trials: list[Trial] = []
    evaluated_keys: set[str] = set()
    rejected: list[dict[str, Any]] = list(result.rejected_configurations)
    evaluated_count = 0
    best_score = -math.inf
    trials_without_improvement = 0
    early_stop_reason = None

    def evaluate_candidate_params(params: Mapping[str, Any]) -> Trial | None:
        nonlocal evaluated_count, best_score, trials_without_improvement, early_stop_reason
        try:
            cleaned = config.search_space.validate(params)
        except SearchSpaceError as exc:
            rejected.append({"params": dict(params), "reason": _failure(exc)})
            return None
        key = canonical_config_key(cleaned)
        if key in evaluated_keys:
            rejected.append({"params": cleaned, "reason": "duplicate configuration"})
            return None
        try:
            failure = constraint_failure(cleaned, config.constraints)
        except SearchSpaceError as exc:
            rejected.append({"params": cleaned, "reason": _failure(exc)})
            return None
        if failure is not None:
            rejected.append({"params": cleaned, "reason": failure})
            return None
        evaluated_keys.add(key)
        index = len(trials)
        try:
            evaluation = evaluate_candidate(
                prices, config.strategy, cleaned, config.backtest, partition.folds
            )
            objective = evaluate_objectives(evaluation["metrics"], config.objectives)
            feasible = bool(objective["feasible"])
            metrics = {name: float(value) for name, value in evaluation["metrics"].items()}
            if feasible:
                trial = _trial_result(
                    index, cleaned, "completed", True, float(objective["score"]),
                    metrics=metrics,
                    fold_metrics=evaluation["fold_metrics"],
                    asset_metrics=evaluation["asset_metrics"],
                )
            else:
                trial = _trial_result(
                    index, cleaned, "infeasible", False, None,
                    metrics=metrics,
                    fold_metrics=evaluation["fold_metrics"],
                    asset_metrics=evaluation["asset_metrics"],
                    warnings=objective["violations"],
                )
        except EXPECTED_EVALUATION_ERRORS as exc:
            trial = _trial_result(
                index, cleaned, "failed", None, None,
                error=_failure(exc),
            )
        trials.append(trial)
        evaluated_count += 1
        if store is not None:
            store.save_trial(config.experiment_id, trial)
        if progress is not None:
            progress(trial, evaluated_count, int(config.budget))
        if trial.status == "completed" and trial.score is not None:
            if trial.score > best_score + 1e-12:
                best_score = trial.score
                trials_without_improvement = 0
            else:
                trials_without_improvement += 1
        elif trial.status in {"failed", "infeasible"}:
            trials_without_improvement += 1
        if (config.early_stop_patience is not None
                and config.algorithm in {"random", "bayesian", "walk_forward"}
                and any(item.status == "completed" for item in trials)
                and trials_without_improvement >= int(config.early_stop_patience)
                and evaluated_count < int(config.budget)):
            early_stop_reason = (
                f"no improvement in best objective score for {trials_without_improvement} "
                "consecutive evaluations (configured patience)"
            )
        return trial

    def should_stop() -> bool:
        return evaluated_count >= int(config.budget) or early_stop_reason is not None

    algorithm = config.algorithm
    if algorithm in {"grid", "walk_forward"}:
        all_grid = config.search_space.grid_configurations()
        if algorithm == "grid" or len(all_grid) <= int(config.budget):
            valid, grid_rejected = valid_grid_candidates(config.search_space, config.constraints)
            rejected.extend(grid_rejected)
            if algorithm == "grid" and len(valid) > int(config.budget):
                raise ValueError(
                    f"grid search has {len(valid)} valid configurations which exceeds budget {config.budget}; "
                    "increase the budget or reduce the search space"
                )
            if algorithm == "walk_forward" and len(all_grid) > int(config.budget):
                sample, sample_rejected = config.search_space.sample_configurations(
                    int(config.budget), config.seed, config.constraints
                )
                rejected.extend(sample_rejected)
                candidates = sample
            else:
                candidates = valid
        else:
            candidates, sample_rejected = config.search_space.sample_configurations(
                int(config.budget), config.seed, config.constraints
            )
            rejected.extend(sample_rejected)
        for candidate in candidates:
            if should_stop():
                break
            evaluate_candidate_params(candidate)
    elif algorithm == "random":
        candidates, sample_rejected = config.search_space.sample_configurations(
            int(config.budget), config.seed, config.constraints
        )
        rejected.extend(sample_rejected)
        if len(candidates) < int(config.budget):
            result.warnings.append(
                f"search space yielded only {len(candidates)} unique valid configurations for budget {config.budget}"
            )
        for candidate in candidates:
            if should_stop():
                break
            evaluate_candidate_params(candidate)
    elif algorithm == "bayesian":
        proposer = BayesianProposer(
            config.search_space, config.constraints, config.seed, int(config.budget)
        )
        if not proposer.pool:
            raise ValueError("search space has no valid configurations for Bayesian optimisation")
        initial_count = min(int(config.budget), max(2, int(config.budget) // 4))
        for candidate in proposer.initial_configurations(initial_count):
            if should_stop():
                break
            evaluate_candidate_params(candidate)
        while not should_stop():
            candidate = proposer.next_configuration([trial.to_dict() for trial in trials], evaluated_keys)
            if candidate is None:
                result.warnings.append("Bayesian candidate pool exhausted before the budget was used")
                break
            before = len(trials)
            evaluate_candidate_params(candidate)
            if len(trials) == before and candidate is not None:
                # Rejected without evaluation (for example a duplicate): mark as seen so the loop advances.
                evaluated_keys.add(canonical_config_key(candidate))
    else:  # pragma: no cover - validated by ExperimentConfig
        raise ValueError(f"unknown algorithm: {algorithm}")

    result.trials = trials
    result.rejected_configurations = rejected
    result.early_stop_reason = early_stop_reason

    feasible_trials = [
        trial for trial in trials
        if trial.status == "completed" and trial.feasible is True and trial.score is not None
    ]
    if not feasible_trials:
        result.status = "failed"
        result.errors.append("no feasible configuration completed during optimisation")
        result.finished_at = datetime.now(timezone.utc).isoformat()
        if store is not None:
            store.save_experiment(result, include_trials=True)
        return result

    selected = sorted(feasible_trials, key=lambda trial: (-float(trial.score), trial.params_key))[0]
    result.selected_params = dict(selected.params)
    result.selected_trial_index = selected.index
    result.validation_metrics = selected.metrics
    result.validation_fold_metrics = selected.fold_metrics
    result.validation_asset_metrics = selected.asset_metrics

    # Nested walk-forward evaluation: each outer fold re-selects on its validation window
    # and is scored on its later test window, all inside the research period.
    if algorithm == "walk_forward":
        research_index = common[common < partition.test_start]
        outer_folds = nested_walk_forward_folds(research_index, config.chronology)
        candidate_pool = []
        seen_pool = set()
        for trial in trials:
            if trial.status in {"completed", "infeasible"}:
                key = trial.params_key
                if key not in seen_pool:
                    seen_pool.add(key)
                    candidate_pool.append(trial.params)
        nested_records = []
        for fold_number, outer in enumerate(outer_folds, start=1):
            selection_fold = FoldSpec(start=outer.validation_start, end=outer.validation_end)
            scored = []
            for params in candidate_pool:
                try:
                    evaluation = evaluate_candidate(
                        prices, config.strategy, params, config.backtest, [selection_fold]
                    )
                    objective = evaluate_objectives(evaluation["metrics"], config.objectives)
                except EXPECTED_EVALUATION_ERRORS as exc:
                    result.warnings.append(
                        f"nested fold {fold_number}: candidate evaluation failed: {_failure(exc)}"
                    )
                    continue
                if objective["feasible"]:
                    scored.append((dict(params), float(objective["score"]), evaluation["metrics"]))
            record = {
                "fold": fold_number,
                "train": {"start": outer.train_start.isoformat(), "end": outer.train_end.isoformat()},
                "validation": {"start": outer.validation_start.isoformat(), "end": outer.validation_end.isoformat()},
                "test": {"start": outer.test_start.isoformat(), "end": outer.test_end.isoformat()},
                "selected_params": None,
                "validation_score": None,
                "validation_metrics": None,
                "test_metrics": None,
                "test_asset_metrics": {},
            }
            if scored:
                chosen_params, chosen_score, chosen_metrics = sorted(
                    scored, key=lambda item: (-item[1], canonical_config_key(item[0]))
                )[0]
                record["selected_params"] = chosen_params
                record["validation_score"] = chosen_score
                record["validation_metrics"] = {
                    name: float(value) for name, value in chosen_metrics.items()
                }
                try:
                    outer_test = evaluate_candidate(
                        prices, config.strategy, chosen_params, config.backtest,
                        [FoldSpec(start=outer.test_start, end=outer.test_end)],
                    )
                    record["test_metrics"] = {
                        name: float(value) for name, value in outer_test["metrics"].items()
                    }
                    record["test_asset_metrics"] = outer_test["asset_metrics"]
                except EXPECTED_EVALUATION_ERRORS as exc:
                    record["error"] = _failure(exc)
                    result.warnings.append(
                        f"nested fold {fold_number}: test evaluation failed: {_failure(exc)}"
                    )
            else:
                result.warnings.append(
                    f"nested fold {fold_number}: no feasible configuration on validation window"
                )
            nested_records.append(record)
        result.nested_walk_forward = nested_records

    # Final held-out test evaluation: one evaluation, after selection has finished.
    test_evaluation = None
    try:
        test_evaluation = evaluate_test_period(
            prices, config.strategy, result.selected_params, config.backtest,
            partition.test_start, partition.test_end,
        )
        result.test_metrics = {
            name: float(value) for name, value in test_evaluation["metrics"].items()
        }
        result.test_asset_metrics = test_evaluation["asset_metrics"]
    except EXPECTED_EVALUATION_ERRORS as exc:
        result.errors.append(f"final test evaluation failed: {_failure(exc)}")

    if config.robustness and test_evaluation is not None:
        try:
            result.robustness = run_robustness_analysis(
                prices, config, result.selected_params, partition,
                validation_metrics=result.validation_metrics,
                test_metrics=result.test_metrics,
                validation_asset_metrics=result.validation_asset_metrics,
                test_asset_metrics=result.test_asset_metrics,
                test_results=test_evaluation["results"],
                nested_walk_forward=result.nested_walk_forward,
            )
            result.warnings.extend(result.robustness.get("warnings", []))
        except EXPECTED_EVALUATION_ERRORS as exc:
            result.warnings.append(f"robustness analysis failed: {_failure(exc)}")
    elif config.robustness and result.nested_walk_forward:
        result.robustness = {
            "parameter_stability": parameter_stability(result.nested_walk_forward)
        }

    result.status = "completed_with_errors" if result.errors else "completed"
    result.finished_at = datetime.now(timezone.utc).isoformat()
    if store is not None:
        store.save_experiment(result, include_trials=True)
    return result


def reproduce_experiment(
    config_or_dict: ExperimentConfig | Mapping[str, Any],
    prices_by_asset: Mapping[str, pd.DataFrame],
) -> ExperimentResult:
    """Re-run an experiment from its stored configuration without persisting a new row."""
    if isinstance(config_or_dict, Mapping):
        config = ExperimentConfig.from_dict(config_or_dict)
    elif isinstance(config_or_dict, ExperimentConfig):
        config = ExperimentConfig.from_dict(config_or_dict.to_dict())
    else:
        raise ValueError("config_or_dict must be an ExperimentConfig or configuration mapping")
    return run_experiment(config, prices_by_asset)
