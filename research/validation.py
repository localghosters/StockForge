"""Chronological strategy validation, statistical uncertainty, and reproducible reports."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from reporting.migrations import normalize_report
from reporting.models import ReportModel
from reporting.serialization import export_report


@dataclass(frozen=True)
class WalkForwardStrategyConfig:
    train_size: int
    validation_size: int = 0
    test_size: int = 1
    step_size: int = 1
    expanding: bool = True
    embargo: int = 0

    def __post_init__(self):
        for name, value in (
            ("train_size", self.train_size),
            ("validation_size", self.validation_size),
            ("test_size", self.test_size),
            ("step_size", self.step_size),
            ("embargo", self.embargo),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.train_size < 2:
            raise ValueError("train_size must be at least 2")
        if self.validation_size < 0 or self.test_size < 1 or self.step_size < 1 or self.embargo < 0:
            raise ValueError("validation_size and embargo must be nonnegative; test_size and step_size must be positive")


def walk_forward_strategy_splits(index, config):
    """Yield chronological (train, validation, test) slices."""
    if not isinstance(index, pd.Index) or len(index) == 0:
        raise ValueError("index must be a non-empty pandas Index")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("walk-forward index must be unique and sorted")
    if not isinstance(config, WalkForwardStrategyConfig):
        raise ValueError("config must be a WalkForwardStrategyConfig")

    start = 0
    while True:
        train_end = start + config.train_size
        validation_start = train_end + config.embargo
        validation_end = validation_start + config.validation_size
        test_start = validation_end
        test_end = test_start + config.test_size
        if test_end > len(index):
            break
        if config.expanding:
            train = index[:train_end]
        else:
            train = index[start:train_end]
        validation = index[validation_start:validation_end] if config.validation_size else index[:0]
        yield train, validation, index[test_start:test_end]
        start += config.step_size


def walk_forward_strategy_validation(
    index,
    config,
    parameter_grid,
    validation_evaluator,
    test_evaluator,
    benchmark_evaluator=None,
    selection_metric="sharpe",
    maximize=True,
):
    """Choose parameters on past validation data only, then evaluate untouched test data.

    Every evaluator receives ``(period, parameters)``. ``validation_evaluator`` must return
    a mapping of metrics; ``test_evaluator`` must return the fold metrics. Selection never
    inspects test observations.
    """
    if not isinstance(parameter_grid, Sequence) or isinstance(parameter_grid, (str, bytes)):
        raise ValueError("parameter_grid must be a non-empty sequence of mappings")
    if not parameter_grid:
        raise ValueError("parameter_grid must be non-empty")
    if not callable(validation_evaluator) or not callable(test_evaluator):
        raise ValueError("validation and test evaluators must be callable")
    if benchmark_evaluator is not None and not callable(benchmark_evaluator):
        raise ValueError("benchmark_evaluator must be callable")

    fold_records = []
    for train, validation, test in walk_forward_strategy_splits(index, config):
        if len(train) < config.train_size:
            raise ValueError("fold training period is shorter than configured")

        selection_period = validation if config.validation_size else train
        candidates = []
        for params in parameter_grid:
            if not isinstance(params, Mapping):
                raise ValueError("parameter_grid entries must be mappings")
            metrics = validation_evaluator(selection_period, dict(params))
            if not isinstance(metrics, Mapping) or selection_metric not in metrics:
                raise ValueError(f"validation evaluator must return metric {selection_metric!r}")
            raw_score = metrics[selection_metric]
            score = -np.inf if raw_score is None else float(raw_score)
            candidates.append((dict(params), score, dict(metrics)))
        finite = [(params, score, metrics) for params, score, metrics in candidates if np.isfinite(score)]
        if not finite:
            raise ValueError("no parameter candidate produced a finite selection metric")
        chosen_params, chosen_score, selection_metrics = (
            max(finite, key=lambda item: item[1]) if maximize
            else min(finite, key=lambda item: item[1])
        )

        test_metrics = test_evaluator(test, chosen_params)
        if not isinstance(test_metrics, Mapping):
            raise ValueError("test evaluator must return a mapping")
        benchmark_metrics = (
            dict(benchmark_evaluator(test))
            if benchmark_evaluator is not None else {}
        )
        fold_records.append({
            "fold": len(fold_records) + 1,
            "training": {"start": train[0], "end": train[-1], "observations": len(train)},
            "validation": {
                "start": validation[0] if len(validation) else None,
                "end": validation[-1] if len(validation) else None,
                "observations": len(validation),
            },
            "testing": {"start": test[0], "end": test[-1], "observations": len(test)},
            "parameters": chosen_params,
            "selection_metric": selection_metric,
            "selection_score": chosen_score,
            "selection_metrics": selection_metrics,
            "return_metrics": dict(test_metrics),
            "risk_metrics": dict(test_metrics),
            "benchmark_metrics": benchmark_metrics,
            "warnings": [],
        })

    if not fold_records:
        raise ValueError("walk-forward configuration produced no folds")
    aggregate = _aggregate_numeric_metrics(fold_records)
    return {
        "config": {
            "train_size": config.train_size,
            "validation_size": config.validation_size,
            "test_size": config.test_size,
            "step_size": config.step_size,
            "expanding": config.expanding,
            "embargo": config.embargo,
        },
        "folds": fold_records,
        "aggregate": aggregate,
    }


def _aggregate_numeric_metrics(folds):
    names = sorted({
        name
        for fold in folds
        for name, value in fold["return_metrics"].items()
        if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value)
    })
    return {
        name: float(np.mean([
            float(fold["return_metrics"][name])
            for fold in folds
            if isinstance(fold["return_metrics"].get(name), (int, float, np.integer, np.floating))
            and np.isfinite(fold["return_metrics"][name])
        ]))
        for name in names
    }


def block_bootstrap(values, block_size=20, n_samples=1000, seed=42):
    """Circular moving-block bootstrap; returns a (n_samples, n) array."""
    array = np.asarray(values, dtype=float).reshape(-1)
    if len(array) == 0:
        raise ValueError("values must be non-empty")
    if not np.isfinite(array).all():
        raise ValueError("values must be finite")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    rng = np.random.default_rng(seed)
    n = len(array)
    block_size = int(block_size)
    result = np.empty((int(n_samples), n), dtype=float)
    for sample in range(int(n_samples)):
        starts = rng.integers(0, n, size=int(np.ceil(n / block_size)))
        pieces = []
        for start in starts:
            positions = (start + np.arange(block_size)) % n
            pieces.append(array[positions])
        result[sample] = np.concatenate(pieces)[:n]
    return result


def percentile_ci(samples, confidence=0.95):
    samples = np.asarray(samples, dtype=float).reshape(-1)
    if len(samples) == 0 or not np.isfinite(samples).all():
        raise ValueError("samples must be non-empty and finite")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    alpha = (1 - confidence) / 2
    return tuple(float(value) for value in np.quantile(samples, [alpha, 1 - alpha]))


def bootstrap_sharpe_ci(
    returns,
    block_size=20,
    n_samples=1000,
    confidence=0.95,
    seed=42,
    periods_per_year=252,
):
    """Block-bootstrap annualized Sharpe confidence interval."""
    series = pd.Series(returns, dtype=float).dropna()
    if len(series) < 2:
        raise ValueError("returns require at least two observations")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("returns must be finite")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    samples = block_bootstrap(series.to_numpy(), block_size, n_samples, seed)
    sharpes = []
    for sample in samples:
        std = float(np.std(sample, ddof=1))
        value = float(np.mean(sample) / std * np.sqrt(periods_per_year)) if std > 0 else 0.0
        sharpes.append(value)
    observed = float(series.mean() / series.std(ddof=1) * np.sqrt(periods_per_year)) if series.std(ddof=1) > 0 else 0.0
    return {
        "observed": observed,
        "confidence": confidence,
        "ci": percentile_ci(sharpes, confidence),
        "block_size": int(block_size),
        "n_samples": int(n_samples),
        "method": "circular-moving-block-bootstrap",
    }


def bootstrap_drawdown_distribution(
    returns,
    block_size=20,
    n_samples=1000,
    confidence=0.95,
    seed=42,
):
    """Circular moving-block bootstrap of maximum compounded-equity drawdown."""
    series = pd.Series(returns, dtype=float).dropna()
    if len(series) < 2:
        raise ValueError("returns require at least two observations")
    if not np.isfinite(series.to_numpy()).all() or (series < -1).any():
        raise ValueError("returns must be finite and at least -100%")
    samples = block_bootstrap(series.to_numpy(), block_size, n_samples, seed)
    drawdowns = []
    for sample in samples:
        equity = np.cumprod(1 + sample)
        drawdowns.append(float(np.min(equity / np.maximum.accumulate(equity) - 1)))
    observed_equity = np.cumprod(1 + series.to_numpy())
    observed = float(np.min(observed_equity / np.maximum.accumulate(observed_equity) - 1))
    return {
        "observed": observed,
        "confidence": confidence,
        "ci": percentile_ci(drawdowns, confidence),
        "mean": float(np.mean(drawdowns)),
        "worst": float(np.min(drawdowns)),
        "block_size": int(block_size),
        "n_samples": int(n_samples),
        "method": "circular-moving-block-bootstrap",
    }


def paired_strategy_comparison(
    strategy_a,
    strategy_b,
    block_size=20,
    n_samples=1000,
    confidence=0.95,
    seed=42,
):
    """Paired circular moving-block bootstrap of the A-minus-B return difference."""
    a = pd.Series(strategy_a, dtype=float).dropna()
    b = pd.Series(strategy_b, dtype=float).dropna()
    common = pd.concat([a, b], axis=1, join="inner").dropna()
    if common.empty:
        raise ValueError("strategy return series have no aligned observations")
    common.columns = ["a", "b"]
    if not np.isfinite(common.to_numpy()).all():
        raise ValueError("strategy returns must be finite")
    difference = common["a"].to_numpy() - common["b"].to_numpy()
    bootstrap = block_bootstrap(difference, block_size, n_samples, seed)
    means = bootstrap.mean(axis=1)
    lower, upper = percentile_ci(means, confidence)
    observed = float(difference.mean())
    fraction_below_zero = float(np.mean(means < 0))
    fraction_above_zero = float(np.mean(means > 0))
    return {
        "observed_mean_difference": observed,
        "confidence": confidence,
        "ci": (lower, upper),
        "bootstrap_probability_below_zero": fraction_below_zero,
        "bootstrap_probability_above_zero": fraction_above_zero,
        "two_sided_bootstrap_note": "Bootstrap proportion is descriptive, not a calibrated p-value.",
        "n_samples": int(n_samples),
        "block_size": int(block_size),
        "method": "circular-moving-block-bootstrap",
    }


def deflated_sharpe_ratio(
    observed_sharpe,
    returns,
    number_of_trials,
    periods_per_year=252,
):
    """Estimate the probability an annualized Sharpe exceeds the trial-adjusted null.

    The expected maximum is approximated from standard-normal order statistics and
    scaled by the annualized Sharpe standard error. Returns supply the sample
    skewness and excess kurtosis used in the standard-error approximation. This
    descriptive probability assumes independent, approximately normal trial errors;
    it is not a calibrated p-value and does not correct data leakage or dependence.
    """
    returns = pd.Series(returns, dtype=float).dropna()
    if len(returns) < 3:
        raise ValueError("returns require at least three observations")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("returns must be finite")
    if isinstance(number_of_trials, (bool, np.bool_)) or not isinstance(
        number_of_trials, (int, np.integer)
    ) or number_of_trials < 1:
        raise ValueError("number_of_trials must be a positive integer")
    try:
        observed_sharpe = float(observed_sharpe)
        periods_per_year = float(periods_per_year)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("observed_sharpe and periods_per_year must be numeric") from exc
    if not np.isfinite(observed_sharpe):
        raise ValueError("observed_sharpe must be finite")
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    n = len(returns)
    std = float(returns.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("returns must have finite, nonzero variance")
    gamma = 0.5772156649015329
    m = int(number_of_trials)
    from scipy.stats import norm
    if m == 1:
        expected_max_standard_normal = 0.0
    else:
        if m > int(np.finfo(float).max):
            raise ValueError("number_of_trials is too large for numerical evaluation")
        tail_probability = 1.0 / float(m)
        expected_max_standard_normal = (
            (1 - gamma) * norm.isf(tail_probability)
            + gamma * norm.isf(tail_probability / np.e)
        )
    daily_sharpe = float(returns.mean() / std)
    skew = float(returns.skew())
    excess_kurtosis = float(returns.kurtosis())
    variance_factor = (
        1 - skew * daily_sharpe
        + (excess_kurtosis - 1) * daily_sharpe ** 2 / 4
    )
    if not np.isfinite(variance_factor) or variance_factor <= 0:
        raise ValueError("returns do not yield a finite positive Sharpe variance estimate")
    standard_error = float(np.sqrt(periods_per_year * variance_factor / n))
    if not np.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("Sharpe standard error is not finite and positive")
    expected_max = float(expected_max_standard_normal * standard_error)
    with np.errstate(over="ignore", invalid="ignore"):
        score = (observed_sharpe - expected_max) / standard_error
    probability = float(norm.cdf(score))
    return {
        "observed_annualized_sharpe": observed_sharpe,
        "number_of_trials": m,
        "expected_max_sharpe": float(expected_max),
        "sharpe_standard_error": float(standard_error),
        "deflated_sharpe_probability": probability,
        "assumptions": (
            "Approximate probability that the observed annualized Sharpe exceeds the "
            "trial-adjusted null; assumes independent, approximately normal trial errors "
            "and an accurate trial count."
        ),
    }


def parameter_sensitivity(parameter_grid, evaluator, metric="return"):
    """Evaluate each declared parameter set once; never rank or promote it."""
    if not isinstance(parameter_grid, Iterable) or isinstance(parameter_grid, (str, bytes)):
        raise ValueError("parameter_grid must be iterable")
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    rows = []
    for params in parameter_grid:
        if not isinstance(params, Mapping):
            raise ValueError("parameter_grid entries must be mappings")
        result = evaluator(dict(params))
        if not isinstance(result, Mapping):
            raise ValueError("evaluator must return a mapping")
        rows.append({"parameters": dict(params), **dict(result)})
    if not rows:
        raise ValueError("parameter_grid must contain at least one parameter set")
    return {"metric": metric, "rows": rows}


def cost_sensitivity(evaluator, fee_rates):
    """Repeat a backtest at explicit commission assumptions."""
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    rows = []
    for fee in fee_rates:
        fee = float(fee)
        if not np.isfinite(fee) or fee < 0:
            raise ValueError("fee rates must be finite and nonnegative")
        metrics = evaluator(fee)
        if not isinstance(metrics, Mapping):
            raise ValueError("cost evaluator must return a mapping")
        rows.append({"fee_rate": fee, **dict(metrics)})
    return {"rows": rows}


def slippage_sensitivity(evaluator, slippage_bps):
    """Repeat an evaluator at explicit one-way slippage assumptions."""
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    rows = []
    for bps in slippage_bps:
        bps = float(bps)
        if not np.isfinite(bps) or bps < 0:
            raise ValueError("slippage bps must be finite and nonnegative")
        metrics = evaluator(bps)
        if not isinstance(metrics, Mapping):
            raise ValueError("slippage evaluator must return a mapping")
        rows.append({"slippage_bps": bps, **dict(metrics)})
    return {"rows": rows}


def make_research_report(
    strategy_config,
    data_period,
    assets,
    execution_assumptions,
    costs,
    benchmark,
    performance,
    risk,
    validation,
    robustness,
    warnings=None,
):
    """Create a machine-readable report containing all assumptions and results."""
    legacy = {
        "strategy_config": strategy_config,
        "data_period": data_period,
        "assets": list(assets),
        "execution_assumptions": execution_assumptions,
        "costs": costs,
        "benchmark": benchmark,
        "performance": performance,
        "risk": risk,
        "validation": validation,
        "robustness": robustness,
        "warnings": list(warnings or []),
        "limitations": [
            "Historical and synthetic results are not evidence of future profitability.",
            "Daily OHLCV simulation does not reproduce market microstructure.",
        ],
    }
    return ReportModel(
        report_type="StockForge chronological validation report",
        sections={
            "strategy": strategy_config,
            "data": {"period": data_period, "assets": list(assets)},
            "execution": execution_assumptions,
            "costs": costs,
            "benchmark": benchmark,
            "performance": performance,
            "risk": risk,
            "validation": validation,
            "robustness": robustness,
        },
        metadata={"assets": list(assets), "data_period": data_period},
        warnings=legacy["warnings"],
        limitations=legacy["limitations"],
        extensions=legacy,
    ).to_dict()


def export_research_report(report, path):
    """Write a reproducible JSON report and return the resolved path."""
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    normalized = normalize_report(report)
    return export_report(normalized, path, format="json")


def render_research_report_markdown(report):
    """Render a human-readable snapshot of a structured research report."""
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    if report.get("report_schema") is not None:
        normalized = normalize_report(report)
        report = {**normalized, **dict(report)}
    else:
        report = normalize_report(report)
    lines = [
        "# StockForge Research Report",
        "",
        "## Strategy configuration",
        f"```json\n{json.dumps(report.get('strategy_config', {}), indent=2, sort_keys=True, default=str)}\n```",
        "",
        "## Data",
        f"- Assets: {', '.join(map(str, report.get('assets', [])))}",
        f"- Period: {report.get('data_period', {})}",
        "",
        "## Execution and costs",
        f"```json\n{json.dumps(report.get('execution_assumptions', {}), indent=2, sort_keys=True, default=str)}\n```",
        f"```json\n{json.dumps(report.get('costs', {}), indent=2, sort_keys=True, default=str)}\n```",
        "",
        "## Performance and risk",
        f"```json\n{json.dumps(report.get('performance', {}), indent=2, sort_keys=True, default=str)}\n```",
        f"```json\n{json.dumps(report.get('risk', {}), indent=2, sort_keys=True, default=str)}\n```",
        "",
        "## Validation and robustness",
        f"```json\n{json.dumps(report.get('validation', {}), indent=2, sort_keys=True, default=str)}\n```",
        f"```json\n{json.dumps(report.get('robustness', {}), indent=2, sort_keys=True, default=str)}\n```",
        "",
        "## Warnings and limitations",
    ]
    lines.extend(f"- {warning}" for warning in report.get("warnings", []))
    lines.extend(f"- {limitation}" for limitation in report.get("limitations", []))
    lines.extend([
        "",
        "Historical and simulated results are not evidence of future profitability.",
    ])
    return "\n".join(lines) + "\n"
