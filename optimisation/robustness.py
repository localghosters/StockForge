"""Robustness and sensitivity analysis reusing existing backtests and statistical helpers."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from backtesting.execution import ExecutionCostModel
from optimisation.chronology import ChronologicalPartition
from optimisation.evaluation import (
    BacktestSettings,
    FoldSpec,
    evaluate_candidate,
    evaluate_period,
)
from optimisation.objectives import METRIC_NAMES, strategy_metrics
from optimisation.space import canonical_config_key, constraint_failure


EXPECTED_ANALYSIS_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError)


def _failure(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _primary_objective(config) -> str:
    return config.objectives[0].metric


def _neighbor_values(spec, selected_value) -> list[Any]:
    values = list(spec.grid_values())
    if spec.kind == "choice":
        try:
            index = values.index(selected_value)
        except ValueError:
            return []
    elif spec.kind == "int":
        try:
            index = [int(value) for value in values].index(int(selected_value))
        except ValueError:
            return []
    else:
        try:
            index = int(np.argmin([abs(float(value) - float(selected_value)) for value in values]))
        except (TypeError, ValueError):
            return []
    neighbors = []
    for offset in (-1, 1):
        position = index + offset
        if 0 <= position < len(values):
            neighbors.append(values[position])
    return neighbors


def parameter_sensitivity(
    prices_by_asset: Mapping[str, pd.DataFrame],
    config,
    selected_params: Mapping[str, Any],
    partition: ChronologicalPartition,
    base_metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Perturb each selected parameter to its adjacent allowed values on validation folds."""
    primary = _primary_objective(config)
    if base_metrics is None:
        base_metrics = evaluate_candidate(
            prices_by_asset, config.strategy, selected_params, config.backtest, partition.folds
        )["metrics"]
    base_value = float(base_metrics[primary])
    rows = []
    summary: dict[str, float] = {}
    warnings = []
    for spec in config.search_space.parameters:
        if spec.name not in selected_params:
            continue
        deltas = []
        for value in _neighbor_values(spec, selected_params[spec.name]):
            candidate = dict(selected_params)
            candidate[spec.name] = value
            try:
                cleaned = config.search_space.validate(candidate)
            except ValueError as exc:
                rows.append({
                    "parameter": spec.name, "value": value, "status": "rejected",
                    "reason": _failure(exc),
                })
                continue
            failure = constraint_failure(cleaned, config.constraints)
            if failure is not None:
                rows.append({
                    "parameter": spec.name, "value": value, "status": "rejected",
                    "reason": failure,
                })
                continue
            try:
                metrics = evaluate_candidate(
                    prices_by_asset, config.strategy, cleaned, config.backtest, partition.folds
                )["metrics"]
            except EXPECTED_ANALYSIS_ERRORS as exc:
                rows.append({
                    "parameter": spec.name, "value": value, "status": "failed",
                    "reason": _failure(exc),
                })
                warnings.append(f"sensitivity {spec.name}={value}: {_failure(exc)}")
                continue
            delta = float(metrics[primary]) - base_value
            deltas.append(abs(delta))
            rows.append({
                "parameter": spec.name,
                "value": value,
                "status": "completed",
                "params": cleaned,
                "primary_metric": primary,
                "primary_value": float(metrics[primary]),
                "delta_primary": delta,
                "sharpe": float(metrics.get("sharpe", float("nan"))),
                "max_drawdown": float(metrics.get("max_drawdown", float("nan"))),
                "turnover": float(metrics.get("turnover", float("nan"))),
            })
        summary[spec.name] = float(max(deltas)) if deltas else 0.0
    ranking = sorted(summary, key=lambda name: (-summary[name], name))
    return {
        "evaluation_period": "validation_folds",
        "primary_metric": primary,
        "base_value": base_value,
        "rows": rows,
        "max_abs_delta": summary,
        "ranking": ranking,
        "note": "Adjacent values only. Small deltas suggest less dependence on an exact parameter value.",
        "warnings": warnings,
    }


def cost_sensitivity(
    prices_by_asset: Mapping[str, pd.DataFrame],
    config,
    selected_params: Mapping[str, Any],
    partition: ChronologicalPartition,
    multipliers: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 3.0),
) -> list[dict[str, Any]]:
    """Re-run the selected configuration on the final test period at different fee levels."""
    test_fold = FoldSpec(start=partition.test_start, end=partition.test_end)
    rows = []
    for multiplier in multipliers:
        try:
            fee = float(config.backtest.fee_rate) * float(multiplier)
            settings = replace(config.backtest, fee_rate=fee, execution_cost=None)
            metrics = evaluate_candidate(
                prices_by_asset, config.strategy, selected_params, settings, [test_fold]
            )["metrics"]
            rows.append({
                "multiplier": float(multiplier), "fee_rate": fee, "status": "completed",
                "sharpe": float(metrics["sharpe"]),
                "total_return": float(metrics["total_return"]),
                "max_drawdown": float(metrics["max_drawdown"]),
                "turnover": float(metrics["turnover"]),
                "transaction_cost": float(metrics["transaction_cost"]),
            })
        except EXPECTED_ANALYSIS_ERRORS as exc:
            rows.append({
                "multiplier": float(multiplier), "fee_rate": float(multiplier) * float(config.backtest.fee_rate),
                "status": "failed", "reason": _failure(exc),
            })
    return rows


def slippage_sensitivity(
    prices_by_asset: Mapping[str, pd.DataFrame],
    config,
    selected_params: Mapping[str, Any],
    partition: ChronologicalPartition,
    slippage_bps: Sequence[float] = (0.0, 5.0, 10.0, 25.0),
) -> list[dict[str, Any]]:
    """Re-run on the final test period with explicit commission and slippage assumptions.

    When the experiment has no execution-cost model, ``fee_rate`` becomes an equivalent
    percentage commission and ``slippage_bps`` is added through ``ExecutionCostModel``.
    Existing spread/impact settings are retained if a cost model was configured.
    """
    test_fold = FoldSpec(start=partition.test_start, end=partition.test_end)
    base_cost = config.backtest.execution_cost
    commission = float(base_cost.commission_percent) if base_cost is not None else float(config.backtest.fee_rate)
    rows = []
    for bps in slippage_bps:
        try:
            if base_cost is not None:
                cost_model = replace(base_cost, slippage_bps=float(bps))
            else:
                cost_model = ExecutionCostModel(
                    commission_percent=commission,
                    slippage_bps=float(bps),
                )
            settings = replace(config.backtest, fee_rate=0.0, execution_cost=cost_model)
            metrics = evaluate_candidate(
                prices_by_asset, config.strategy, selected_params, settings, [test_fold]
            )["metrics"]
            rows.append({
                "slippage_bps": float(bps), "status": "completed",
                "sharpe": float(metrics["sharpe"]),
                "total_return": float(metrics["total_return"]),
                "max_drawdown": float(metrics["max_drawdown"]),
                "turnover": float(metrics["turnover"]),
                "transaction_cost": float(metrics["transaction_cost"]),
            })
        except EXPECTED_ANALYSIS_ERRORS as exc:
            rows.append({"slippage_bps": float(bps), "status": "failed", "reason": _failure(exc)})
    return rows


def period_comparison(
    test_results: Mapping[str, pd.DataFrame],
    config,
    max_periods: int = 8,
) -> list[dict[str, Any]]:
    """Compare selected-strategy performance across calendar years (or test halves)."""
    if not test_results:
        return []
    rows = []
    common_index = None
    for frame in test_results.values():
        common_index = frame.index if common_index is None else common_index.intersection(frame.index)
    common_index = common_index.sort_values()
    if len(common_index) == 0:
        return []
    years = sorted({ts.year for ts in common_index})
    if len(years) >= 2:
        groups = [(str(year), common_index[common_index.year == year]) for year in years]
    else:
        midpoint = max(1, len(common_index) // 2)
        groups = [
            ("first_half", common_index[:midpoint]),
            ("second_half", common_index[midpoint:]),
        ]
    if len(groups) > max_periods:
        groups = groups[-max_periods:]
    for label, index in groups:
        if len(index) < 2:
            continue
        metric_rows = []
        try:
            for asset in sorted(test_results):
                frame = test_results[asset]
                segment = frame.loc[index]
                equity = 1.0 * (1 + segment["strategy_return"].fillna(0)).cumprod()
                segment = segment.copy()
                segment["equity"] = equity
                metric_rows.append(strategy_metrics(
                    segment,
                    fee_rate=float(config.backtest.fee_rate),
                    risk_free_rate=float(config.backtest.cash_rate),
                ))
        except EXPECTED_ANALYSIS_ERRORS:
            continue
        metric_rows = [
            {key: float(value) for key, value in row.items() if isinstance(value, (int, float))}
            for row in metric_rows
        ]
        aggregate = {
            name: float(np.mean([row[name] for row in metric_rows if name in row]))
            for name in sorted({name for row in metric_rows for name in row})
        }
        rows.append({
            "period": label,
            "start": pd.Timestamp(index[0]).isoformat(),
            "end": pd.Timestamp(index[-1]).isoformat(),
            "observations": int(len(index)),
            "metrics": aggregate,
        })
    return rows


def _combined_returns(test_results: Mapping[str, pd.DataFrame]) -> pd.Series:
    series = {
        asset: frame["strategy_return"].fillna(0.0).astype(float)
        for asset, frame in test_results.items()
    }
    aligned = pd.concat(series, axis=1, join="inner").dropna(how="any")
    if aligned.empty:
        return pd.Series(dtype=float)
    return aligned.mean(axis=1)


def portfolio_context(test_results: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Equal-weight portfolio view of the selected strategy across the selected assets."""
    if not test_results:
        return {"available": False, "reason": "no test results"}
    aligned = pd.concat(
        {asset: frame["strategy_return"].fillna(0.0).astype(float) for asset, frame in test_results.items()},
        axis=1,
        join="inner",
    ).dropna(how="any")
    if aligned.empty or len(aligned) < 2:
        return {"available": False, "reason": "insufficient aligned observations"}
    from portfolio.risk import analyze_portfolio

    combined = aligned.mean(axis=1)
    weights = {asset: 1.0 / aligned.shape[1] for asset in aligned.columns}
    risk = analyze_portfolio(
        combined,
        weights=weights,
        asset_returns=aligned,
        periods_per_year=252,
    )
    risk = {
        key: value for key, value in risk.items()
        if key not in {"risk_contributions", "correlation"}
    }
    risk_contributions = analyze_portfolio(
        combined, weights=weights, asset_returns=aligned, periods_per_year=252,
    ).get("risk_contributions")
    if risk_contributions is not None:
        risk["risk_contributions"] = risk_contributions.round(8).to_dict(orient="index")
    correlation = aligned.corr()
    if aligned.shape[1] > 1:
        values = correlation.to_numpy(dtype=float)[~np.eye(len(correlation), dtype=bool)]
        average_corr = float(np.nanmean(values)) if np.isfinite(values).any() else None
        max_abs_corr = float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else None
    else:
        average_corr = None
        max_abs_corr = None
    return {
        "available": True,
        "method": "equal_weight average of aligned per-asset strategy returns",
        "asset_count": int(aligned.shape[1]),
        "observations": int(len(aligned)),
        "weights": weights,
        "metrics": risk,
        "correlation": correlation.round(6).to_dict(),
        "average_pairwise_correlation": average_corr,
        "max_abs_pairwise_correlation": max_abs_corr,
        "note": "Descriptive historical portfolio context, not a forecast.",
    }


def out_of_sample_degradation(
    validation_metrics: Mapping[str, float],
    test_metrics: Mapping[str, float],
) -> dict[str, Any]:
    """Compare validation and final-test metrics side by side without hiding declines."""
    comparison = {}
    for name in sorted(set(validation_metrics).intersection(test_metrics)):
        if name not in METRIC_NAMES and not name.startswith(("fold_", "positive_")):
            continue
        validation_value = float(validation_metrics[name])
        test_value = float(test_metrics[name])
        if not (math.isfinite(validation_value) and math.isfinite(test_value)):
            continue
        comparison[name] = {
            "validation": validation_value,
            "test": test_value,
            "delta": test_value - validation_value,
            "relative_change": (
                (test_value - validation_value) / abs(validation_value)
                if abs(validation_value) > 1e-12 else None
            ),
        }
    return {
        "metrics": comparison,
        "note": "Validation metrics come from optimisation windows; test metrics are held out. "
                "A decline is expected from selection bias and should not be hidden.",
    }


def bootstrap_uncertainty(
    test_results: Mapping[str, pd.DataFrame],
    seed: int,
    n_samples: int = 300,
) -> dict[str, Any]:
    """Reuse the existing block-bootstrap helper on final-test strategy returns."""
    from research.validation import bootstrap_sharpe_ci

    combined = _combined_returns(test_results)
    if len(combined) < 10:
        return {"available": False, "reason": "fewer than ten test observations"}
    block_size = int(max(1, min(20, len(combined) // 4)))
    result = bootstrap_sharpe_ci(
        combined,
        block_size=block_size,
        n_samples=int(n_samples),
        confidence=0.95,
        seed=int(seed),
    )
    result["available"] = True
    result["series"] = "equal-weight average of strategy returns" if len(test_results) > 1 else "strategy returns"
    result["note"] = "Historical sampling uncertainty only; assumes the bootstrap is representative."
    return result


def cross_asset_consistency(
    validation_asset_metrics: Mapping[str, Mapping[str, float]],
    test_asset_metrics: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    def summarise(asset_metrics):
        sharpes = [float(row["sharpe"]) for row in asset_metrics.values() if "sharpe" in row]
        if not sharpes:
            return {}
        return {
            "assets": len(sharpes),
            "mean_sharpe": float(np.mean(sharpes)),
            "min_sharpe": float(np.min(sharpes)),
            "max_sharpe": float(np.max(sharpes)),
            "sharpe_std": float(np.std(sharpes, ddof=0)),
            "positive_assets": int(sum(value > 0 for value in sharpes)),
        }

    return {
        "validation": summarise(validation_asset_metrics),
        "test": summarise(test_asset_metrics),
        "validation_asset_metrics": {k: dict(v) for k, v in validation_asset_metrics.items()},
        "test_asset_metrics": {k: dict(v) for k, v in test_asset_metrics.items()},
    }


def parameter_stability(nested_walk_forward: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    selections = [
        fold.get("selected_params") for fold in nested_walk_forward
        if isinstance(fold.get("selected_params"), Mapping)
    ]
    counts: dict[str, int] = {}
    for params in selections:
        key = canonical_config_key(params)
        counts[key] = counts.get(key, 0) + 1
    folds = len(nested_walk_forward)
    if not selections:
        return {"folds": 0, "available": False}
    most_common_key = max(counts, key=lambda key: (counts[key], key))
    return {
        "folds": int(folds),
        "available": True,
        "distinct_selected_configurations": len(counts),
        "selection_counts": counts,
        "most_common_params_key": most_common_key,
        "most_common_fraction": float(counts[most_common_key] / folds),
        "note": "Parameter choices re-selected on each outer validation fold.",
    }


def run_robustness_analysis(
    prices_by_asset: Mapping[str, pd.DataFrame],
    config,
    selected_params: Mapping[str, Any],
    partition: ChronologicalPartition,
    validation_metrics: Mapping[str, float],
    test_metrics: Mapping[str, float],
    validation_asset_metrics: Mapping[str, Mapping[str, float]],
    test_asset_metrics: Mapping[str, Mapping[str, float]],
    test_results: Mapping[str, pd.DataFrame],
    nested_walk_forward: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    warnings: list[str] = []
    robustness: dict[str, Any] = {
        "assumptions": {
            "parameter_sensitivity": "adjacent allowed parameter values scored on validation folds",
            "cost_and_slippage_sensitivity": "selected configuration scored on the final test period",
            "period_comparison": "calendar-year segments of the final test period",
            "portfolio_context": "equal-weight average of strategy returns across experiment assets",
            "final_test_used_for_selection": False,
        },
        "warnings": warnings,
    }
    try:
        robustness["parameter_sensitivity"] = parameter_sensitivity(
            prices_by_asset, config, selected_params, partition, base_metrics=validation_metrics
        )
        warnings.extend(robustness["parameter_sensitivity"].get("warnings", []))
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"parameter sensitivity failed: {_failure(exc)}")
        robustness["parameter_sensitivity"] = {"error": _failure(exc)}
    try:
        robustness["cost_sensitivity"] = cost_sensitivity(
            prices_by_asset, config, selected_params, partition
        )
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"cost sensitivity failed: {_failure(exc)}")
        robustness["cost_sensitivity"] = {"error": _failure(exc)}
    try:
        robustness["slippage_sensitivity"] = slippage_sensitivity(
            prices_by_asset, config, selected_params, partition
        )
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"slippage sensitivity failed: {_failure(exc)}")
        robustness["slippage_sensitivity"] = {"error": _failure(exc)}
    try:
        robustness["period_comparison"] = period_comparison(test_results, config)
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"period comparison failed: {_failure(exc)}")
        robustness["period_comparison"] = {"error": _failure(exc)}
    try:
        robustness["bootstrap_uncertainty"] = bootstrap_uncertainty(test_results, config.seed)
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"bootstrap uncertainty failed: {_failure(exc)}")
        robustness["bootstrap_uncertainty"] = {"error": _failure(exc)}
    try:
        robustness["portfolio_context"] = portfolio_context(test_results)
    except EXPECTED_ANALYSIS_ERRORS as exc:
        warnings.append(f"portfolio context failed: {_failure(exc)}")
        robustness["portfolio_context"] = {"error": _failure(exc)}
    robustness["cross_asset_consistency"] = cross_asset_consistency(
        validation_asset_metrics, test_asset_metrics
    )
    robustness["out_of_sample_degradation"] = out_of_sample_degradation(
        validation_metrics, test_metrics
    )
    if nested_walk_forward:
        robustness["parameter_stability"] = parameter_stability(nested_walk_forward)
    return robustness
