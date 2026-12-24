"""Baseline comparisons for regression forecast reports."""

import math
from numbers import Real


_LOWER_IS_BETTER = ("mae", "rmse")


def baselines_from_flat_metrics(metrics):
    """Split `baseline_<name>_<metric>` fields into named metric mappings."""
    baselines = {}
    for key, value in metrics.items():
        if not key.startswith("baseline_"):
            continue
        prefix, separator, metric = key.rpartition("_")
        if separator and metric in _LOWER_IS_BETTER:
            baselines.setdefault(prefix[len("baseline_"):], {})[metric] = value
    return baselines


def compare_regression_baselines(model_metrics, baselines):
    """Compare regression error metrics without using them for model selection."""
    comparison = {}
    for baseline_name, baseline_metrics in baselines.items():
        comparison[baseline_name] = {}
        for metric in _LOWER_IS_BETTER:
            model_value = model_metrics.get(metric)
            baseline_value = baseline_metrics.get(metric)
            if (
                not isinstance(model_value, Real)
                or not isinstance(baseline_value, Real)
                or not math.isfinite(float(model_value))
                or not math.isfinite(float(baseline_value))
            ):
                status = "unavailable"
            elif math.isclose(
                float(model_value), float(baseline_value), rel_tol=1e-12, abs_tol=1e-15
            ):
                status = "matches"
            elif model_value > baseline_value:
                status = "underperforms"
            else:
                status = "outperforms"
            comparison[baseline_name][metric] = status
    return comparison


def baseline_comparison_text(comparison):
    """Produce a concise, explicit assessment for human-readable reports."""
    statements = []
    for baseline_name, metrics in comparison.items():
        underperforming = [name.upper() for name, status in metrics.items()
                           if status == "underperforms"]
        outperforming = [name.upper() for name, status in metrics.items()
                         if status == "outperforms"]
        matching = [name.upper() for name, status in metrics.items() if status == "matches"]
        if underperforming:
            statements.append(
                f"underperforms {baseline_name} on {', '.join(underperforming)}"
            )
        if outperforming:
            statements.append(f"outperforms {baseline_name} on {', '.join(outperforming)}")
        if matching:
            statements.append(f"matches {baseline_name} on {', '.join(matching)}")
    return "; ".join(statements) if statements else "baseline comparison unavailable"
