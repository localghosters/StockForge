"""Baseline comparisons for regression forecast reports."""

import math
from numbers import Real


_LOWER_IS_BETTER = ("mae", "rmse")


def _finite_metric(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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
            model_value = _finite_metric(model_metrics.get(metric))
            baseline_value = _finite_metric(baseline_metrics.get(metric))
            if (
                model_value is None or baseline_value is None
                or model_value < 0 or baseline_value < 0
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
        unavailable = [name.upper() for name, status in metrics.items()
                       if status == "unavailable"]
        if underperforming:
            statements.append(
                f"underperforms {baseline_name} on {', '.join(underperforming)}"
            )
        if outperforming:
            statements.append(f"outperforms {baseline_name} on {', '.join(outperforming)}")
        if matching:
            statements.append(f"matches {baseline_name} on {', '.join(matching)}")
        if unavailable:
            statements.append(f"unavailable for {baseline_name} on {', '.join(unavailable)}")
    return "; ".join(statements) if statements else "baseline comparison unavailable"
