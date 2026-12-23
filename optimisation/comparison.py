"""Transparent strategy/experiment ranking under consistent test conditions."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def rank_experiments(
    experiments: Sequence[Mapping[str, Any]],
    metric: str = "sharpe",
    source: str = "test_metrics",
    maximize: bool = True,
) -> list[dict[str, Any]]:
    """Rank experiments by one named metric from one explicitly chosen source.

    ``source`` is ``test_metrics`` or ``validation_metrics``. Missing values are ranked
    last and marked. The chosen metric and source are returned with the ranking so the
    criterion is never hidden. Different sources are not mixed.
    """
    if source not in {"test_metrics", "validation_metrics"}:
        raise ValueError("source must be 'test_metrics' or 'validation_metrics'")
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty string")
    rows = []
    for item in experiments:
        metrics = item.get(source) or {}
        value = metrics.get(metric) if isinstance(metrics, Mapping) else None
        rows.append({
            "experiment_id": item.get("experiment_id"),
            "name": item.get("name"),
            "strategy": item.get("strategy"),
            "status": item.get("status"),
            "metric": metric,
            "source": source,
            "value": None if value is None else float(value),
            "selected_params": item.get("selected_params"),
            "validation_metrics": item.get("validation_metrics"),
            "test_metrics": item.get("test_metrics"),
            "degradation": item.get("degradation"),
            "robustness_summary": item.get("robustness_summary"),
            "comparable": item.get("comparable", True),
            "comparison_warnings": item.get("comparison_warnings", []),
        })
    available = [row for row in rows if row["value"] is not None]
    missing = [row for row in rows if row["value"] is None]
    available.sort(
        key=lambda row: (
            -row["value"] if maximize else row["value"],
            str(row["experiment_id"]),
        )
    )
    missing.sort(key=lambda row: str(row["experiment_id"]))
    ranked = []
    for position, row in enumerate(available + missing, start=1):
        ranked.append({"rank": position if row["value"] is not None else None, **row})
    return ranked
