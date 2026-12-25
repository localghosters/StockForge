"""Structured and readable research reports with explicit limitations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from reporting.models import ReportModel, validate_report
from reporting.migrations import normalize_report
from reporting.serialization import export_report

DEFAULT_LIMITATIONS = [
    "Historical simulations and validation metrics do not guarantee future performance.",
    "Forecasts are uncertain estimates, not facts or investment advice.",
    "Feature importance describes model association and sensitivity, not causation.",
    "Model monitoring alerts can lag changes and do not establish that a model is broken.",
    "No report creates orders, connects to a broker or promotes a strategy automatically.",
]


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Series):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, pd.DataFrame):
        return _safe(value.to_dict(orient="records"))
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def generate_research_report(
    *,
    asset: str | None = None,
    data_status: Mapping[str, Any] | None = None,
    market_summary: Mapping[str, Any] | None = None,
    forecasts: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    prediction_vs_actual: Sequence[Mapping[str, Any]] | None = None,
    model_comparison: Mapping[str, Any] | None = None,
    feature_importance: Mapping[str, Any] | None = None,
    portfolio_risk: Mapping[str, Any] | None = None,
    stress_results: Mapping[str, Any] | None = None,
    regime_information: Mapping[str, Any] | None = None,
    warnings: Sequence[str] | None = None,
    limitations: Sequence[str] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a reproducible report from available research sections."""
    combined_warnings = []
    if isinstance(market_summary, Mapping):
        combined_warnings.extend(market_summary.get("warnings") or [])
    if isinstance(data_status, Mapping):
        combined_warnings.extend(data_status.get("quality_warnings") or [])
    combined_warnings.extend(list(warnings or []))
    combined_warnings = list(dict.fromkeys(str(item) for item in combined_warnings))
    limitation_list = list(dict.fromkeys(list(limitations or []) + DEFAULT_LIMITATIONS))
    if regime_information is None and isinstance(market_summary, Mapping):
        regime_information = market_summary.get("regime")
    report = {
        "report_type": "StockForge Research Report",
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "asset": asset,
        "sections": {
            "data_status": _safe(data_status),
            "market_summary": _safe(market_summary),
            "market_regime": _safe(regime_information),
            "forecast_summaries": _safe(forecasts),
            "prediction_vs_actual": _safe(list(prediction_vs_actual or [])),
            "model_comparison": _safe(model_comparison),
            "feature_importance": _safe(feature_importance),
            "portfolio_risk": _safe(portfolio_risk),
            "stress_results": _safe(stress_results),
        },
        "data_quality_warnings": combined_warnings,
        "limitations": limitation_list,
        "disclaimer": "Research output only. Not financial advice. Historical results do not guarantee future returns.",
    }
    return ReportModel(
        report_type=report["report_type"],
        generated_at=report["generated_at"],
        metadata={"asset": asset},
        sections=report["sections"],
        warnings=report["data_quality_warnings"],
        limitations=report["limitations"],
        extensions={
            "asset": asset,
            "data_quality_warnings": report["data_quality_warnings"],
            "disclaimer": report["disclaimer"],
        },
    ).to_dict()


def export_research_report(report: Mapping[str, Any], path: str | Path, fmt: str | None = None) -> Path:
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    normalized = normalize_report(report)
    output = Path(path)
    selected = (fmt or output.suffix.lstrip(".") or "json").lower()
    if selected in {"md", "markdown"}:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_markdown_report(normalized), encoding="utf-8")
        return output.resolve()
    return export_report(normalized, output, format=selected)


def _markdown_value(value: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    lines = []
    if value is None:
        return [f"{prefix}- not available"]
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(item, (Mapping, list, tuple)):
                lines.append(f"{prefix}- **{key}**:")
                lines.extend(_markdown_value(item, indent + 1))
            else:
                lines.append(f"{prefix}- **{key}**: {item}")
        return lines
    if isinstance(value, (list, tuple)):
        if not value:
            return [f"{prefix}- none"]
        for item in value:
            if isinstance(item, Mapping):
                lines.append(f"{prefix}-")
                lines.extend(_markdown_value(item, indent + 1))
            else:
                lines.append(f"{prefix}- {item}")
        return lines
    return [f"{prefix}{value}"]


def render_markdown_report(report: Mapping[str, Any]) -> str:
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    if report.get("report_schema") is not None:
        validate_report(report)
    else:
        report = normalize_report(report)
    lines = [
        f"# {report.get('report_type', 'StockForge Research Report')}",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Asset: {report.get('asset')}",
        "",
        "## Data quality warnings",
    ]
    warnings = report.get("data_quality_warnings") or []
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- None reported.")
    lines += ["", "## Limitations"]
    for limitation in report.get("limitations") or []:
        lines.append(f"- {limitation}")
    lines += ["", "## Sections"]
    sections = report.get("sections") or {}
    titles = {
        "data_status": "Data status",
        "market_summary": "Market condition summary",
        "market_regime": "Market regime",
        "forecast_summaries": "Forecast summaries",
        "prediction_vs_actual": "Prediction versus actual",
        "model_comparison": "Model comparison",
        "feature_importance": "Feature importance",
        "portfolio_risk": "Portfolio risk summary",
        "stress_results": "Stress results",
    }
    for key, value in sections.items():
        lines += ["", f"### {titles.get(key, key)}"]
        lines.extend(_markdown_value(value))
    lines += ["", "---", "", report.get("disclaimer", "Research output only."), ""]
    return "\n".join(lines)
