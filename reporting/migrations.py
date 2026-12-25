"""Explicit adapters from legacy StockForge report families to the common schema."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping

from reporting.models import (
    CURRENT_REPORT_SCHEMA_VERSION,
    REPORT_SCHEMA,
    ReportModel,
    ReportValidationError,
    validate_report,
)


class ReportMigrationError(ValueError):
    """Raised for unknown report shapes or unsupported schema versions."""


@dataclass(frozen=True)
class ReportMigrationResult:
    report: dict[str, Any]
    diagnostics: Mapping[str, Any]


def _source_family(payload: Mapping[str, Any]) -> tuple[str, str | None]:
    version = payload.get("schema_version")
    version_text = None if version is None else str(version)
    report_type = str(payload.get("report_type", ""))
    engine = str(payload.get("engine", ""))
    if payload.get("report_schema") == REPORT_SCHEMA:
        validate_report(payload)
        return "current", version_text
    if engine == "PortfolioEngineV3" and version_text == "3":
        return "portfolio_engine_v3", version_text
    if version_text == "1" and report_type.startswith("StockForge Comprehensive Forecasting"):
        return "forecast_evaluation", version_text
    if version_text == "1" and report_type.startswith("StockForge Multi-Market Forecasting"):
        return "multi_market_forecast", version_text
    if version_text == "1" and "evaluation_config" in payload and "metrics" in payload:
        return "canonical_evaluation_v1", version_text
    if version is not None:
        raise ReportMigrationError(
            f"unsupported legacy report schema version {version!r}; "
            "known legacy formats are canonical/forecast v1 and PortfolioEngineV3 v3"
        )
    if (
        report_type == "StockForge Research Report"
        and isinstance(payload.get("sections"), Mapping)
    ):
        return "research_report_unversioned", None
    if {
        "strategy_config",
        "data_period",
        "performance",
        "risk",
    } <= set(payload):
        return "validation_report_unversioned", None
    if isinstance(payload.get("config"), Mapping) and (
        "trials" in payload or "selected_params" in payload
    ):
        return "experiment_result_unversioned", None
    raise ReportMigrationError(
        "unrecognized legacy report shape; refusing to assign a schema silently"
    )


def _as_sections(payload: Mapping[str, Any], family: str) -> dict[str, Any]:
    if family in {"research_report_unversioned", "current"}:
        sections = payload.get("sections", {})
        if isinstance(sections, Mapping):
            return dict(sections)
    if family == "canonical_evaluation_v1":
        return {
            "performance": payload.get("metrics"),
            "data": {
                "market": payload.get("market"),
                "currency": payload.get("currency"),
                "assets": payload.get("assets", [payload.get("asset")]),
                "evaluation_period": payload.get("evaluation_period"),
                "dataset_fingerprint": payload.get("dataset_fingerprint"),
                "dataset_fingerprints": payload.get("dataset_fingerprints"),
            },
            "benchmark": payload.get("benchmark"),
            "execution": {
                "evaluation_config": payload.get("evaluation_config"),
                "assumptions": payload.get("assumptions"),
                "cost_assumptions": payload.get("cost_assumptions"),
                "cost_breakdown": payload.get("cost_breakdown"),
            },
        }
    if family == "portfolio_engine_v3":
        return {
            "performance": payload.get("metrics"),
            "risk": payload.get("portfolio_risk"),
            "tail_risk": payload.get("tail_risk"),
            "benchmark": payload.get("benchmark"),
            "reconciliation": payload.get("reconciliation"),
            "timing": payload.get("target_timing"),
        }
    if family == "forecast_evaluation":
        return {
            "dataset": payload.get("dataset"),
            "configuration": payload.get("configuration"),
            "results": payload.get("results"),
            "reproducibility": payload.get("reproducibility"),
        }
    if family == "multi_market_forecast":
        return {
            "markets": payload.get("markets"),
            "reproducibility": payload.get("reproducibility"),
        }
    if family == "validation_report_unversioned":
        return {
            "strategy": payload.get("strategy_config"),
            "data": {"period": payload.get("data_period"), "assets": payload.get("assets")},
            "execution": payload.get("execution_assumptions"),
            "costs": payload.get("costs"),
            "benchmark": payload.get("benchmark"),
            "performance": payload.get("performance"),
            "risk": payload.get("risk"),
            "validation": payload.get("validation"),
            "robustness": payload.get("robustness"),
        }
    if family == "experiment_result_unversioned":
        return {
            "configuration": payload.get("config"),
            "status": payload.get("status"),
            "trials": payload.get("trials"),
            "selected_params": payload.get("selected_params"),
            "validation_metrics": payload.get("validation_metrics"),
            "test_metrics": payload.get("test_metrics"),
            "robustness": payload.get("robustness"),
            "chronology": payload.get("chronology"),
            "reproducibility": {
                "dataset_fingerprint": payload.get("dataset_fingerprint"),
                "config_hash": payload.get("config_hash"),
                "software": payload.get("software"),
            },
        }
    return {"source_report": dict(payload)}


def _source_generated_at(payload: Mapping[str, Any]) -> str | None:
    candidates = [
        payload.get("generated_at"),
        payload.get("finished_at"),
        payload.get("started_at"),
        (payload.get("reproducibility") or {}).get("generated_at")
        if isinstance(payload.get("reproducibility"), Mapping)
        else None,
    ]
    for value in candidates:
        if value is None:
            continue
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).isoformat()
        except ValueError:
            continue
    return None


def _source_id(payload: Mapping[str, Any]) -> str:
    candidates = [
        payload.get("evaluation_id"),
        (payload.get("reproducibility") or {}).get("evaluation_id")
        if isinstance(payload.get("reproducibility"), Mapping)
        else None,
        payload.get("experiment_id"),
    ]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def migrate_report(payload: Mapping[str, Any]) -> ReportMigrationResult:
    """Convert a known legacy report and preserve its complete source payload."""
    if not isinstance(payload, Mapping):
        raise ReportMigrationError("report payload must be a mapping")
    family, source_version = _source_family(payload)
    if family == "current":
        normalized = validate_report(payload)
        return ReportMigrationResult(
            report=normalized,
            diagnostics={
                "source_family": "current",
                "source_schema_version": source_version,
                "target_schema_version": CURRENT_REPORT_SCHEMA_VERSION,
                "migrated": False,
                "preserved_source_payload": True,
                "warnings": [],
            },
        )
    source_type = str(payload.get("report_type") or family)
    if family == "portfolio_engine_v3":
        source_type = "StockForge V3 portfolio evaluation"
    elif family == "canonical_evaluation_v1":
        source_type = "StockForge canonical evaluation"
    warnings = [
        f"Adapted legacy report family {family} from schema version "
        f"{source_version or 'unversioned'}.",
        "The original source payload is retained under source_payload.",
    ]
    if source_version is None:
        warnings.append("Legacy source did not declare a schema version.")
    source_warnings = payload.get("warnings", [])
    if isinstance(source_warnings, list):
        warnings.extend(str(value) for value in source_warnings)
    limitations = payload.get("limitations", [])
    if not isinstance(limitations, list):
        limitations = []
    metadata = {
        "migration": {
            "source_family": family,
            "source_schema_version": source_version,
            "target_schema_version": CURRENT_REPORT_SCHEMA_VERSION,
            "source_report_type": payload.get("report_type"),
        },
        "source_engine": payload.get("engine"),
        "evaluation_id": payload.get("evaluation_id"),
        "dataset_fingerprint": payload.get("dataset_fingerprint"),
        "dataset_fingerprints": payload.get("dataset_fingerprints"),
        "configuration": payload.get("configuration", payload.get("evaluation_config")),
        "reproducibility": payload.get("reproducibility"),
        "benchmark_alignment": (
            payload.get("benchmark", {}).get("alignment")
            if isinstance(payload.get("benchmark"), Mapping)
            else None
        ),
    }
    extensions = {}
    for key in ("asset", "market", "currency", "assets", "engine", "disclaimer"):
        if key in payload:
            extensions[key] = payload[key]
    report = ReportModel(
        report_type=source_type,
        generated_at=_source_generated_at(payload),
        report_id=_source_id(payload),
        metadata=metadata,
        sections=_as_sections(payload, family),
        warnings=warnings,
        limitations=[str(value) for value in limitations],
        source_payload=dict(payload),
        extensions=extensions,
    ).to_dict()
    return ReportMigrationResult(
        report=report,
        diagnostics={
            "source_family": family,
            "source_schema_version": source_version,
            "target_schema_version": CURRENT_REPORT_SCHEMA_VERSION,
            "migrated": True,
            "preserved_source_payload": report["source_payload"] == dict(payload),
            "warnings": warnings,
        },
    )


def normalize_report(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated report in the current shared schema."""
    return migrate_report(payload).report
