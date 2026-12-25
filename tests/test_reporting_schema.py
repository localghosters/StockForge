import json

import numpy as np
import pandas as pd
import pytest

from reporting.migrations import ReportMigrationError, migrate_report, normalize_report
from reporting.models import (
    REPORT_SCHEMA,
    ReportModel,
    ReportValidationError,
    validate_report,
)
from reporting.serialization import export_report, render_report_markdown


def _canonical_legacy():
    return {
        "schema_version": "1",
        "market": "United States",
        "currency": "USD",
        "asset": "SPY",
        "metrics": {"total_return": 0.1},
        "evaluation_config": {"fill": "next_open"},
        "dataset_fingerprint": "dataset-hash",
        "evaluation_id": "evaluation-123",
        "warnings": ["historical only"],
        "unknown_metric": {"preserve": True},
    }


def test_report_model_emits_valid_versioned_envelope_and_extensions():
    report = ReportModel(
        report_type="portfolio",
        sections={"performance": {"return": np.float64(0.1)}},
        metadata={"observations": np.int64(12)},
        warnings=("synthetic fixture",),
        generated_at="2025-01-02T03:04:05+00:00",
        report_id="stable-id",
        extensions={"asset": "SPY"},
    ).to_dict()

    assert report["report_schema"] == REPORT_SCHEMA
    assert report["schema_version"] == 1
    assert report["report_id"] == "stable-id"
    assert report["asset"] == "SPY"
    assert report["sections"]["performance"]["return"] == pytest.approx(0.1)
    assert report["metadata"]["observations"] == 12
    assert validate_report(report) == report


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"schema_version": 2}, "unsupported report schema version"),
        ({"report_schema": "other"}, "report_schema must be"),
        ({"report_id": ""}, "report_id must be"),
        ({"sections": []}, "sections must be an object"),
        ({"warnings": "not a list"}, "warnings must be a list"),
    ],
)
def test_report_validation_rejects_bad_envelopes(changes, message):
    report = ReportModel(report_type="test", sections={}).to_dict()
    report.update(changes)
    with pytest.raises(ReportValidationError, match=message):
        validate_report(report)


def test_report_strict_serialization_rejects_nan_and_unknown_python_objects():
    with pytest.raises(ReportValidationError, match="non-finite"):
        ReportModel(report_type="invalid", sections={"metric": float("nan")}).to_dict()
    with pytest.raises(ReportValidationError, match="unsupported value type"):
        ReportModel(report_type="invalid", sections={"object": object()}).to_dict()


def test_report_migration_preserves_full_canonical_source_and_maps_sections():
    legacy = _canonical_legacy()
    result = migrate_report(legacy)

    assert result.report["schema_version"] == 1
    assert result.report["report_schema"] == REPORT_SCHEMA
    assert result.report["report_id"] == "evaluation-123"
    assert result.report["asset"] == "SPY"
    assert result.report["sections"]["performance"] == {"total_return": 0.1}
    assert result.report["sections"]["data"]["dataset_fingerprint"] == "dataset-hash"
    assert result.report["source_payload"] == legacy
    assert result.diagnostics["source_family"] == "canonical_evaluation_v1"
    assert result.diagnostics["preserved_source_payload"] is True
    assert normalize_report(legacy) == result.report


@pytest.mark.parametrize(
    "legacy, expected_family",
    [
        (
            {
                "schema_version": "3",
                "engine": "PortfolioEngineV3",
                "report_type": "target-weight",
                "evaluation_id": "v3-id",
                "portfolio_risk": {"var": 0.02},
                "target_timing": {"execution": "next open"},
                "extra": ["keep"],
            },
            "portfolio_engine_v3",
        ),
        (
            {
                "schema_version": "1",
                "report_type": "StockForge Comprehensive Forecasting Evaluation",
                "dataset": {"fingerprint_sha256": "abc"},
                "configuration": {"seed": 42},
                "results": {"return": {}},
            },
            "forecast_evaluation",
        ),
        (
            {
                "report_type": "StockForge Research Report",
                "generated_at": "2025-01-01T00:00:00+00:00",
                "asset": "QQQ",
                "sections": {"market_summary": {"regime": "trend"}},
                "data_quality_warnings": ["stale fixture"],
            },
            "research_report_unversioned",
        ),
        (
            {
                "strategy_config": {"name": "sma"},
                "data_period": {"start": "2020-01-01"},
                "assets": ["SPY"],
                "performance": {"return": 0.05},
                "risk": {"drawdown": 0.1},
                "validation": {},
            },
            "validation_report_unversioned",
        ),
        (
            {
                "config": {"experiment_id": "e1"},
                "status": "completed",
                "trials": [],
                "selected_params": {"window": 20},
            },
            "experiment_result_unversioned",
        ),
    ],
)
def test_known_legacy_report_families_migrate_without_dropping_payload(
    legacy, expected_family
):
    migrated = migrate_report(legacy)

    assert migrated.diagnostics["source_family"] == expected_family
    assert migrated.report["source_payload"] == legacy
    assert migrated.report["report_schema"] == REPORT_SCHEMA
    assert migrated.report["schema_version"] == 1


def test_unversioned_current_generic_reporting_report_migrates():
    legacy = {
        "report_type": "StockForge Research Report",
        "asset": "SPY",
        "sections": {"portfolio_risk": {"volatility": 0.12}},
        "generated_at": "2025-01-01T00:00:00Z",
        "warnings": [],
        "limitations": ["historical"],
    }
    migrated = migrate_report(legacy)
    assert migrated.report["generated_at"].endswith("+00:00")
    assert migrated.report["sections"] == legacy["sections"]
    assert migrated.report["source_payload"] == legacy


def test_migration_rejects_unknown_versions_and_unrecognized_shapes():
    with pytest.raises(ReportMigrationError, match="unsupported legacy report schema"):
        migrate_report({"schema_version": "99", "report_type": "future"})
    with pytest.raises(ReportMigrationError, match="unrecognized legacy report shape"):
        migrate_report({"arbitrary": "payload"})


def test_migration_rejects_nonfinite_source_instead_of_silently_nulling_it():
    legacy = _canonical_legacy()
    legacy["metrics"]["risk"] = float("nan")
    with pytest.raises(ReportValidationError, match="non-finite"):
        migrate_report(legacy)


def test_json_and_markdown_export_share_validated_envelope(tmp_path):
    report = ReportModel(
        report_type="benchmark comparison",
        sections={"benchmark_alignment": {"mode": "intersection", "coverage": 75.0}},
        metadata={"data_source": "fixture"},
        warnings=("comparison covers a subset",),
        limitations=("not a forecast",),
        generated_at="2025-01-01T00:00:00+00:00",
    ).to_dict()
    json_path = export_report(report, tmp_path / "report.json")
    markdown_path = export_report(report, tmp_path / "report.md")

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == report
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Schema:" in markdown
    assert "Benchmark Alignment" in markdown
    assert "comparison covers a subset" in markdown
    assert render_report_markdown(report) == markdown


def test_serializer_rejects_invalid_report_and_unknown_format(tmp_path):
    report = ReportModel(report_type="test", sections={}).to_dict()
    with pytest.raises(ValueError, match="format"):
        export_report(report, tmp_path / "report.xml")

    report["sections"] = float("nan")
    with pytest.raises(ReportValidationError, match="non-finite"):
        export_report(report, tmp_path / "bad.json")
