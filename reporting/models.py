"""Typed report model and strict validation for the common report envelope."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


REPORT_SCHEMA = "stockforge.research-report"
CURRENT_REPORT_SCHEMA_VERSION = 1
_RESERVED_FIELDS = {
    "report_schema",
    "schema_version",
    "report_id",
    "report_type",
    "generated_at",
    "metadata",
    "sections",
    "warnings",
    "limitations",
    "source_payload",
}


class ReportValidationError(ValueError):
    """Raised when a report cannot satisfy the shared schema."""


def _json_value(value: Any, path: str = "$") -> Any:
    """Convert supported scientific Python values without hiding invalid numbers."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item(), path)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReportValidationError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_value(item, f"{path}[{position}]") for position, item in enumerate(value.tolist())]
    if isinstance(value, pd.Series):
        return {
            str(key): _json_value(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, pd.DataFrame):
        return [
            _json_value(row, f"{path}[{position}]")
            for position, row in enumerate(value.to_dict(orient="records"))
        ]
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReportValidationError(f"{path} contains a non-string object key")
            output[key] = _json_value(item, f"{path}.{key}")
        return output
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{path}[{position}]")
            for position, item in enumerate(value)
        ]
    if isinstance(value, set):
        ordered = sorted(value, key=lambda item: repr(item))
        return [
            _json_value(item, f"{path}[{position}]")
            for position, item in enumerate(ordered)
        ]
    raise ReportValidationError(f"{path} contains unsupported value type {type(value).__name__}")


def validate_report(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a report envelope, retaining all extension fields."""
    if not isinstance(payload, Mapping):
        raise ReportValidationError("report must be a mapping")
    report = _json_value(payload)
    if report.get("report_schema") != REPORT_SCHEMA:
        raise ReportValidationError(
            f"report_schema must be {REPORT_SCHEMA!r}"
        )
    version = report.get("schema_version")
    if isinstance(version, bool) or version != CURRENT_REPORT_SCHEMA_VERSION:
        raise ReportValidationError(
            f"unsupported report schema version {version!r}; "
            f"supported version is {CURRENT_REPORT_SCHEMA_VERSION}"
        )
    for field_name in ("report_id", "report_type"):
        value = report.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ReportValidationError(f"{field_name} must be a non-empty string")
    generated_at = report.get("generated_at")
    if generated_at is not None:
        if not isinstance(generated_at, str):
            raise ReportValidationError("generated_at must be an ISO timestamp or null")
        try:
            datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ReportValidationError("generated_at must be an ISO timestamp or null") from exc
    for field_name in ("metadata", "sections"):
        if not isinstance(report.get(field_name), Mapping):
            raise ReportValidationError(f"{field_name} must be an object")
    for field_name in ("warnings", "limitations"):
        value = report.get(field_name)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ReportValidationError(f"{field_name} must be a list of strings")
    source_payload = report.get("source_payload")
    if source_payload is not None and not isinstance(source_payload, Mapping):
        raise ReportValidationError("source_payload must be an object or null")
    try:
        json.dumps(report, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReportValidationError(f"report is not strict JSON: {exc}") from exc
    return report


@dataclass(frozen=True)
class ReportModel:
    """Common versioned report envelope with room for family-specific fields."""

    report_type: str
    sections: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    warnings: Sequence[str] = ()
    limitations: Sequence[str] = ()
    generated_at: str | None = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    report_id: str | None = None
    source_payload: Mapping[str, Any] | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.report_type, str) or not self.report_type.strip():
            raise ReportValidationError("report_type must be a non-empty string")
        for field_name, value in (
            ("sections", self.sections),
            ("metadata", self.metadata),
            ("extensions", self.extensions),
        ):
            if not isinstance(value, Mapping):
                raise ReportValidationError(f"{field_name} must be a mapping")
        if self.source_payload is not None and not isinstance(self.source_payload, Mapping):
            raise ReportValidationError("source_payload must be a mapping or None")
        for field_name, values in (
            ("warnings", self.warnings),
            ("limitations", self.limitations),
        ):
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ReportValidationError(f"{field_name} must be a sequence of strings")
            if any(not isinstance(value, str) for value in values):
                raise ReportValidationError(f"{field_name} must contain only strings")

    def to_dict(self) -> dict[str, Any]:
        generated_at = self.generated_at
        report_id = self.report_id
        if report_id is None:
            identity = {
                "report_type": self.report_type,
                "generated_at": generated_at,
                "sections": self.sections,
                "metadata": self.metadata,
                "source_payload": self.source_payload,
            }
            encoded = json.dumps(
                _json_value(identity), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            report_id = hashlib.sha256(encoded).hexdigest()
        report = {
            **dict(self.extensions),
            "report_schema": REPORT_SCHEMA,
            "schema_version": CURRENT_REPORT_SCHEMA_VERSION,
            "report_id": report_id,
            "report_type": self.report_type,
            "generated_at": generated_at,
            "metadata": dict(self.metadata),
            "sections": dict(self.sections),
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "source_payload": (
                None if self.source_payload is None else dict(self.source_payload)
            ),
        }
        return validate_report(report)


def make_report_id(payload: Mapping[str, Any]) -> str:
    """Create a stable identifier from strict JSON-compatible source data."""
    normalized = _json_value(payload)
    encoded = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
