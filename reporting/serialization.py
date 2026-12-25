"""Strict JSON and readable Markdown serialization for versioned reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from reporting.models import validate_report


def export_report(report: Mapping[str, Any], path: str | Path, *, format: str | None = None) -> Path:
    """Validate and write JSON or Markdown without coercing invalid numbers."""
    normalized = validate_report(report)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = (format or output.suffix.lstrip(".") or "json").strip().lower()
    if selected == "json":
        output.write_text(
            json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    elif selected in {"md", "markdown"}:
        output.write_text(render_report_markdown(normalized), encoding="utf-8")
    else:
        raise ValueError("report format must be json or markdown")
    return output.resolve()


def _render_value(value: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent
    if value is None:
        return [f"{prefix}- not available"]
    if isinstance(value, Mapping):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, (Mapping, list, tuple)):
                lines.append(f"{prefix}- **{key}**:")
                lines.extend(_render_value(item, indent + 1))
            else:
                lines.append(f"{prefix}- **{key}**: {item}")
        return lines or [f"{prefix}- none"]
    if isinstance(value, (list, tuple)):
        if not value:
            return [f"{prefix}- none"]
        lines = []
        for item in value:
            if isinstance(item, Mapping):
                lines.append(f"{prefix}-")
                lines.extend(_render_value(item, indent + 1))
            else:
                lines.append(f"{prefix}- {item}")
        return lines
    return [f"{prefix}{value}"]


def render_report_markdown(report: Mapping[str, Any]) -> str:
    """Render a schema-validated report, including provenance and limitations."""
    normalized = validate_report(report)
    lines = [
        f"# {normalized['report_type']}",
        "",
        f"- Report ID: `{normalized['report_id']}`",
        f"- Schema: `{normalized['report_schema']}@{normalized['schema_version']}`",
        f"- Generated: {normalized.get('generated_at') or 'not recorded'}",
        "",
        "## Metadata",
    ]
    lines.extend(_render_value(normalized["metadata"]))
    lines.extend(["", "## Warnings"])
    lines.extend(
        [f"- {warning}" for warning in normalized["warnings"]]
        if normalized["warnings"]
        else ["- None reported."]
    )
    lines.extend(["", "## Limitations"])
    lines.extend(
        [f"- {limitation}" for limitation in normalized["limitations"]]
        if normalized["limitations"]
        else ["- None recorded."]
    )
    lines.extend(["", "## Results"])
    for section, value in normalized["sections"].items():
        lines.extend(["", f"### {section.replace('_', ' ').title()}"])
        lines.extend(_render_value(value))
    if normalized.get("source_payload") is not None:
        lines.extend([
            "",
            "## Preserved source payload",
            "The complete originating report is retained in the machine-readable report.",
        ])
    lines.append("")
    return "\n".join(lines)
