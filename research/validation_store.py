"""SQLite persistence for reproducible historical validation reports."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping

from config import DB_PATH
from reporting.models import validate_report


_DDL = """
CREATE TABLE IF NOT EXISTS historical_validation_reports (
    report_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    report_type TEXT NOT NULL,
    market TEXT,
    configuration_json TEXT NOT NULL,
    input_fingerprints_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_historical_validation_created
    ON historical_validation_reports (created_at DESC, report_id);
"""


def _strict_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class HistoricalValidationStore:
    """Persist validated report/configuration data without copying market prices."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_tables()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def ensure_tables(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.executescript(_DDL)

    def save(self, payload: Mapping[str, Any]) -> str:
        report = validate_report(payload)
        if report["report_type"] != "StockForge historical validation report":
            raise ValueError("report is not a historical validation report")
        metadata = report["metadata"]
        sections = report["sections"]
        configuration = metadata.get("configuration", {})
        input_data = sections.get("input_data", {})
        created_at = report.get("generated_at")
        if not created_at:
            raise ValueError("report generated_at is required for persistence")
        row = (
            report["report_id"],
            created_at,
            report["report_type"],
            metadata.get("market"),
            _strict_dumps(configuration),
            _strict_dumps(input_data),
            _strict_dumps(report),
        )
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """INSERT OR REPLACE INTO historical_validation_reports
                       (report_id, created_at, report_type, market, configuration_json,
                        input_fingerprints_json, report_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    row,
                )
        return str(report["report_id"])

    def get(self, report_id: str) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """SELECT report_json FROM historical_validation_reports
                   WHERE report_id = ?""",
                (str(report_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"historical validation report not found: {report_id}")
        report = json.loads(row["report_json"])
        return validate_report(report)

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT report_id, created_at, market, configuration_json,
                          input_fingerprints_json
                   FROM historical_validation_reports
                   ORDER BY created_at DESC, report_id DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                "report_id": row["report_id"],
                "created_at": row["created_at"],
                "market": row["market"],
                "configuration": json.loads(row["configuration_json"]),
                "input_fingerprints": json.loads(row["input_fingerprints_json"]),
            }
            for row in rows
        ]
