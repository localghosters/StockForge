"""Persistent forecast tracking with chronological evaluation of recorded predictions."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping

import numpy as np
import pandas as pd

from config import DB_PATH
from research.forecasting_models import calibration_curve
from research.predictive import classification_metrics, regression_metrics

DDL = """
CREATE TABLE IF NOT EXISTS forecast_predictions (
    prediction_id TEXT PRIMARY KEY,
    asset TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    target TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    prediction_timestamp TEXT NOT NULL,
    information_cutoff TEXT NOT NULL,
    predicted_value REAL,
    predicted_probability REAL,
    lower_bound REAL,
    upper_bound REAL,
    predicted_price REAL,
    actual_value REAL,
    actual_timestamp TEXT,
    status TEXT NOT NULL,
    metrics_json TEXT,
    features_json TEXT,
    config_json TEXT,
    created_at TEXT NOT NULL,
    evaluated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_forecast_asset_time
    ON forecast_predictions (asset, prediction_timestamp);
"""

TARGETS = ("return", "direction", "price", "volatility")


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


class ForecastStore:
    """SQLite store for predictions, outcomes and evaluation metadata."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_tables()

    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def ensure_tables(self):
        with closing(self._connect()) as connection:
            with connection:
                connection.executescript(DDL)

    def record(self, prediction: Mapping[str, Any]) -> dict[str, Any]:
        required = (
            "prediction_id", "asset", "model", "model_version", "target", "horizon",
            "prediction_timestamp", "information_cutoff", "created_at",
        )
        for field in required:
            if field not in prediction or prediction[field] in (None, ""):
                raise ValueError(f"prediction field {field!r} is required")
        target = str(prediction["target"])
        if target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}")
        horizon = prediction["horizon"]
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
            raise ValueError("horizon must be a positive integer")
        status = str(prediction.get("status", "pending"))
        if status not in {"pending", "evaluated"}:
            raise ValueError("status must be pending or evaluated")
        row = {
            "prediction_id": str(prediction["prediction_id"]),
            "asset": str(prediction["asset"]).strip().upper(),
            "model": str(prediction["model"]),
            "model_version": str(prediction["model_version"]),
            "target": target,
            "horizon": int(horizon),
            "prediction_timestamp": pd.Timestamp(prediction["prediction_timestamp"]).isoformat(),
            "information_cutoff": pd.Timestamp(prediction["information_cutoff"]).isoformat(),
            "predicted_value": _float_or_none(prediction.get("predicted_value")),
            "predicted_probability": _float_or_none(prediction.get("predicted_probability")),
            "lower_bound": _float_or_none(prediction.get("lower_bound")),
            "upper_bound": _float_or_none(prediction.get("upper_bound")),
            "predicted_price": _float_or_none(prediction.get("predicted_price")),
            "actual_value": _float_or_none(prediction.get("actual_value")),
            "actual_timestamp": None if prediction.get("actual_timestamp") is None
            else pd.Timestamp(prediction["actual_timestamp"]).isoformat(),
            "status": status,
            "metrics_json": _dumps(prediction.get("metrics") or {}),
            "features_json": _dumps(prediction.get("features") or {}),
            "config_json": _dumps(prediction.get("config") or {}),
            "created_at": str(prediction["created_at"]),
            "evaluated_at": prediction.get("evaluated_at"),
        }
        columns = ", ".join(row)
        placeholders = ", ".join(f":{name}" for name in row)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    f"INSERT OR REPLACE INTO forecast_predictions ({columns}) VALUES ({placeholders})",
                    row,
                )
        return row

    def _parse(self, row) -> dict[str, Any]:
        item = dict(row)
        item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
        item["features"] = json.loads(item.pop("features_json") or "{}")
        item["config"] = json.loads(item.pop("config_json") or "{}")
        return item

    def get(self, prediction_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM forecast_predictions WHERE prediction_id = ?",
                (str(prediction_id),),
            ).fetchone()
        return None if row is None else self._parse(row)

    def list_predictions(self, asset=None, model=None, status=None, limit=100) -> list[dict[str, Any]]:
        query = "SELECT * FROM forecast_predictions"
        conditions = []
        params: list[Any] = []
        if asset is not None:
            conditions.append("asset = ?")
            params.append(str(asset).strip().upper())
        if model is not None:
            conditions.append("model = ?")
            params.append(str(model))
        if status is not None:
            conditions.append("status = ?")
            params.append(str(status))
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY prediction_timestamp DESC, created_at DESC LIMIT ?"
        params.append(int(limit))
        with closing(self._connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._parse(row) for row in rows]

    def _update_evaluated(self, prediction_id: str, actual_value: float, actual_timestamp: str,
                          metrics: Mapping[str, Any]) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """UPDATE forecast_predictions
                       SET actual_value = ?, actual_timestamp = ?, status = 'evaluated',
                           metrics_json = ?, evaluated_at = ?
                       WHERE prediction_id = ?""",
                    (
                        float(actual_value), actual_timestamp, _dumps(metrics),
                        datetime.now(timezone.utc).isoformat(), str(prediction_id),
                    ),
                )

    def evaluate_pending(self, asset: str, prices: pd.DataFrame) -> dict[str, Any]:
        """Evaluate pending predictions when the horizon outcome exists in ``prices``.

        The actual outcome uses only closes strictly after each prediction's information
        cutoff. Predictions without enough later bars stay pending.
        """
        if not isinstance(prices, pd.DataFrame) or "close" not in prices:
            raise ValueError("prices must be a DataFrame with a close column")
        if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates:
            raise ValueError("price dates must be a unique DatetimeIndex")
        prices = prices.sort_index()
        closes = pd.to_numeric(prices["close"], errors="coerce")
        if closes.isna().any() or not np.isfinite(closes.to_numpy()).all() or (closes <= 0).any():
            raise ValueError("close prices must be finite and positive")
        asset = str(asset).strip().upper()
        pending = self.list_predictions(asset=asset, status="pending", limit=100000)
        evaluated = 0
        still_pending = 0
        skipped = []
        for record in pending:
            cutoff = pd.Timestamp(record["information_cutoff"])
            positions = prices.index.get_indexer([cutoff])
            if positions[0] < 0:
                skipped.append({"prediction_id": record["prediction_id"],
                                "reason": "cutoff date not present in price history"})
                continue
            position = int(positions[0])
            target_position = position + int(record["horizon"])
            if target_position >= len(prices):
                still_pending += 1
                continue
            start_price = float(closes.iloc[position])
            target_price = float(closes.iloc[target_position])
            target = record["target"]
            if target == "return":
                actual = target_price / start_price - 1.0
                predicted = record["predicted_value"]
                metrics = {} if predicted is None else {
                    "error": float(actual) - float(predicted),
                    "absolute_error": abs(float(actual) - float(predicted)),
                    "squared_error": (float(actual) - float(predicted)) ** 2,
                    "direction_correct": bool((actual > 0) == (float(predicted) > 0)),
                }
            elif target == "direction":
                actual = 1.0 if target_price > start_price else 0.0
                probability = record["predicted_probability"]
                metrics = {} if probability is None else {
                    "brier_score": (float(probability) - actual) ** 2,
                    "correct": bool((float(probability) >= 0.5) == bool(actual == 1.0)),
                }
            elif target == "price":
                actual = target_price
                predicted = record["predicted_value"] if record["predicted_value"] is not None \
                    else record["predicted_price"]
                metrics = {} if predicted is None else {
                    "error": float(actual) - float(predicted),
                    "absolute_error": abs(float(actual) - float(predicted)),
                    "squared_error": (float(actual) - float(predicted)) ** 2,
                }
            else:  # volatility
                horizon = int(record["horizon"])
                forward_returns = closes.iloc[position: target_position + 1].pct_change().dropna()
                if horizon == 1:
                    actual = abs(target_price / start_price - 1.0)
                elif len(forward_returns) < horizon:
                    still_pending += 1
                    continue
                else:
                    actual = float(forward_returns.std(ddof=1))
                predicted = record["predicted_value"]
                metrics = {} if predicted is None else {
                    "error": float(actual) - float(predicted),
                    "absolute_error": abs(float(actual) - float(predicted)),
                    "squared_error": (float(actual) - float(predicted)) ** 2,
                }
            actual_timestamp = prices.index[target_position].isoformat()
            self._update_evaluated(record["prediction_id"], float(actual), actual_timestamp, metrics)
            evaluated += 1
        return {
            "asset": asset,
            "evaluated": evaluated,
            "still_pending": still_pending,
            "skipped": skipped,
        }

    def evaluation_summary(self, asset=None, model=None, target=None) -> dict[str, Any]:
        """Compare evaluated predictions with outcomes using existing metric helpers."""
        records = [record for record in self.list_predictions(asset=asset, model=model, limit=100000)
                   if record["status"] == "evaluated" and record.get("actual_value") is not None]
        if target is not None:
            records = [record for record in records if record["target"] == target]
        if not records:
            return {"available": False, "evaluated_predictions": 0,
                    "reason": "no evaluated predictions match the filter"}
        summary: dict[str, Any] = {"available": True, "evaluated_predictions": len(records)}
        by_target: dict[str, Any] = {}
        for target_name in TARGETS:
            group = [record for record in records if record["target"] == target_name]
            if not group:
                continue
            actual = np.asarray([record["actual_value"] for record in group], dtype=float)
            entry: dict[str, Any] = {"observations": len(group)}
            if target_name == "direction":
                probabilities = np.asarray(
                    [record["predicted_probability"] if record["predicted_probability"] is not None
                     else 0.5 for record in group], dtype=float,
                )
                entry.update(classification_metrics(actual, probabilities))
                entry["calibration"] = calibration_curve(actual, probabilities)
            else:
                predicted = np.asarray(
                    [record["predicted_value"] if record["predicted_value"] is not None
                     else record["predicted_price"] for record in group], dtype=float,
                )
                entry.update(regression_metrics(actual, predicted))
                if target_name == "return":
                    entry["directional_accuracy"] = float(np.mean(
                        (actual > 0) == (predicted > 0)
                    ))
                    covered = [
                        float(record["lower_bound"]) <= float(record["actual_value"]) <= float(record["upper_bound"])
                        for record in group
                        if record["lower_bound"] is not None and record["upper_bound"] is not None
                    ]
                    if covered:
                        entry["interval_coverage"] = float(np.mean(covered))
                        entry["interval_observations"] = len(covered)
            by_target[target_name] = entry
        summary["by_target"] = by_target
        return summary


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("prediction values must be finite")
    return number
