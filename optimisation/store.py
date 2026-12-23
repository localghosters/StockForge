"""SQLite persistence for research experiments and their trials."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

from config import DB_PATH
from optimisation.experiment import ExperimentConfig, ExperimentResult, Trial
from optimisation.space import _json_safe


DDL = """
CREATE TABLE IF NOT EXISTS research_experiments (
    experiment_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    name TEXT NOT NULL,
    strategy TEXT NOT NULL,
    status TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    seed INTEGER NOT NULL,
    budget INTEGER NOT NULL,
    assets_json TEXT NOT NULL,
    config_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    dataset_fingerprint TEXT,
    chronology_json TEXT,
    data_periods_json TEXT,
    objectives_json TEXT NOT NULL,
    selected_params_json TEXT,
    validation_metrics_json TEXT,
    test_metrics_json TEXT,
    robustness_json TEXT,
    nested_walk_forward_json TEXT,
    rejected_configurations_json TEXT,
    warnings_json TEXT,
    errors_json TEXT,
    metadata_json TEXT,
    software_json TEXT,
    early_stop_reason TEXT
);
CREATE TABLE IF NOT EXISTS research_trials (
    experiment_id TEXT NOT NULL,
    trial_index INTEGER NOT NULL,
    params_json TEXT NOT NULL,
    params_key TEXT NOT NULL,
    status TEXT NOT NULL,
    feasible INTEGER,
    score REAL,
    metrics_json TEXT,
    fold_metrics_json TEXT,
    asset_metrics_json TEXT,
    error TEXT,
    warnings_json TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (experiment_id, trial_index),
    FOREIGN KEY (experiment_id) REFERENCES research_experiments(experiment_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_research_trials_experiment
    ON research_trials (experiment_id, trial_index);
"""


def _dumps(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True)


def _loads(value: str | None) -> Any:
    if value is None:
        return None
    return json.loads(value)


class ExperimentStore:
    """Persist experiment metadata, results, fold metrics and errors in SQLite.

    Only metadata and metrics are stored. Historical price data stays in the existing
    ``prices`` table and is identified by asset symbols, date periods and a fingerprint.
    """

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_tables()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def ensure_tables(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.executescript(DDL)

    def save_experiment(self, result: ExperimentResult, include_trials: bool = True) -> None:
        if not isinstance(result, ExperimentResult):
            raise ValueError("result must be an ExperimentResult")
        config = result.config
        row = {
            "experiment_id": config.experiment_id,
            "created_at": result.started_at,
            "finished_at": result.finished_at,
            "name": config.name,
            "strategy": config.strategy,
            "status": result.status,
            "algorithm": config.algorithm,
            "seed": int(config.seed),
            "budget": int(config.budget),
            "assets_json": _dumps(list(config.assets)),
            "config_json": _dumps(config.to_dict()),
            "config_hash": result.config_hash or config.config_hash,
            "dataset_fingerprint": result.dataset_fingerprint,
            "chronology_json": _dumps(result.chronology),
            "data_periods_json": _dumps(result.data_periods),
            "objectives_json": _dumps([objective.to_dict() for objective in config.objectives]),
            "selected_params_json": _dumps(result.selected_params) if result.selected_params is not None else None,
            "validation_metrics_json": _dumps(result.validation_metrics) if result.validation_metrics is not None else None,
            "test_metrics_json": _dumps(result.test_metrics) if result.test_metrics is not None else None,
            "robustness_json": _dumps(result.robustness),
            "nested_walk_forward_json": _dumps(result.nested_walk_forward),
            "rejected_configurations_json": _dumps(result.rejected_configurations),
            "warnings_json": _dumps(result.warnings),
            "errors_json": _dumps(result.errors),
            "metadata_json": _dumps(dict(config.metadata)),
            "software_json": _dumps(result.software),
            "early_stop_reason": result.early_stop_reason,
        }
        columns = ", ".join(row)
        placeholders = ", ".join(f":{name}" for name in row)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    f"INSERT OR REPLACE INTO research_experiments ({columns}) VALUES ({placeholders})",
                    row,
                )
                if include_trials:
                    connection.execute(
                        "DELETE FROM research_trials WHERE experiment_id = ?",
                        (config.experiment_id,),
                    )
                    trial_rows = [
                        (
                            config.experiment_id,
                            int(trial.index),
                            _dumps(trial.params),
                            trial.params_key,
                            trial.status,
                            None if trial.feasible is None else int(bool(trial.feasible)),
                            None if trial.score is None else float(trial.score),
                            None if trial.metrics is None else _dumps(trial.metrics),
                            _dumps(trial.fold_metrics),
                            _dumps(trial.asset_metrics),
                            trial.error,
                            _dumps(trial.warnings),
                            trial.created_at,
                        )
                        for trial in result.trials
                    ]
                    if trial_rows:
                        connection.executemany(
                            """INSERT OR REPLACE INTO research_trials
                               (experiment_id, trial_index, params_json, params_key, status,
                                feasible, score, metrics_json, fold_metrics_json,
                                asset_metrics_json, error, warnings_json, created_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            trial_rows,
                        )

    def save_trial(self, experiment_id: str, trial: Trial) -> None:
        if not isinstance(trial, Trial):
            raise ValueError("trial must be a Trial")
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """INSERT OR REPLACE INTO research_trials
                       (experiment_id, trial_index, params_json, params_key, status,
                        feasible, score, metrics_json, fold_metrics_json,
                        asset_metrics_json, error, warnings_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(experiment_id),
                        int(trial.index),
                        _dumps(trial.params),
                        trial.params_key,
                        trial.status,
                        None if trial.feasible is None else int(bool(trial.feasible)),
                        None if trial.score is None else float(trial.score),
                        None if trial.metrics is None else _dumps(trial.metrics),
                        _dumps(trial.fold_metrics),
                        _dumps(trial.asset_metrics),
                        trial.error,
                        _dumps(trial.warnings),
                        trial.created_at,
                    ),
                )

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM research_experiments WHERE experiment_id = ?",
                (str(experiment_id),),
            ).fetchone()
            if row is None:
                return None
            trial_rows = connection.execute(
                "SELECT * FROM research_trials WHERE experiment_id = ? ORDER BY trial_index",
                (str(experiment_id),),
            ).fetchall()
        record = dict(row)
        parsed = {
            "assets": _loads(record.pop("assets_json")),
            "config": _loads(record.pop("config_json")),
            "chronology": _loads(record.pop("chronology_json")),
            "data_periods": _loads(record.pop("data_periods_json")),
            "objectives": _loads(record.pop("objectives_json")),
            "selected_params": _loads(record.pop("selected_params_json")),
            "validation_metrics": _loads(record.pop("validation_metrics_json")),
            "test_metrics": _loads(record.pop("test_metrics_json")),
            "robustness": _loads(record.pop("robustness_json")),
            "nested_walk_forward": _loads(record.pop("nested_walk_forward_json")),
            "rejected_configurations": _loads(record.pop("rejected_configurations_json")),
            "warnings": _loads(record.pop("warnings_json")),
            "errors": _loads(record.pop("errors_json")),
            "metadata": _loads(record.pop("metadata_json")),
            "software": _loads(record.pop("software_json")),
        }
        record.update(parsed)
        trials = []
        for trial_row in trial_rows:
            item = dict(trial_row)
            trials.append({
                "index": int(item["trial_index"]),
                "params": _loads(item["params_json"]),
                "params_key": item["params_key"],
                "status": item["status"],
                "feasible": None if item["feasible"] is None else bool(item["feasible"]),
                "score": item["score"],
                "metrics": _loads(item["metrics_json"]),
                "fold_metrics": _loads(item["fold_metrics_json"]),
                "asset_metrics": _loads(item["asset_metrics_json"]),
                "error": item["error"],
                "warnings": _loads(item["warnings_json"]),
                "created_at": item["created_at"],
            })
        record["trials"] = trials
        return record

    def load_experiment(self, experiment_id: str) -> dict[str, Any]:
        record = self.get_experiment(experiment_id)
        if record is None:
            raise KeyError(f"experiment not found: {experiment_id}")
        return record

    def load_config(self, experiment_id: str) -> ExperimentConfig:
        record = self.load_experiment(experiment_id)
        return ExperimentConfig.from_dict(record["config"])

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """SELECT experiment_id, created_at, finished_at, name, strategy, status,
                          algorithm, seed, budget, assets_json, selected_params_json,
                          validation_metrics_json, test_metrics_json, errors_json,
                          dataset_fingerprint
                   FROM research_experiments
                   ORDER BY created_at DESC, experiment_id DESC
                   LIMIT ?""",
                (int(limit),),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            results.append({
                "experiment_id": item["experiment_id"],
                "created_at": item["created_at"],
                "finished_at": item["finished_at"],
                "name": item["name"],
                "strategy": item["strategy"],
                "status": item["status"],
                "algorithm": item["algorithm"],
                "seed": item["seed"],
                "budget": item["budget"],
                "assets": _loads(item["assets_json"]),
                "selected_params": _loads(item["selected_params_json"]),
                "validation_metrics": _loads(item["validation_metrics_json"]),
                "test_metrics": _loads(item["test_metrics_json"]),
                "errors": _loads(item["errors_json"]),
                "dataset_fingerprint": item["dataset_fingerprint"],
            })
        return results

    def compare_experiments(
        self,
        experiment_ids: Sequence[str],
        allow_mismatched: bool = False,
    ) -> list[dict[str, Any]]:
        """Load experiments and reject comparisons across different data or test periods."""
        if isinstance(experiment_ids, (str, bytes)) or len(experiment_ids) < 1:
            raise ValueError("supply at least one experiment id")
        records = [self.load_experiment(experiment_id) for experiment_id in experiment_ids]
        if len({record["experiment_id"] for record in records}) != len(records):
            raise ValueError("experiment ids must be unique")
        reference = records[0]
        mismatches = []
        for record in records[1:]:
            if record.get("dataset_fingerprint") != reference.get("dataset_fingerprint"):
                mismatches.append(f"{record['experiment_id']}: different dataset fingerprint")
            if sorted(record.get("assets") or []) != sorted(reference.get("assets") or []):
                mismatches.append(f"{record['experiment_id']}: different asset set")
            ref_test = (reference.get("chronology") or {})
            test = (record.get("chronology") or {})
            if (ref_test.get("test_start"), ref_test.get("test_end")) != (
                test.get("test_start"), test.get("test_end")
            ):
                mismatches.append(f"{record['experiment_id']}: different final test period")
        if mismatches and not allow_mismatched:
            raise ValueError(
                "cannot compare experiments tested on different datasets or periods: "
                + "; ".join(mismatches)
            )
        comparison = []
        for record in records:
            selected_params = record.get("selected_params")
            robustness = record.get("robustness") or {}
            degradation = (robustness.get("out_of_sample_degradation") or {}).get("metrics", {})
            parameter_stability = robustness.get("parameter_stability") or {}
            comparison.append({
                "experiment_id": record["experiment_id"],
                "name": record["name"],
                "strategy": record["strategy"],
                "status": record["status"],
                "algorithm": record["algorithm"],
                "seed": record["seed"],
                "assets": record["assets"],
                "selected_params": selected_params,
                "validation_metrics": record.get("validation_metrics"),
                "test_metrics": record.get("test_metrics"),
                "degradation": degradation,
                "robustness_summary": {
                    "bootstrap_sharpe_ci": (
                        (robustness.get("bootstrap_uncertainty") or {}).get("ci")
                        if (robustness.get("bootstrap_uncertainty") or {}).get("available")
                        else None
                    ),
                    "positive_fold_fraction": (
                        (record.get("validation_metrics") or {}).get("positive_fold_fraction")
                    ),
                    "worst_fold_sharpe": (
                        (record.get("validation_metrics") or {}).get("worst_fold_sharpe")
                    ),
                    "parameter_stability": parameter_stability,
                },
                "dataset_fingerprint": record.get("dataset_fingerprint"),
                "test_period": {
                    "start": (record.get("chronology") or {}).get("test_start"),
                    "end": (record.get("chronology") or {}).get("test_end"),
                },
                "comparable": not mismatches,
                "comparison_warnings": list(mismatches) if allow_mismatched else [],
                "warnings": record.get("warnings") or [],
                "errors": record.get("errors") or [],
            })
        return comparison
