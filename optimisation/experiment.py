"""Experiment configuration, trial and result records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import platform
import uuid
from typing import Any, Mapping

import numpy as np
import pandas as pd

from optimisation.chronology import ChronologySettings, chronology_from_dict
from optimisation.evaluation import (
    BacktestSettings,
    available_strategies,
    backtest_settings_from_dict,
)
from optimisation.objectives import ObjectiveSpec, validate_objectives
from optimisation.space import (
    ParameterConstraint,
    ParameterSpec,
    SearchSpace,
    SearchSpaceError,
    canonical_config_key,
    config_hash,
    constraints_from_dicts,
    _json_safe,
)


ALGORITHMS = ("grid", "random", "bayesian", "walk_forward")
EXPERIMENT_STATUSES = ("created", "running", "completed", "completed_with_errors", "failed")


def make_experiment_id(prefix: str = "exp") -> str:
    """Create a unique, sortable experiment identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete, reproducible definition of an optimisation experiment."""

    experiment_id: str
    name: str
    strategy: str
    search_space: SearchSpace
    assets: tuple[str, ...]
    start: str
    end: str | None
    backtest: BacktestSettings
    chronology: ChronologySettings
    objectives: tuple[ObjectiveSpec, ...]
    algorithm: str = "grid"
    budget: int = 20
    seed: int = 42
    constraints: tuple[ParameterConstraint, ...] = ()
    early_stop_patience: int | None = None
    robustness: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if any(character.isspace() for character in self.experiment_id):
            raise ValueError("experiment_id cannot contain whitespace")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("experiment name must be a non-empty string")
        if self.strategy not in available_strategies():
            raise ValueError(
                f"unknown strategy {self.strategy!r}; available: {', '.join(available_strategies())}"
            )
        if not isinstance(self.search_space, SearchSpace):
            raise ValueError("search_space must be a SearchSpace")
        if isinstance(self.assets, (str, bytes)) or not isinstance(self.assets, (tuple, list)):
            raise ValueError("assets must be a sequence of ticker symbols")
        assets = []
        for asset in self.assets:
            text = str(asset).strip().upper()
            if not text:
                raise ValueError("asset names cannot be empty")
            assets.append(text)
        if not assets:
            raise ValueError("at least one asset is required")
        if len(set(assets)) != len(assets):
            raise ValueError("asset names must be unique")
        object.__setattr__(self, "assets", tuple(assets))
        try:
            pd.Timestamp(self.start)
        except (TypeError, ValueError) as exc:
            raise ValueError("start must be a valid date") from exc
        if self.end is not None:
            try:
                pd.Timestamp(self.end)
            except (TypeError, ValueError) as exc:
                raise ValueError("end must be a valid date") from exc
            if pd.Timestamp(self.end) < pd.Timestamp(self.start):
                raise ValueError("end cannot be before start")
        if not isinstance(self.backtest, BacktestSettings):
            raise ValueError("backtest must be BacktestSettings")
        if not isinstance(self.chronology, ChronologySettings):
            raise ValueError("chronology must be ChronologySettings")
        objectives = validate_objectives(tuple(self.objectives))
        object.__setattr__(self, "objectives", objectives)
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {', '.join(ALGORITHMS)}")
        if isinstance(self.budget, (bool, np.bool_)) or not isinstance(self.budget, (int, np.integer)) or self.budget < 1:
            raise ValueError("budget must be a positive integer")
        if isinstance(self.seed, (bool, np.bool_)) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        constraints = tuple(self.constraints)
        if any(not isinstance(constraint, ParameterConstraint) for constraint in constraints):
            raise ValueError("constraints must be ParameterConstraint objects")
        object.__setattr__(self, "constraints", constraints)
        if self.early_stop_patience is not None:
            if (isinstance(self.early_stop_patience, (bool, np.bool_))
                    or not isinstance(self.early_stop_patience, (int, np.integer))
                    or self.early_stop_patience < 1):
                raise ValueError("early_stop_patience must be a positive integer or None")
        if not isinstance(self.robustness, (bool, np.bool_)):
            raise ValueError("robustness must be a boolean")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        try:
            metadata = _json_safe(dict(self.metadata))
        except TypeError as exc:
            raise ValueError(f"metadata must be JSON serialisable: {exc}") from exc
        object.__setattr__(self, "metadata", metadata)

    @property
    def config_hash(self) -> str:
        return config_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "strategy": self.strategy,
            "search_space": {
                "parameters": [spec.to_dict() for spec in self.search_space.parameters]
            },
            "assets": list(self.assets),
            "start": str(self.start),
            "end": None if self.end is None else str(self.end),
            "backtest": self.backtest.to_dict(),
            "chronology": self.chronology.to_dict(),
            "objectives": [objective.to_dict() for objective in self.objectives],
            "algorithm": self.algorithm,
            "budget": int(self.budget),
            "seed": int(self.seed),
            "constraints": [constraint.to_dict() for constraint in self.constraints],
            "early_stop_patience": self.early_stop_patience,
            "robustness": bool(self.robustness),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        if not isinstance(data, Mapping):
            raise ValueError("experiment configuration must be a mapping")
        try:
            space_data = data["search_space"]
            if not isinstance(space_data, Mapping) or "parameters" not in space_data:
                raise SearchSpaceError("search_space must contain a parameters list")
            specs = []
            for entry in space_data["parameters"]:
                if not isinstance(entry, Mapping):
                    raise SearchSpaceError("parameter specs must be mappings")
                specs.append(ParameterSpec(
                    name=str(entry["name"]),
                    kind=str(entry["kind"]),
                    values=tuple(entry.get("values") or ()),
                    low=entry.get("low"),
                    high=entry.get("high"),
                    step=entry.get("step"),
                ))
            search_space = SearchSpace(tuple(specs))
            objectives = tuple(
                ObjectiveSpec(
                    metric=str(item["metric"]),
                    direction=str(item.get("direction", "max")),
                    weight=float(item.get("weight", 1.0)),
                    minimum=item.get("minimum"),
                    maximum=item.get("maximum"),
                    name=item.get("name"),
                )
                for item in data["objectives"]
            )
            constraints = constraints_from_dicts(data.get("constraints", []))
            return cls(
                experiment_id=str(data["experiment_id"]),
                name=str(data["name"]),
                strategy=str(data["strategy"]),
                search_space=search_space,
                assets=tuple(data["assets"]),
                start=str(data["start"]),
                end=None if data.get("end") is None else str(data["end"]),
                backtest=backtest_settings_from_dict(data["backtest"]),
                chronology=chronology_from_dict(data["chronology"]),
                objectives=objectives,
                algorithm=str(data.get("algorithm", "grid")),
                budget=int(data.get("budget", 20)),
                seed=int(data.get("seed", 42)),
                constraints=constraints,
                early_stop_patience=data.get("early_stop_patience"),
                robustness=bool(data.get("robustness", True)),
                metadata=data.get("metadata", {}),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid experiment configuration: {exc}") from exc


@dataclass
class Trial:
    index: int
    params: dict[str, Any]
    params_key: str
    status: str
    feasible: bool | None
    score: float | None
    metrics: dict[str, float] | None = None
    fold_metrics: list[dict[str, Any]] = field(default_factory=list)
    asset_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "params": _json_safe(self.params),
            "params_key": self.params_key,
            "status": self.status,
            "feasible": self.feasible,
            "score": None if self.score is None else float(self.score),
            "metrics": _json_safe(self.metrics) if self.metrics is not None else None,
            "fold_metrics": _json_safe(self.fold_metrics),
            "asset_metrics": _json_safe(self.asset_metrics),
            "error": self.error,
            "warnings": list(self.warnings),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Trial":
        return cls(
            index=int(data["index"]),
            params=dict(data.get("params") or {}),
            params_key=str(data.get("params_key") or canonical_config_key(data.get("params") or {})),
            status=str(data["status"]),
            feasible=data.get("feasible"),
            score=None if data.get("score") is None else float(data["score"]),
            metrics=data.get("metrics"),
            fold_metrics=list(data.get("fold_metrics") or []),
            asset_metrics=dict(data.get("asset_metrics") or {}),
            error=data.get("error"),
            warnings=list(data.get("warnings") or []),
            created_at=str(data.get("created_at", "")),
        )


def _software_versions() -> dict[str, str]:
    try:
        from stockforge import __version__ as stockforge_version
    except Exception:  # pragma: no cover - only used for metadata
        stockforge_version = "unknown"
    return {
        "stockforge": str(stockforge_version),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    status: str = "created"
    trials: list[Trial] = field(default_factory=list)
    selected_params: dict[str, Any] | None = None
    selected_trial_index: int | None = None
    validation_metrics: dict[str, float] | None = None
    validation_fold_metrics: list[dict[str, Any]] = field(default_factory=list)
    validation_asset_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    test_metrics: dict[str, float] | None = None
    test_asset_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    nested_walk_forward: list[dict[str, Any]] = field(default_factory=list)
    robustness: dict[str, Any] = field(default_factory=dict)
    rejected_configurations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    early_stop_reason: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    dataset_fingerprint: str | None = None
    data_periods: dict[str, Any] = field(default_factory=dict)
    chronology: dict[str, Any] = field(default_factory=dict)
    config_hash: str | None = None
    software: dict[str, str] = field(default_factory=_software_versions)

    def trial_dicts(self) -> list[dict[str, Any]]:
        return [trial.to_dict() for trial in self.trials]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "status": self.status,
            "trials": self.trial_dicts(),
            "selected_params": _json_safe(self.selected_params) if self.selected_params is not None else None,
            "selected_trial_index": self.selected_trial_index,
            "validation_metrics": _json_safe(self.validation_metrics) if self.validation_metrics is not None else None,
            "validation_fold_metrics": _json_safe(self.validation_fold_metrics),
            "validation_asset_metrics": _json_safe(self.validation_asset_metrics),
            "test_metrics": _json_safe(self.test_metrics) if self.test_metrics is not None else None,
            "test_asset_metrics": _json_safe(self.test_asset_metrics),
            "nested_walk_forward": _json_safe(self.nested_walk_forward),
            "robustness": _json_safe(self.robustness),
            "rejected_configurations": _json_safe(self.rejected_configurations),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "early_stop_reason": self.early_stop_reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "dataset_fingerprint": self.dataset_fingerprint,
            "data_periods": _json_safe(self.data_periods),
            "chronology": _json_safe(self.chronology),
            "config_hash": self.config_hash,
            "software": dict(self.software),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "experiment_id": self.config.experiment_id,
            "name": self.config.name,
            "strategy": self.config.strategy,
            "assets": list(self.config.assets),
            "status": self.status,
            "algorithm": self.config.algorithm,
            "seed": self.config.seed,
            "budget": self.config.budget,
            "trials": len(self.trials),
            "selected_params": self.selected_params,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "dataset_fingerprint": self.dataset_fingerprint,
            "config_hash": self.config_hash,
        }
