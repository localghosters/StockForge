"""Chronological partitions: validation windows inside research data and a held-out test."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from optimisation.evaluation import FoldSpec


@dataclass(frozen=True)
class ChronologySettings:
    """Explicit separation between research (train/validation) and final test data.

    When ``test_start`` is supplied, all observations on or after it form the final test
    period and are never used to select parameters. Otherwise the last ``test_fraction``
    of observations is reserved as the final test period. Within the earlier research
    period, ``n_validation_folds`` sequential validation windows of ``validation_size``
    observations are scored; each fold's history ends an ``embargo`` number of
    observations before its validation window. Expanding or rolling history is supported.
    """

    test_fraction: float = 0.2
    test_start: str | None = None
    test_end: str | None = None
    n_validation_folds: int = 3
    validation_size: int = 63
    embargo: int = 0
    expanding: bool = True
    train_size: int | None = None
    outer_test_size: int | None = None
    outer_step_size: int | None = None

    def __post_init__(self):
        if isinstance(self.test_fraction, (bool, np.bool_)) or not isinstance(
            self.test_fraction, (int, float, np.integer, np.floating)
        ):
            raise ValueError("test_fraction must be numeric")
        if not math.isfinite(float(self.test_fraction)) or not 0 < float(self.test_fraction) < 1:
            raise ValueError("test_fraction must be strictly between zero and one")
        for name in ("n_validation_folds", "validation_size", "embargo"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.n_validation_folds < 1:
            raise ValueError("n_validation_folds must be at least one")
        if self.validation_size < 2:
            raise ValueError("validation_size must be at least two observations")
        if self.embargo < 0:
            raise ValueError("embargo must be nonnegative")
        if not isinstance(self.expanding, (bool, np.bool_)):
            raise ValueError("expanding must be a boolean")
        for name in ("train_size", "outer_test_size", "outer_step_size"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        for name in ("test_start", "test_end"):
            value = getattr(self, name)
            if value is not None:
                try:
                    pd.Timestamp(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} must be a valid date") from exc
        if self.test_start is not None and self.test_end is not None:
            if pd.Timestamp(self.test_start) > pd.Timestamp(self.test_end):
                raise ValueError("test_start cannot be after test_end")

    def to_dict(self) -> dict:
        return {
            "test_fraction": float(self.test_fraction),
            "test_start": self.test_start,
            "test_end": self.test_end,
            "n_validation_folds": int(self.n_validation_folds),
            "validation_size": int(self.validation_size),
            "embargo": int(self.embargo),
            "expanding": bool(self.expanding),
            "train_size": self.train_size,
            "outer_test_size": self.outer_test_size,
            "outer_step_size": self.outer_step_size,
        }


def chronology_from_dict(data: dict[str, Any]) -> ChronologySettings:
    if not isinstance(data, dict):
        raise ValueError("chronology settings must be a mapping")
    return ChronologySettings(**data)


@dataclass(frozen=True)
class ChronologicalPartition:
    research_start: pd.Timestamp
    research_end: pd.Timestamp
    folds: tuple[FoldSpec, ...]
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    test_observations: int
    research_observations: int

    def to_dict(self) -> dict:
        return {
            "research_start": self.research_start.isoformat(),
            "research_end": self.research_end.isoformat(),
            "validation_folds": [
                {"start": fold.start.isoformat(), "end": fold.end.isoformat()}
                for fold in self.folds
            ],
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
            "test_observations": self.test_observations,
            "research_observations": self.research_observations,
        }


def chronological_partition(index: pd.Index, chronology: ChronologySettings) -> ChronologicalPartition:
    """Split an ordered date index into research validation folds and a final test set."""
    if not isinstance(chronology, ChronologySettings):
        raise ValueError("chronology must be ChronologySettings")
    if not isinstance(index, pd.Index) or len(index) == 0:
        raise ValueError("index must be a non-empty pandas Index")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("chronology index must be unique and sorted chronologically")
    if chronology.test_start is not None:
        test_start_value = pd.Timestamp(chronology.test_start)
        research_values = index[index < test_start_value]
        test_values = index[index >= test_start_value]
    else:
        n_test = max(1, int(round(len(index) * float(chronology.test_fraction))))
        if n_test >= len(index):
            raise ValueError("test_fraction reserves the entire index")
        research_values = index[:-n_test]
        test_values = index[-n_test:]
    if chronology.test_end is not None:
        test_values = test_values[test_values <= pd.Timestamp(chronology.test_end)]
    if len(research_values) == 0:
        raise ValueError("no research observations remain before the final test period")
    if len(test_values) == 0:
        raise ValueError("no final test observations remain in the configured test period")

    validation_size = int(chronology.validation_size)
    n_folds = int(chronology.n_validation_folds)
    anchor = len(research_values) - n_folds * validation_size
    if anchor < 2:
        raise ValueError(
            "insufficient research observations for validation folds and warm-up; "
            f"need at least {n_folds * validation_size + 2} before the test period, "
            f"got {len(research_values)}"
        )
    folds = []
    for fold_index in range(n_folds):
        validation_start = anchor + fold_index * validation_size
        validation_end = validation_start + validation_size
        history_end = validation_start - int(chronology.embargo)
        if history_end < 2:
            raise ValueError("embargo leaves too little history before a validation fold")
        if not chronology.expanding:
            train_size = int(chronology.train_size) if chronology.train_size else anchor
            history_end = max(history_end, train_size + int(chronology.embargo))
            validation_start = history_end + int(chronology.embargo)
            validation_end = validation_start + validation_size
            if validation_end > len(research_values):
                raise ValueError("rolling train_size, embargo and validation_size exceed research data")
        validation_index = research_values[validation_start:validation_end]
        if len(validation_index) != validation_size:
            raise ValueError("validation fold is shorter than validation_size")
        folds.append(FoldSpec(start=validation_index[0], end=validation_index[-1]))
    if len(test_values) < 2:
        raise ValueError("final test period needs at least two observations")
    return ChronologicalPartition(
        research_start=research_values[0],
        research_end=research_values[-1],
        folds=tuple(folds),
        test_start=test_values[0],
        test_end=test_values[-1],
        test_observations=int(len(test_values)),
        research_observations=int(len(research_values)),
    )


@dataclass(frozen=True)
class NestedFold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def to_dict(self) -> dict:
        return {name: pd.Timestamp(getattr(self, name)).isoformat() for name in (
            "train_start", "train_end", "validation_start", "validation_end", "test_start", "test_end"
        )}


def nested_walk_forward_folds(index: pd.Index, chronology: ChronologySettings) -> tuple[NestedFold, ...]:
    """Outer walk-forward folds inside the research period, reusing existing split logic.

    The final test period (after ``research_end``) is not part of this index and cannot be
    seen by outer-fold selection or evaluation.
    """
    from research.validation import WalkForwardStrategyConfig, walk_forward_strategy_splits

    if not isinstance(index, pd.Index) or len(index) == 0:
        raise ValueError("nested walk-forward index must be non-empty")
    if not isinstance(chronology, ChronologySettings):
        raise ValueError("chronology must be ChronologySettings")
    train_size = int(chronology.train_size) if chronology.train_size else max(2, len(index) // 3)
    validation_size = int(chronology.validation_size)
    test_size = int(chronology.outer_test_size) if chronology.outer_test_size else max(2, len(index) // 6)
    step_size = int(chronology.outer_step_size) if chronology.outer_step_size else test_size
    config = WalkForwardStrategyConfig(
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
        step_size=step_size,
        expanding=bool(chronology.expanding),
        embargo=int(chronology.embargo),
    )
    folds = []
    for train, validation, test in walk_forward_strategy_splits(index, config):
        folds.append(NestedFold(
            train_start=pd.Timestamp(train[0]),
            train_end=pd.Timestamp(train[-1]),
            validation_start=pd.Timestamp(validation[0]),
            validation_end=pd.Timestamp(validation[-1]),
            test_start=pd.Timestamp(test[0]),
            test_end=pd.Timestamp(test[-1]),
        ))
    if not folds:
        raise ValueError(
            "nested walk-forward settings produced no folds; increase research data or reduce "
            "validation_size/outer_test_size/train_size"
        )
    return tuple(folds)
