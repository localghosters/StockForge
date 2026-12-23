"""Advanced strategy research and parameter-optimisation engine.

The package reuses the existing strategy interfaces and the backtesting engine. It adds
search-space definitions, chronological validation with a held-out final test period,
multi-objective scoring and Pareto analysis, deterministic optimisers, robustness
analysis, persistence and a CLI.
"""

from optimisation.space import (
    ParameterConstraint,
    ParameterSpec,
    SearchSpace,
    SearchSpaceError,
    canonical_config_key,
    config_hash,
)
from optimisation.evaluation import BacktestSettings, available_strategies
from optimisation.objectives import METRIC_NAMES, ObjectiveSpec, pareto_front

__all__ = [
    "BacktestSettings",
    "METRIC_NAMES",
    "ObjectiveSpec",
    "ParameterConstraint",
    "ParameterSpec",
    "SearchSpace",
    "SearchSpaceError",
    "available_strategies",
    "canonical_config_key",
    "config_hash",
    "pareto_front",
]
