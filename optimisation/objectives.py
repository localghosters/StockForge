"""Performance metrics, objective definitions, feasibility constraints and Pareto analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from portfolio.metrics import annual_return, max_drawdown, sharpe_ratio, total_return

PERIODS_PER_YEAR = 252
METRIC_NAMES = (
    "sharpe",
    "sortino",
    "calmar",
    "total_return",
    "annual_return",
    "max_drawdown",
    "volatility",
    "turnover",
    "transaction_cost",
    "exposure",
    "concentration",
    "robustness",
)


def strategy_metrics(
    result: pd.DataFrame,
    fee_rate: float = 0.0,
    risk_free_rate: float = 0.0,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, float]:
    """Calculate risk/return/trading metrics from a backtest result frame.

    All values are descriptive historical figures. ``transaction_cost`` is the summed
    per-period cost fraction of starting capital paid over the period; ``turnover`` is the
    summed absolute position change. ``concentration`` is the mean squared absolute
    position (an HHI-style single-asset exposure measure). ``robustness`` is filled in by
    the chronological evaluator; for one period it equals Sharpe.
    """
    if not isinstance(result, pd.DataFrame) or result.empty:
        raise ValueError("backtest result must be a non-empty DataFrame")
    if "strategy_return" not in result or "equity" not in result:
        raise ValueError("backtest result must contain strategy_return and equity columns")
    try:
        fee_rate = float(fee_rate)
        risk_free_rate = float(risk_free_rate)
        periods_per_year = float(periods_per_year)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fee_rate, risk_free_rate and periods_per_year must be numeric") from exc
    if not math.isfinite(fee_rate) or fee_rate < 0:
        raise ValueError("fee_rate must be finite and nonnegative")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be finite and positive")

    returns = pd.to_numeric(result["strategy_return"], errors="coerce").fillna(0.0).astype(float)
    equity = pd.to_numeric(result["equity"], errors="coerce").astype(float).dropna()
    if returns.empty or equity.empty or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("backtest returns must be finite and non-empty")
    if not np.isfinite(equity.to_numpy()).all() or (equity <= 0).any():
        raise ValueError("backtest equity must be finite and positive")

    standard_deviation = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    volatility = standard_deviation * math.sqrt(periods_per_year)
    growth = float(annual_return(equity))
    drawdown = float(max_drawdown(equity))
    sharpe = float(sharpe_ratio(returns, risk_free_rate))

    excess = returns - risk_free_rate / periods_per_year
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2)))
    if len(returns) > 1 and downside_deviation > 0:
        sortino = float(excess.mean() / downside_deviation * math.sqrt(periods_per_year))
    else:
        sortino = 0.0
    calmar = float(growth / abs(drawdown)) if drawdown < 0 else 0.0

    if "trade" in result:
        trade = pd.to_numeric(result["trade"], errors="coerce").fillna(0.0).astype(float)
        if not np.isfinite(trade.to_numpy()).all() or (trade < 0).any():
            raise ValueError("trade turnover must be finite and nonnegative")
        turnover = float(trade.sum())
    else:
        trade = pd.Series(0.0, index=result.index)
        turnover = 0.0

    if "execution_cost_fraction" in result and fee_rate == 0:
        cost = pd.to_numeric(result["execution_cost_fraction"], errors="coerce").fillna(0.0).astype(float)
        if not np.isfinite(cost.to_numpy()).all() or (cost < 0).any():
            raise ValueError("execution costs must be finite and nonnegative")
        transaction_cost = float(cost.sum())
    else:
        transaction_cost = float(turnover * fee_rate)

    if "position" in result:
        position = pd.to_numeric(result["position"], errors="coerce").fillna(0.0).astype(float)
        if not np.isfinite(position.to_numpy()).all():
            raise ValueError("positions must be finite")
        exposure = float(position.abs().mean())
        concentration = float((position ** 2).mean())
    else:
        exposure = 0.0
        concentration = 0.0

    metrics = {
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "total_return": float(total_return(equity)),
        "annual_return": growth,
        "max_drawdown": drawdown,
        "volatility": float(volatility),
        "turnover": turnover,
        "transaction_cost": transaction_cost,
        "exposure": exposure,
        "concentration": concentration,
        "robustness": sharpe,
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("metric calculation produced a non-finite value")
    return metrics


@dataclass(frozen=True)
class ObjectiveSpec:
    """One optimisation objective with optional hard bounds.

    ``direction`` is ``max`` or ``min``. ``minimum``/``maximum`` define feasibility
    constraints on the observed metric; infeasible trials are kept and flagged, never
    silently dropped. The scalar score is the transparent weighted sum of direction-signed
    raw metrics divided by total weight, so units are those of the metrics themselves.
    """

    metric: str
    direction: str = "max"
    weight: float = 1.0
    minimum: float | None = None
    maximum: float | None = None
    name: str | None = None

    def __post_init__(self):
        if self.metric not in METRIC_NAMES:
            raise ValueError(f"unknown objective metric {self.metric!r}; choose from {', '.join(METRIC_NAMES)}")
        if self.direction not in {"max", "min"}:
            raise ValueError("objective direction must be 'max' or 'min'")
        if isinstance(self.weight, (bool, np.bool_)) or not isinstance(
            self.weight, (int, float, np.integer, np.floating)
        ):
            raise ValueError("objective weight must be numeric")
        if not math.isfinite(float(self.weight)) or float(self.weight) < 0:
            raise ValueError("objective weight must be finite and nonnegative")
        for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
            if bound is not None:
                if isinstance(bound, (bool, np.bool_)) or not isinstance(
                    bound, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(f"objective {label} must be numeric")
                if not math.isfinite(float(bound)):
                    raise ValueError(f"objective {label} must be finite")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("objective minimum cannot exceed maximum")
        if self.name is None:
            object.__setattr__(self, "name", self.metric)

    @property
    def sign(self) -> int:
        return 1 if self.direction == "max" else -1

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "metric": self.metric,
            "direction": self.direction,
            "weight": self.weight,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


def validate_objectives(objectives: Sequence[ObjectiveSpec]) -> tuple[ObjectiveSpec, ...]:
    objectives = tuple(objectives)
    if not objectives:
        raise ValueError("at least one objective is required")
    if any(not isinstance(item, ObjectiveSpec) for item in objectives):
        raise ValueError("objectives must be ObjectiveSpec objects")
    if sum(float(item.weight) for item in objectives) <= 0:
        raise ValueError("objective weights must sum to a positive value")
    return objectives


def evaluate_objectives(
    metrics: Mapping[str, Any],
    objectives: Sequence[ObjectiveSpec],
) -> dict[str, Any]:
    """Return per-objective values, hard-constraint violations and the weighted score."""
    objectives = validate_objectives(objectives)
    details = {}
    violations = []
    weighted = 0.0
    weight_total = 0.0
    for objective in objectives:
        value = metrics.get(objective.metric)
        if value is None or isinstance(value, (bool, np.bool_)):
            raise ValueError(f"metric {objective.metric!r} is missing from the evaluation")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"metric {objective.metric!r} is not numeric") from exc
        if not math.isfinite(number):
            raise ValueError(f"metric {objective.metric!r} is not finite")
        detail = {
            "metric": objective.metric,
            "value": number,
            "direction": objective.direction,
            "weight": float(objective.weight),
            "satisfied": True,
        }
        if objective.minimum is not None and number < float(objective.minimum):
            detail["satisfied"] = False
            violations.append(f"{objective.metric} {number:.6g} is below minimum {float(objective.minimum):.6g}")
        if objective.maximum is not None and number > float(objective.maximum):
            detail["satisfied"] = False
            violations.append(f"{objective.metric} {number:.6g} is above maximum {float(objective.maximum):.6g}")
        details[objective.name or objective.metric] = detail
        weighted += objective.sign * float(objective.weight) * number
        weight_total += float(objective.weight)
    return {
        "details": details,
        "feasible": not violations,
        "violations": violations,
        "score": float(weighted / weight_total) if not violations else None,
    }


def _objective_vectors(rows: Sequence[Mapping[str, Any]], objectives: Sequence[ObjectiveSpec]):
    vectors = []
    for row in rows:
        if row.get("feasible") is False:
            vectors.append(None)
            continue
        metrics = row.get("metrics")
        if metrics is None and row.get("score") is None:
            vectors.append(None)
            continue
        if not isinstance(metrics, Mapping):
            raise ValueError("Pareto rows with metrics must contain a metrics mapping")
        vector = []
        for objective in objectives:
            value = metrics.get(objective.metric)
            if value is None:
                vector = None
                break
            number = float(value)
            if not math.isfinite(number):
                vector = None
                break
            vector.append(number)
        vectors.append(tuple(vector) if vector is not None else None)
    return vectors


def pareto_front(
    rows: Sequence[Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
) -> list[int]:
    """Return indices of non-dominated feasible rows.

    Row A dominates row B when A is at least as good on every objective and strictly
    better on at least one. Equal objective vectors do not dominate each other. Rows that
    are infeasible or lack a finite metric are excluded.
    """
    objectives = validate_objectives(objectives)
    vectors = _objective_vectors(rows, objectives)
    signs = [objective.sign for objective in objectives]
    front = []
    for i, first in enumerate(vectors):
        if first is None:
            continue
        dominated = False
        for j, second in enumerate(vectors):
            if i == j or second is None:
                continue
            at_least_as_good = all(
                signs[k] * second[k] >= signs[k] * first[k] for k in range(len(objectives))
            )
            strictly_better = any(
                signs[k] * second[k] > signs[k] * first[k] for k in range(len(objectives))
            )
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front
