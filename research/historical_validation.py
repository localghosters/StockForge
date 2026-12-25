"""Reproducible cost, slippage and chronological portfolio validation scenarios."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from backtesting.execution import ExecutionCostModel
from data.benchmarks import BenchmarkDataset
from data.dataset import fingerprint_dataset
from data.evaluation import evaluation_profile
from data.universe import PointInTimeUniverse
from optimisation.chronology import (
    ChronologicalPartition,
    ChronologySettings,
    chronological_partition,
)
from portfolio.engine_v3 import PortfolioEngineConfig, PortfolioEngineV3
from portfolio.risk import analyze_portfolio
from reporting.models import ReportModel, make_report_id


_FILL_MODES = {"next_open", "close"}
_ALIGNMENT_MODES = {"strict", "intersection"}


def _finite_nonnegative(value: Any, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite nonnegative number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{field_name} must be a finite nonnegative number")
    return numeric


@dataclass(frozen=True)
class ValidationScenario:
    """Pre-registered commission, spread, slippage and impact assumptions."""

    scenario_id: str
    name: str
    commission_rate: float = 0.0
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    impact_bps: float = 0.0
    impact_power: float = 1.0

    def __post_init__(self) -> None:
        scenario_id = str(self.scenario_id).strip()
        name = str(self.name).strip()
        if not scenario_id or any(character.isspace() for character in scenario_id):
            raise ValueError("scenario_id must be non-empty and contain no whitespace")
        if not name:
            raise ValueError("scenario name must be non-empty")
        object.__setattr__(self, "scenario_id", scenario_id)
        object.__setattr__(self, "name", name)
        for field_name in (
            "commission_rate",
            "spread_bps",
            "slippage_bps",
            "impact_bps",
            "impact_power",
        ):
            object.__setattr__(
                self,
                field_name,
                _finite_nonnegative(getattr(self, field_name), field_name),
            )
        if self.impact_power <= 0:
            raise ValueError("impact_power must be positive")

    def execution_cost_model(self) -> ExecutionCostModel:
        return ExecutionCostModel(
            commission_percent=self.commission_rate,
            spread_bps=self.spread_bps,
            slippage_bps=self.slippage_bps,
            impact_bps=self.impact_bps,
            impact_power=self.impact_power,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HistoricalValidationConfig:
    """Chronology, reporting and scenario-selection policy for one study."""

    market: str
    chronology: ChronologySettings
    scenarios: tuple[ValidationScenario, ...]
    holdout_scenario_id: str
    fill: str = "next_open"
    initial_capital: float = 100000.0
    cash_rate: float = 0.0
    risk_free_rate: float = 0.0
    periods_per_year: int = 252
    benchmark_alignment: str = "strict"
    require_verified_universe: bool = True
    require_verified_benchmark: bool = False

    def __post_init__(self) -> None:
        market = str(self.market).strip()
        if not market:
            raise ValueError("market must be non-empty")
        if not isinstance(self.chronology, ChronologySettings):
            raise ValueError("chronology must be ChronologySettings")
        if isinstance(self.scenarios, (str, bytes)):
            raise ValueError("scenarios must be a sequence of ValidationScenario values")
        scenarios = tuple(self.scenarios)
        if not scenarios or any(not isinstance(item, ValidationScenario) for item in scenarios):
            raise ValueError("at least one ValidationScenario is required")
        scenario_ids = [item.scenario_id for item in scenarios]
        if len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("scenario ids must be unique")
        holdout_id = str(self.holdout_scenario_id).strip()
        if holdout_id not in scenario_ids:
            raise ValueError("holdout_scenario_id must name a configured scenario")
        if self.fill not in _FILL_MODES:
            raise ValueError("fill must be next_open or close")
        if self.benchmark_alignment not in _ALIGNMENT_MODES:
            raise ValueError("benchmark_alignment must be strict or intersection")
        if not isinstance(self.require_verified_universe, bool):
            raise ValueError("require_verified_universe must be a boolean")
        if not isinstance(self.require_verified_benchmark, bool):
            raise ValueError("require_verified_benchmark must be a boolean")
        capital = _finite_nonnegative(self.initial_capital, "initial_capital")
        if capital <= 0:
            raise ValueError("initial_capital must be positive")
        cash_rate = _finite_nonnegative(self.cash_rate, "cash_rate")
        try:
            risk_free_rate = float(self.risk_free_rate)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("risk_free_rate must be finite") from exc
        if isinstance(self.risk_free_rate, bool) or not math.isfinite(risk_free_rate):
            raise ValueError("risk_free_rate must be finite")
        if (
            isinstance(self.periods_per_year, (bool, np.bool_))
            or not isinstance(self.periods_per_year, (int, np.integer))
            or self.periods_per_year < 1
        ):
            raise ValueError("periods_per_year must be a positive integer")
        object.__setattr__(self, "market", market)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "holdout_scenario_id", holdout_id)
        object.__setattr__(self, "initial_capital", capital)
        object.__setattr__(self, "cash_rate", cash_rate)
        object.__setattr__(self, "risk_free_rate", risk_free_rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "market": self.market,
            "chronology": self.chronology.to_dict(),
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "holdout_scenario_id": self.holdout_scenario_id,
            "fill": self.fill,
            "initial_capital": self.initial_capital,
            "cash_rate": self.cash_rate,
            "risk_free_rate": self.risk_free_rate,
            "periods_per_year": int(self.periods_per_year),
            "benchmark_alignment": self.benchmark_alignment,
            "require_verified_universe": self.require_verified_universe,
            "require_verified_benchmark": self.require_verified_benchmark,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HistoricalValidationConfig":
        if not isinstance(payload, Mapping):
            raise ValueError("validation configuration must be a mapping")
        try:
            chronology_data = payload["chronology"]
            if not isinstance(chronology_data, Mapping):
                raise ValueError("chronology must be an object")
            chronology = ChronologySettings(**dict(chronology_data))
            scenarios_data = payload["scenarios"]
            if not isinstance(scenarios_data, list):
                raise ValueError("scenarios must be a list")
            scenarios = tuple(ValidationScenario(**item) for item in scenarios_data)
            return cls(
                market=payload["market"],
                chronology=chronology,
                scenarios=scenarios,
                holdout_scenario_id=payload["holdout_scenario_id"],
                fill=payload.get("fill", "next_open"),
                initial_capital=payload.get("initial_capital", 100000.0),
                cash_rate=payload.get("cash_rate", 0.0),
                risk_free_rate=payload.get("risk_free_rate", 0.0),
                periods_per_year=payload.get("periods_per_year", 252),
                benchmark_alignment=payload.get("benchmark_alignment", "strict"),
                require_verified_universe=payload.get("require_verified_universe", True),
                require_verified_benchmark=payload.get("require_verified_benchmark", False),
            )
        except KeyError as exc:
            raise ValueError(f"validation configuration missing {exc.args[0]!r}") from exc


def _common_price_index(prices: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
    if not isinstance(prices, Mapping) or not prices:
        raise ValueError("prices must be a non-empty mapping of asset to OHLCV frame")
    indexes: list[pd.DatetimeIndex] = []
    for asset, frame in prices.items():
        if not isinstance(asset, str) or not asset.strip():
            raise ValueError("price mapping asset names must be non-empty strings")
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"{asset}: prices must be a non-empty DataFrame")
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f"{asset}: prices must use a DatetimeIndex")
        if frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f"{asset}: price dates must be unique and non-missing")
        if not frame.index.is_monotonic_increasing:
            raise ValueError(f"{asset}: price dates must be sorted")
        indexes.append(frame.index)
    common = set.intersection(*(set(index) for index in indexes))
    if len(common) < 2:
        raise ValueError("price datasets must have at least two common dates")
    return pd.DatetimeIndex(sorted(common))


def _validate_target_history(target_weights: pd.DataFrame, index: pd.DatetimeIndex) -> None:
    if not isinstance(target_weights, pd.DataFrame):
        raise ValueError("target_weights must be a DataFrame")
    if not isinstance(target_weights.index, pd.DatetimeIndex):
        raise ValueError("target weight dates must use a DatetimeIndex")
    if target_weights.index.has_duplicates or target_weights.index.hasnans:
        raise ValueError("target weight dates must be unique and non-missing")
    if not target_weights.index.is_monotonic_increasing:
        raise ValueError("target weight dates must be sorted")
    unknown = target_weights.index.difference(index)
    if len(unknown):
        raise ValueError(
            "target weights contain dates outside the common price history; "
            f"found {len(unknown)} observations"
        )
    if target_weights.empty:
        raise ValueError("target_weights must contain at least one decision date")


def _partition_windows(partition: ChronologicalPartition) -> list[dict[str, Any]]:
    return [
        {
            "fold": position,
            "start": fold.start.isoformat(),
            "end": fold.end.isoformat(),
        }
        for position, fold in enumerate(partition.folds, start=1)
    ]


def _regime_summary(
    daily: pd.DataFrame,
    labels: pd.Series | None,
    config: HistoricalValidationConfig,
) -> dict[str, Any] | None:
    if labels is None:
        return None
    if not isinstance(labels, pd.Series):
        raise ValueError("regime_labels must be a pandas Series")
    if not isinstance(labels.index, pd.DatetimeIndex):
        raise ValueError("regime label dates must use a DatetimeIndex")
    if labels.index.has_duplicates or labels.index.hasnans:
        raise ValueError("regime label dates must be unique and non-missing")
    if not labels.index.is_monotonic_increasing:
        raise ValueError("regime label dates must be sorted")
    scored = daily["portfolio_return"].iloc[1:].dropna()
    aligned = labels.reindex(scored.index)
    if aligned.isna().any():
        missing = aligned.index[aligned.isna()]
        raise ValueError(
            "regime labels must cover every scored date; "
            f"missing {len(missing)} observations"
        )
    results: dict[str, Any] = {}
    for regime in sorted({str(value) for value in aligned.values}):
        selected = scored.loc[aligned.astype(str) == regime]
        if selected.empty:
            continue
        results[regime] = analyze_portfolio(
            selected,
            risk_free_rate=config.risk_free_rate,
            periods_per_year=config.periods_per_year,
        )
    return {
        "classification_source": "user-supplied regime labels",
        "causal_validity_verified": False,
        "results": results,
    }


def _run_period(
    prices: Mapping[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    config: HistoricalValidationConfig,
    scenario: ValidationScenario,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    benchmark: BenchmarkDataset | None,
    universe: PointInTimeUniverse | None,
    regime_labels: pd.Series | None,
) -> dict[str, Any]:
    engine = PortfolioEngineV3(PortfolioEngineConfig(
        market=config.market,
        initial_capital=config.initial_capital,
        fill=config.fill,
        cash_rate=config.cash_rate,
        risk_free_rate=config.risk_free_rate,
        periods_per_year=config.periods_per_year,
    ))
    evaluation = engine.evaluate(
        prices,
        target_weights,
        costs=scenario.execution_cost_model(),
        benchmark_data=benchmark,
        benchmark_name=None if benchmark is None else benchmark.definition.name,
        benchmark_alignment=config.benchmark_alignment,
        universe=universe,
        require_verified_universe=config.require_verified_universe,
        start=start,
        end=end,
    )
    report = evaluation["report"]
    result = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "metrics": report.get("metrics", {}),
        "risk": evaluation.get("portfolio_risk", {}),
        "benchmark": evaluation.get("benchmark_report"),
        "reconciliation": evaluation.get("reconciliation"),
        "evaluation_id": report.get("evaluation_id"),
        "unified_report_id": evaluation["unified_report"]["report_id"],
        "regime_analysis": _regime_summary(
            evaluation["daily"], regime_labels, config
        ),
    }
    return result


def run_historical_validation(
    prices: Mapping[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    config: HistoricalValidationConfig,
    *,
    benchmark: BenchmarkDataset | None = None,
    universe: PointInTimeUniverse | None = None,
    regime_labels: pd.Series | None = None,
) -> dict[str, Any]:
    """Run pre-registered scenario sensitivity on validation folds and one holdout case.

    All configured scenarios are evaluated only on chronological validation
    folds. The final holdout is evaluated exactly once, using the explicitly
    named ``holdout_scenario_id``. This function never selects parameters or
    changes the holdout scenario after observing its results.
    """
    if not isinstance(config, HistoricalValidationConfig):
        raise ValueError("config must be HistoricalValidationConfig")
    if benchmark is not None and not isinstance(benchmark, BenchmarkDataset):
        raise ValueError("benchmark must be a BenchmarkDataset")
    if universe is not None and not isinstance(universe, PointInTimeUniverse):
        raise ValueError("universe must be a PointInTimeUniverse")
    index = _common_price_index(prices)
    _validate_target_history(target_weights, index)
    partition = chronological_partition(index, config.chronology)
    if benchmark is not None and config.require_verified_benchmark:
        profile = evaluation_profile(config.market)
        compatibility = benchmark.compatibility_report(
            market=profile.market,
            currency=profile.currency,
            require_verified=True,
        )
        if not compatibility["compatible"]:
            raise ValueError(
                "benchmark is not verified: " + "; ".join(compatibility["errors"])
            )

    validation_runs: list[dict[str, Any]] = []
    for scenario in config.scenarios:
        for fold_index, fold in enumerate(partition.folds, start=1):
            run = _run_period(
                prices,
                target_weights,
                config,
                scenario,
                start=pd.Timestamp(fold.start),
                end=pd.Timestamp(fold.end),
                benchmark=benchmark,
                universe=universe,
                regime_labels=regime_labels,
            )
            validation_runs.append({
                "scenario_id": scenario.scenario_id,
                "scenario_name": scenario.name,
                "fold": fold_index,
                **run,
            })

    holdout_scenario = next(
        scenario
        for scenario in config.scenarios
        if scenario.scenario_id == config.holdout_scenario_id
    )
    holdout_run = _run_period(
        prices,
        target_weights,
        config,
        holdout_scenario,
        start=pd.Timestamp(partition.test_start),
        end=pd.Timestamp(partition.test_end),
        benchmark=benchmark,
        universe=universe,
        regime_labels=regime_labels,
    )
    fingerprint_values = {
        asset: fingerprint_dataset(frame)
        for asset, frame in sorted(prices.items())
    }
    target_fingerprint = fingerprint_dataset(target_weights)
    benchmark_fingerprint = (
        None if benchmark is None else benchmark.fingerprint_sha256
    )
    universe_fingerprint = (
        None if universe is None else universe.fingerprint_sha256
    )
    warnings = [
        "This scenario runner evaluates pre-registered assumptions; it does not select or tune a strategy.",
        "The final holdout is evaluated once with holdout_scenario_id and must not be used to revise scenarios.",
        "Historical outcomes and estimated costs are not forecasts or guarantees.",
    ]
    if benchmark is None:
        warnings.append("No benchmark dataset supplied; benchmark-relative statistics are unavailable.")
    if universe is not None and universe.verification_status != "verified":
        warnings.append(
            f"Universe records are {universe.verification_status}; membership evidence is not verified."
        )
    if benchmark is not None and benchmark.verification_status != "verified":
        warnings.append(
            f"Benchmark records are {benchmark.verification_status}; benchmark evidence is not verified."
        )
    if regime_labels is not None:
        warnings.append(
            "Regime labels are caller-supplied; StockForge has not verified their causal construction."
        )
    sections = {
        "chronology": {
            **partition.to_dict(),
            "validation_windows": _partition_windows(partition),
            "final_holdout_scenario_id": config.holdout_scenario_id,
            "final_holdout_runs": 1,
        },
        "scenario_definitions": [scenario.to_dict() for scenario in config.scenarios],
        "validation_results": validation_runs,
        "final_holdout_result": {
            "scenario_id": holdout_scenario.scenario_id,
            "scenario_name": holdout_scenario.name,
            **holdout_run,
        },
        "input_data": {
            "price_fingerprints": fingerprint_values,
            "target_weight_fingerprint": target_fingerprint,
            "benchmark_fingerprint": benchmark_fingerprint,
            "universe_fingerprint": universe_fingerprint,
        },
    }
    metadata = {
        "market": config.market,
        "currency": None if benchmark is None else benchmark.definition.currency,
        "fill": config.fill,
        "benchmark_alignment": config.benchmark_alignment,
        "benchmark_id": None if benchmark is None else benchmark.definition.key,
        "benchmark_return_type": (
            None if benchmark is None else benchmark.definition.return_type
        ),
        "benchmark_verification_status": (
            None if benchmark is None else benchmark.verification_status
        ),
        "universe": None if universe is None else universe.name,
        "universe_verification_status": (
            None if universe is None else universe.verification_status
        ),
        "configuration": config.to_dict(),
    }
    report_id = make_report_id({
        "configuration": config.to_dict(),
        "price_fingerprints": fingerprint_values,
        "target_weight_fingerprint": target_fingerprint,
        "benchmark_fingerprint": benchmark_fingerprint,
        "universe_fingerprint": universe_fingerprint,
        "validation_results": validation_runs,
        "final_holdout_result": sections["final_holdout_result"],
    })
    return ReportModel(
        report_type="StockForge historical validation report",
        report_id=report_id,
        metadata=metadata,
        sections=sections,
        warnings=warnings,
        limitations=[
            "The supplied target weights and market data are not reconstructed from point-in-time strategy code.",
            "Scenario outcomes depend on user-provided cost assumptions and data provenance.",
            "A single held-out period does not establish future performance.",
        ],
    ).to_dict()
