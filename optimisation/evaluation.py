"""Chronological evaluation that reuses StockForge strategies and the backtesting engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel, LiquidityConstraints
from optimisation.objectives import strategy_metrics
from strategies import mean_reversion, momentum, sma_crossover, trend_breakout, trend_filter
from strategies.registry import STRATEGIES, DESCRIPTIONS


@dataclass(frozen=True)
class BacktestSettings:
    """Execution assumptions passed unchanged to ``backtesting.engine.run_backtest``."""

    initial_capital: float = 100000.0
    fee_rate: float = 0.001
    borrow_rate: float = 0.0
    cash_rate: float = 0.0
    fill: str = "next_open"
    allow_short: bool = False
    execution_cost: ExecutionCostModel | None = None
    liquidity: LiquidityConstraints | None = None

    def __post_init__(self):
        for name, value in (
            ("initial_capital", self.initial_capital),
            ("fee_rate", self.fee_rate),
            ("borrow_rate", self.borrow_rate),
            ("cash_rate", self.cash_rate),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if self.fee_rate < 0 or self.borrow_rate < 0 or self.cash_rate < 0:
            raise ValueError("fee_rate, borrow_rate and cash_rate cannot be negative")
        if self.fill not in {"close", "next_open"}:
            raise ValueError("fill must be 'close' or 'next_open'")
        if not isinstance(self.allow_short, (bool, np.bool_)):
            raise ValueError("allow_short must be a boolean")
        if self.execution_cost is not None and not isinstance(self.execution_cost, ExecutionCostModel):
            raise ValueError("execution_cost must be an ExecutionCostModel")
        if self.liquidity is not None and not isinstance(self.liquidity, LiquidityConstraints):
            raise ValueError("liquidity must be LiquidityConstraints")
        if self.execution_cost is not None and self.fee_rate != 0:
            raise ValueError("fee_rate must be zero when execution_cost is configured")

    def to_dict(self) -> dict:
        return {
            "initial_capital": float(self.initial_capital),
            "fee_rate": float(self.fee_rate),
            "borrow_rate": float(self.borrow_rate),
            "cash_rate": float(self.cash_rate),
            "fill": self.fill,
            "allow_short": bool(self.allow_short),
            "execution_cost": None if self.execution_cost is None else asdict(self.execution_cost),
            "liquidity": None if self.liquidity is None else asdict(self.liquidity),
        }


def execution_cost_from_dict(data: Mapping[str, Any] | None) -> ExecutionCostModel | None:
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise ValueError("execution_cost must be a mapping or null")
    return ExecutionCostModel(**dict(data))


def liquidity_from_dict(data: Mapping[str, Any] | None) -> LiquidityConstraints | None:
    if data is None:
        return None
    if not isinstance(data, Mapping):
        raise ValueError("liquidity must be a mapping or null")
    return LiquidityConstraints(**dict(data))


def backtest_settings_from_dict(data: Mapping[str, Any]) -> BacktestSettings:
    if not isinstance(data, Mapping):
        raise ValueError("backtest settings must be a mapping")
    return BacktestSettings(
        initial_capital=float(data.get("initial_capital", 100000.0)),
        fee_rate=float(data.get("fee_rate", 0.001)),
        borrow_rate=float(data.get("borrow_rate", 0.0)),
        cash_rate=float(data.get("cash_rate", 0.0)),
        fill=str(data.get("fill", "next_open")),
        allow_short=bool(data.get("allow_short", False)),
        execution_cost=execution_cost_from_dict(data.get("execution_cost")),
        liquidity=liquidity_from_dict(data.get("liquidity")),
    )


_PARAMETER_BUILDERS = {
    "sma_crossover": lambda prices, params: sma_crossover.signal(prices, **params),
    "trend_breakout": lambda prices, params: trend_breakout.signal(prices, **params),
    "donchian_breakout": lambda prices, params: trend_breakout.signal(prices, **params),
    "mean_reversion": lambda prices, params: mean_reversion.signal(prices, **params),
    "rsi2_mean_reversion": lambda prices, params: mean_reversion.signal(prices, **params),
    "momentum_12_1": lambda prices, params: momentum.signal(prices, **params),
    "trend_filter": lambda prices, params: trend_filter.signal(prices, **params),
}
_SHORT_PARAMETRISED = {
    "sma_crossover", "trend_breakout", "donchian_breakout", "mean_reversion",
    "rsi2_mean_reversion", "momentum_12_1",
}


def available_strategies() -> tuple[str, ...]:
    """Strategy names accepted by the optimisation engine (existing registry names)."""
    return tuple(sorted(STRATEGIES))


def strategy_description(name: str) -> str:
    return DESCRIPTIONS.get(name, "")


def build_signal_series(
    strategy: str,
    prices: pd.DataFrame,
    params: Mapping[str, Any] | None = None,
    allow_short: bool = False,
) -> pd.Series:
    """Build a causal position series using the existing strategy implementations."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; available: {', '.join(available_strategies())}")
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame")
    if "close" not in prices.columns:
        raise ValueError("prices must contain a close column")
    params = dict(params or {})
    if strategy in _PARAMETER_BUILDERS:
        kwargs = dict(params)
        if strategy in _SHORT_PARAMETRISED:
            kwargs.setdefault("allow_short", bool(allow_short))
        raw = _PARAMETER_BUILDERS[strategy](prices, kwargs)
    else:
        if params:
            raise ValueError(f"strategy {strategy!r} does not accept parameters")
        raw = STRATEGIES[strategy](prices)["signal"]
    signal = pd.Series(raw, index=prices.index, dtype=float).fillna(0.0)
    if signal.index.has_duplicates or len(signal) != len(prices):
        raise ValueError("strategy signal is not aligned to the price index")
    if not np.isfinite(signal.to_numpy()).all():
        raise ValueError("strategy produced non-finite signals")
    return signal


def _validate_prices(prices: pd.DataFrame, asset: str) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError(f"{asset}: prices must be a non-empty DataFrame")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError(f"{asset}: prices must use a DatetimeIndex")
    if prices.index.has_duplicates or prices.index.hasnans or not prices.index.is_monotonic_increasing:
        raise ValueError(f"{asset}: price dates must be unique, non-missing and sorted")
    if "close" not in prices.columns:
        raise ValueError(f"{asset}: prices must contain a close column")
    return prices


def evaluate_period(
    prices: pd.DataFrame,
    strategy: str,
    params: Mapping[str, Any],
    settings: BacktestSettings,
    start: Any = None,
    end: Any = None,
    asset: str = "asset",
) -> dict[str, Any]:
    """Run one backtest over a period, using no price observation after ``end``.

    Signals are generated on the price history truncated at ``end``, so indicators can
    warm up on earlier observations but cannot see later observations. The scored frame
    starts at ``start``. Existing execution costs, slippage, liquidity and fill rules are
    passed to the existing engine unchanged.
    """
    if not isinstance(settings, BacktestSettings):
        raise ValueError("settings must be BacktestSettings")
    prices = _validate_prices(prices, asset)
    window = prices
    if end is not None:
        end_ts = pd.Timestamp(end)
        window = window.loc[window.index <= end_ts]
    if window.empty:
        raise ValueError(f"{asset}: no observations on or before {end}")
    signal = build_signal_series(strategy, window, params, settings.allow_short)
    frame = window.copy()
    frame["signal"] = signal
    if start is not None:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if len(frame) < 2:
        raise ValueError(f"{asset}: fewer than two scored observations in period")
    result = run_backtest(
        frame,
        initial_capital=float(settings.initial_capital),
        fee_rate=float(settings.fee_rate),
        borrow_rate=float(settings.borrow_rate),
        fill=settings.fill,
        cash_rate=float(settings.cash_rate),
        execution_cost=settings.execution_cost,
        liquidity=settings.liquidity,
    )
    metrics = strategy_metrics(
        result,
        fee_rate=float(settings.fee_rate),
        risk_free_rate=float(settings.cash_rate),
    )
    return {
        "asset": asset,
        "start": frame.index[0],
        "end": frame.index[-1],
        "observations": int(len(frame)),
        "metrics": metrics,
        "result": result,
    }


@dataclass(frozen=True)
class FoldSpec:
    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self):
        if pd.Timestamp(self.start) > pd.Timestamp(self.end):
            raise ValueError("fold start cannot be after fold end")


def _mean_metrics(metric_rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not metric_rows:
        raise ValueError("no metric observations to aggregate")
    names = sorted({name for row in metric_rows for name in row})
    aggregate = {}
    for name in names:
        values = [float(row[name]) for row in metric_rows if name in row and math.isfinite(float(row[name]))]
        if not values:
            raise ValueError(f"metric {name!r} has no finite observations")
        aggregate[name] = float(np.mean(values))
    sharpes = [float(row["sharpe"]) for row in metric_rows if "sharpe" in row]
    if sharpes:
        aggregate["robustness"] = float(min(sharpes))
        aggregate["worst_fold_sharpe"] = float(min(sharpes))
        aggregate["fold_sharpe_std"] = float(np.std(sharpes, ddof=0))
        aggregate["positive_fold_fraction"] = float(np.mean([value > 0 for value in sharpes]))
    return aggregate


def evaluate_candidate(
    prices_by_asset: Mapping[str, pd.DataFrame],
    strategy: str,
    params: Mapping[str, Any],
    settings: BacktestSettings,
    folds: Sequence[FoldSpec],
) -> dict[str, Any]:
    """Evaluate one parameter configuration over chronological folds and assets.

    Each fold evaluation is truncated at the fold end date. Metrics are averaged across
    assets and folds; ``robustness`` is the worst fold/asset Sharpe ratio.
    """
    if not isinstance(prices_by_asset, Mapping) or not prices_by_asset:
        raise ValueError("prices_by_asset must be a non-empty mapping")
    if not folds:
        raise ValueError("at least one chronological fold is required")
    records = []
    per_asset: dict[str, list[dict[str, float]]] = {asset: [] for asset in sorted(prices_by_asset)}
    for asset in sorted(prices_by_asset):
        for fold in folds:
            evaluation = evaluate_period(
                prices_by_asset[asset], strategy, params, settings,
                start=fold.start, end=fold.end, asset=asset,
            )
            record = {
                "asset": asset,
                "fold_start": fold.start,
                "fold_end": fold.end,
                "observations": evaluation["observations"],
                **evaluation["metrics"],
            }
            records.append(record)
            per_asset[asset].append(evaluation["metrics"])
    aggregate = _mean_metrics([
        {name: record[name] for name in record
         if name not in {"asset", "fold_start", "fold_end", "observations"}}
        for record in records
    ])
    return {
        "metrics": aggregate,
        "fold_metrics": [_json_record(record) for record in records],
        "asset_metrics": {
            asset: _mean_metrics(rows) for asset, rows in per_asset.items() if rows
        },
    }


def evaluate_test_period(
    prices_by_asset: Mapping[str, pd.DataFrame],
    strategy: str,
    params: Mapping[str, Any],
    settings: BacktestSettings,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, Any]:
    """Evaluate a selected configuration once on the held-out final test period."""
    if not isinstance(prices_by_asset, Mapping) or not prices_by_asset:
        raise ValueError("prices_by_asset must be a non-empty mapping")
    records = []
    results = {}
    for asset in sorted(prices_by_asset):
        evaluation = evaluate_period(
            prices_by_asset[asset], strategy, params, settings,
            start=start, end=end, asset=asset,
        )
        records.append({"asset": asset, **evaluation["metrics"]})
        results[asset] = evaluation["result"]
    metrics = _mean_metrics([{k: v for k, v in record.items() if k != "asset"} for record in records])
    return {
        "metrics": metrics,
        "asset_metrics": {record["asset"]: {k: v for k, v in record.items() if k != "asset"}
                          for record in records},
        "results": results,
        "period": {"start": pd.Timestamp(start), "end": pd.Timestamp(end)},
    }


def _json_record(record: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for key, value in record.items():
        if isinstance(value, pd.Timestamp):
            cleaned[key] = value.isoformat()
        elif isinstance(value, (np.integer,)):
            cleaned[key] = int(value)
        elif isinstance(value, (np.floating,)):
            cleaned[key] = float(value)
        else:
            cleaned[key] = value
    return cleaned


def dataset_fingerprint(prices_by_asset: Mapping[str, pd.DataFrame]) -> str:
    """Stable fingerprint of all supplied price history, without storing prices."""
    digest = hashlib.sha256()
    for asset in sorted(prices_by_asset):
        frame = prices_by_asset[asset]
        if not isinstance(frame, pd.DataFrame) or frame.empty or "close" not in frame:
            raise ValueError(f"{asset}: prices must contain a non-empty close series")
        digest.update(str(asset).encode("utf-8"))
        digest.update(",".join(pd.Timestamp(ts).isoformat() for ts in frame.index).encode("utf-8"))
        for position, column in sorted(
            enumerate(frame.columns), key=lambda item: (str(item[1]), item[0])
        ):
            series = frame.iloc[:, position]
            digest.update(repr((column, str(series.dtype))).encode("utf-8"))
            values = pd.util.hash_pandas_object(
                series, index=False, categorize=True
            ).to_numpy(dtype=np.uint64)
            digest.update(values.tobytes())
    return digest.hexdigest()


def filter_prices_to_range(
    prices_by_asset: Mapping[str, pd.DataFrame],
    start: Any,
    end: Any = None,
) -> dict[str, pd.DataFrame]:
    """Validate, uppercase asset names and filter prices to the experiment date range."""
    if not isinstance(prices_by_asset, Mapping) or not prices_by_asset:
        raise ValueError("prices_by_asset must be a non-empty mapping")
    filtered = {}
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else None
    if end_ts is not None and end_ts < start_ts:
        raise ValueError("experiment end date cannot be before start date")
    for raw_asset, frame in prices_by_asset.items():
        asset = str(raw_asset).strip().upper()
        if not asset or asset in filtered:
            raise ValueError(f"duplicate or empty asset name: {raw_asset!r}")
        frame = _validate_prices(frame, asset)
        window = frame.loc[frame.index >= start_ts]
        if end_ts is not None:
            window = window.loc[window.index <= end_ts]
        if len(window) < 4:
            raise ValueError(f"{asset}: fewer than four observations in the experiment date range")
        filtered[asset] = window
    return filtered
