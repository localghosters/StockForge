"""Canonical next-open evaluation for strategies and target-weight portfolios."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from backtesting.engine import run_backtest
from backtesting.execution import (
    ExecutionCostModel,
    LiquidityConstraints,
    simulate_order,
)
from portfolio.diagnostics import trade_log
from data.costs import MarketCostSchedule
from data.dataset import fingerprint_dataset
from data.evaluation import evaluation_profile
from data.markets import infer_market
from data.benchmarks import align_benchmark_returns
from reporting.migrations import normalize_report


@dataclass(frozen=True)
class EvaluationConfig:
    market: str
    currency: str
    fill: str = "next_open"
    initial_capital: float = 100000.0
    fee_rate: float = 0.0
    cash_rate: float = 0.0
    risk_free_rate: float = 0.0
    borrow_rate: float = 0.0
    periods_per_year: int = 252
    allow_short: bool = False

    def __post_init__(self):
        if self.fill not in {"next_open", "close"}:
            raise ValueError("fill must be 'next_open' or 'close'")
        if self.initial_capital <= 0 or not math.isfinite(float(self.initial_capital)):
            raise ValueError("initial_capital must be finite and positive")
        for name in ("fee_rate", "cash_rate", "borrow_rate"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(float(self.risk_free_rate)):
            raise ValueError("risk_free_rate must be finite")
        if (
            isinstance(self.periods_per_year, bool)
            or not isinstance(self.periods_per_year, (int, np.integer))
            or self.periods_per_year < 1
        ):
            raise ValueError("periods_per_year must be a positive integer")
        if (
            not isinstance(self.market, str)
            or not self.market.strip()
            or not isinstance(self.currency, str)
            or not self.currency.strip()
        ):
            raise ValueError("market and currency must be non-empty strings")
        if not isinstance(self.allow_short, bool):
            raise ValueError("allow_short must be a boolean")

    @property
    def fill_label(self):
        return "next_available_close" if self.fill == "close" else "next_available_open"


def _validate_prices(prices: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError(f"{name}: prices must be a non-empty DataFrame")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError(f"{name}: prices must use a DatetimeIndex")
    if prices.index.has_duplicates or prices.index.hasnans or not prices.index.is_monotonic_increasing:
        raise ValueError(f"{name}: dates must be unique, non-missing and sorted")
    missing = {"open", "close"}.difference(prices.columns)
    if missing:
        raise ValueError(f"{name}: missing price columns: {', '.join(sorted(missing))}")
    for column in ("open", "close"):
        values = pd.to_numeric(prices[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{name}: {column} prices must be finite and positive")
    return prices.copy()


def _cost_resolver(costs, fee_rate):
    if isinstance(costs, MarketCostSchedule):
        return costs.resolver, costs
    if isinstance(costs, ExecutionCostModel):
        return lambda _date, _side: costs, None
    if costs is not None:
        raise ValueError("costs must be MarketCostSchedule or ExecutionCostModel")
    if fee_rate:
        model = ExecutionCostModel(commission_percent=float(fee_rate))
        return lambda _date, _side: model, None
    return None, None


def _episode_returns(result: pd.DataFrame) -> list[float]:
    episodes = trade_log(result)
    if "is_open" in episodes:
        episodes = episodes[~episodes["is_open"]]
    return episodes["return"].astype(float).tolist()


def _risk_metrics(returns: pd.Series, initial_capital: float, periods_per_year: int,
                  risk_free_rate: float, position: pd.Series | None = None,
                  turnover: pd.Series | None = None, transaction_cost: float = 0.0,
                  trade_returns: Sequence[float] | None = None) -> dict:
    values = pd.Series(returns, dtype=float).dropna()
    if values.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError("evaluation returns must be non-empty and finite")
    wealth = (1 + values).cumprod()
    if (wealth <= 0).any() or not np.isfinite(wealth.to_numpy()).all():
        raise ValueError("evaluation equity became non-positive or non-finite")
    total = float(wealth.iloc[-1] - 1)
    years = len(values) / periods_per_year
    cagr = (
        float((1 + total) ** (1 / years) - 1)
        if years > 0 and total > -1 else None
    )
    vol = (
        float(values.std(ddof=1) * math.sqrt(periods_per_year))
        if len(values) > 1 else None
    )
    excess = values - risk_free_rate / periods_per_year
    daily_std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    sharpe = (
        float(excess.mean() / daily_std * math.sqrt(periods_per_year))
        if daily_std > 0 else None
    )
    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2))) if len(values) else 0.0
    sortino = (
        float(excess.mean() / downside_deviation * math.sqrt(periods_per_year))
        if downside_deviation > 0 else None
    )
    equity = initial_capital * wealth
    peaks = np.maximum.accumulate(np.r_[initial_capital, equity.to_numpy()])
    drawdown = np.r_[initial_capital, equity.to_numpy()] / peaks - 1
    max_drawdown = float(np.min(drawdown))
    calmar = (
        float(cagr / abs(max_drawdown))
        if cagr is not None and max_drawdown < 0 else None
    )
    outcomes = list(trade_returns) if trade_returns is not None else values.tolist()
    wins = [value for value in outcomes if value > 0]
    losses = [value for value in outcomes if value < 0]
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    if position is not None:
        win_rate = len(wins) / len(outcomes) if outcomes else None
        exposure = float(position.abs().mean())
    else:
        win_rate = len(wins) / len(outcomes) if outcomes else None
        exposure = None
    return {
        "total_return": total,
        "cagr": cagr,
        "annualized_volatility": vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "maximum_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": gross_wins / gross_losses if gross_losses > 0 else None,
        "turnover": float(turnover.fillna(0).sum()) if turnover is not None else 0.0,
        "average_exposure": exposure,
        "transaction_costs": float(transaction_cost),
        "observation_count": int(len(values)),
        "undefined_metrics": [
            name for name, value in (
                ("cagr", cagr), ("annualized_volatility", vol),
                ("sharpe_ratio", sharpe), ("sortino_ratio", sortino),
                ("calmar_ratio", calmar), ("win_rate", win_rate),
                ("profit_factor", gross_wins / gross_losses if gross_losses > 0 else None),
            ) if value is None
        ],
    }


def _cost_breakdown(result: pd.DataFrame, schedule: MarketCostSchedule | None,
                    initial_capital: float, fee_rate: float) -> tuple[float, dict]:
    if "transaction_cost" in result:
        total = float(result["transaction_cost"].sum())
    elif "execution_audit" not in result:
        total = float((result["trade"] * fee_rate).sum() * initial_capital)
    else:
        total = float(result["execution_cost_fraction"].sum() * initial_capital)
    if "execution_audit" not in result:
        return total, {}
    breakdown = {}
    if schedule is not None:
        for date, audit in result["execution_audit"].items():
            if not audit or not audit.get("simulated_fill_quantity"):
                continue
            notional = (
                float(audit["simulated_fill_quantity"]) * float(audit["fill_price"])
            )
            for name, amount in schedule.component_amounts(
                date, audit["side"], notional
            ).items():
                breakdown[name] = breakdown.get(name, 0.0) + float(amount)
    return total, breakdown


def _matched_benchmark(result: pd.DataFrame, benchmark_prices: pd.DataFrame,
                       config: EvaluationConfig, costs, liquidity,
                       alignment_mode: str = "strict"):
    benchmark = _validate_prices(benchmark_prices, "benchmark")
    if alignment_mode not in {"strict", "intersection"}:
        raise ValueError("benchmark_alignment must be strict or intersection")
    missing = result.index.difference(benchmark.index)
    if alignment_mode == "strict" and len(missing):
        raise ValueError(
            "benchmark must contain every scored session; matched-period comparison "
            f"is missing {len(missing)} observations"
        )
    matched_index = result.index.intersection(benchmark.index).sort_values()
    if len(matched_index) < 2:
        raise ValueError("benchmark alignment needs at least two common price observations")
    portfolio_observations = result["equity"].pct_change(fill_method=None).dropna()
    benchmark_observations = benchmark["close"].pct_change(fill_method=None).dropna()
    alignment = align_benchmark_returns(
        portfolio_observations,
        benchmark_observations,
        mode=alignment_mode,
    )
    frame = benchmark.loc[matched_index].copy()
    frame["signal"] = 1.0
    resolver, schedule = _cost_resolver(costs, config.fee_rate)
    benchmark_result = run_backtest(
        frame,
        config.initial_capital,
        0.0 if resolver else config.fee_rate,
        borrow_rate=0.0,
        fill=config.fill,
        cash_rate=0.0,
        execution_cost=resolver,
        liquidity=liquidity,
    )
    values = benchmark_result["strategy_return"].iloc[1:].fillna(0.0)
    amount, _ = _cost_breakdown(
        benchmark_result, schedule, config.initial_capital,
        config.fee_rate if resolver is None else 0.0,
    )
    metrics = _risk_metrics(
        values, config.initial_capital, config.periods_per_year,
        config.risk_free_rate, position=benchmark_result["position"],
        turnover=benchmark_result["trade"], transaction_cost=amount,
        trade_returns=_episode_returns(benchmark_result),
    )
    portfolio_metrics = None
    if alignment_mode == "intersection":
        matched_portfolio = result.loc[matched_index]
        matched_returns = matched_portfolio["equity"].pct_change(fill_method=None).dropna()
        if matched_returns.empty:
            raise ValueError("benchmark intersection has fewer than two scored observations")
        matched_costs = (
            float(matched_portfolio["transaction_cost"].sum())
            if "transaction_cost" in matched_portfolio
            else 0.0
        )
        portfolio_metrics = _risk_metrics(
            matched_returns,
            config.initial_capital,
            config.periods_per_year,
            config.risk_free_rate,
            position=matched_portfolio.get("position"),
            turnover=matched_portfolio.get("trade"),
            transaction_cost=matched_costs,
            trade_returns=_episode_returns(matched_portfolio),
        )
    return benchmark_result, metrics, alignment.report, portfolio_metrics


def evaluate_strategy(
    prices: pd.DataFrame,
    *,
    market: str,
    signal: pd.Series | None = None,
    strategy: str | None = None,
    strategy_params: Mapping | None = None,
    strategies=None,
    gated: bool = True,
    asset: str = "asset",
    start=None,
    end=None,
    config: EvaluationConfig | None = None,
    costs: MarketCostSchedule | ExecutionCostModel | None = None,
    liquidity: LiquidityConstraints | None = None,
    profit_stop=None,
    benchmark_prices: pd.DataFrame | None = None,
    benchmark_name: str | None = None,
    benchmark_alignment: str = "strict",
) -> dict:
    """Evaluate a causal close-generated signal with next-open execution by default."""
    data = _validate_prices(prices, asset)
    input_fingerprint = fingerprint_dataset(data)
    profile = evaluation_profile(market)
    inferred = infer_market(asset)
    if asset.upper().endswith((".NS", ".BO")) and profile.market != inferred.market:
        raise ValueError(f"{asset}: ticker and requested market do not match")
    if config is None:
        config = EvaluationConfig(
            market=profile.market,
            currency=profile.currency,
            fill=profile.fill,
        )
    if config.market != profile.market or config.currency != profile.currency:
        raise ValueError("evaluation config market/currency does not match market profile")
    if isinstance(costs, MarketCostSchedule):
        cost_profile = evaluation_profile(costs.market)
        if cost_profile.market != profile.market or costs.currency != profile.currency:
            raise ValueError("cost schedule market/currency does not match evaluation market")
    if benchmark_alignment not in {"strict", "intersection"}:
        raise ValueError("benchmark_alignment must be strict or intersection")
    if strategy is None and signal is None and strategies is None:
        raise ValueError("provide a strategy name, strategies or a signal series")
    if signal is not None and (strategy is not None or strategies is not None):
        raise ValueError("provide strategy or signal, not both")
    if end is not None:
        data = data.loc[data.index <= pd.Timestamp(end)]
    if data.empty:
        raise ValueError("no price observations remain before evaluation end")
    if signal is not None:
        if not isinstance(signal, pd.Series):
            raise ValueError("signal must be a pandas Series")
        aligned = signal.reindex(data.index)
        if aligned.isna().any():
            raise ValueError("signal must provide a finite value for every price date")
        data["signal"] = pd.to_numeric(aligned, errors="coerce")
    elif strategy is not None:
        from optimisation.evaluation import build_signal_series
        data["signal"] = build_signal_series(
            strategy, data, strategy_params, config.allow_short
        )
    else:
        from strategies.selector import build_signal
        generated = build_signal(
            data,
            strategies=strategies,
            allow_short=config.allow_short,
            params=strategy_params,
            gated=gated,
        )
        if isinstance(generated, pd.DataFrame):
            if "signal" not in generated:
                raise ValueError("generated strategy frame must contain a signal column")
            generated = generated["signal"]
        data["signal"] = generated.reindex(data.index)
    signal_fingerprint = fingerprint_dataset(data[["signal"]])
    if start is not None:
        data = data.loc[data.index >= pd.Timestamp(start)]
    if len(data) < 2:
        raise ValueError("at least two scored observations are required")
    resolver, schedule = _cost_resolver(costs, config.fee_rate)
    result = run_backtest(
        data,
        config.initial_capital,
        0.0 if resolver else config.fee_rate,
        borrow_rate=config.borrow_rate,
        fill=config.fill,
        cash_rate=config.cash_rate,
        profit_stop=profit_stop,
        execution_cost=resolver,
        liquidity=liquidity,
    )
    total_cost, component_costs = _cost_breakdown(
        result, schedule, config.initial_capital,
        config.fee_rate if resolver is None else 0.0,
    )
    returns = result["strategy_return"].iloc[1:].fillna(0.0)
    metrics = _risk_metrics(
        returns,
        config.initial_capital,
        config.periods_per_year,
        config.risk_free_rate,
        position=result["position"],
        turnover=result["trade"],
        transaction_cost=total_cost,
        trade_returns=_episode_returns(result),
    )
    metrics["borrow_costs"] = float(
        (result["borrow"].fillna(0) * result["equity"].shift(1).fillna(config.initial_capital)).sum()
    )
    metrics["gross_total_return"] = float(
        (1 + result["gross_strategy_return"].fillna(0)).prod() - 1
    )
    metrics["net_total_return"] = metrics["total_return"]
    episodes = trade_log(result)
    completed = episodes[~episodes["is_open"]]
    metrics["completed_trade_count"] = int(len(completed))
    metrics["open_trade_count"] = int(episodes["is_open"].sum())
    metrics["average_holding_period"] = (
        float(completed["days"].mean()) if len(completed) else None
    )
    benchmark = None
    if benchmark_prices is not None:
        (
            benchmark_result,
            benchmark_metrics,
            alignment_report,
            comparison_metrics,
        ) = _matched_benchmark(
            result, benchmark_prices, config, costs, liquidity, benchmark_alignment
        )
        metrics["benchmark_relative_performance"] = (
            (comparison_metrics or metrics)["total_return"]
            - benchmark_metrics["total_return"]
        )
        benchmark = {
            "name": benchmark_name or profile.benchmark,
            "start": benchmark_result.index[0].isoformat(),
            "end": benchmark_result.index[-1].isoformat(),
            "metrics": benchmark_metrics,
            "integrity": dict(benchmark_result.attrs.get("integrity", {
                "status": "unavailable",
                "checks": {},
                "maximum_errors": {},
            })),
            "assumption": "matched sessions; same fill and configured cost assumptions",
            "alignment": alignment_report,
            "portfolio_comparison_metrics": comparison_metrics,
            "result": benchmark_result,
        }
    else:
        metrics["benchmark_relative_performance"] = None
    assumptions = {
        "fill": config.fill,
        "fill_label": config.fill_label,
        "signal_information_cutoff": "daily close",
        "execution": "next available open" if config.fill == "next_open" else "next available close",
        "transaction_cost_classification": "simulated_estimate",
        "cost_schedule_source": schedule.source if schedule else "caller-supplied flat assumptions",
        "cost_schedule_type": schedule.assumption_type if schedule else "simulated_estimate",
        "benchmark_alignment": benchmark_alignment,
        "currency": config.currency,
        "cash_rate": config.cash_rate,
        "borrow_rate": config.borrow_rate,
        "liquidity": None if liquidity is None else asdict(liquidity),
    }
    report = {
        "schema_version": "1",
        "market": profile.market,
        "currency": profile.currency,
        "asset": asset,
        "strategy": strategy or "caller_supplied_signal",
        "integrity": dict(result.attrs.get("integrity", {
            "status": "unavailable",
            "checks": {},
            "maximum_errors": {},
        })),
        "strategy_parameters": dict(strategy_params or {}),
        "evaluation_period": {
            "start": result.index[0].isoformat(),
            "end": result.index[-1].isoformat(),
            "observations": int(len(result)),
        },
        "metrics": metrics,
        "dataset_fingerprint": input_fingerprint,
        "signal_fingerprint": signal_fingerprint,
        "evaluation_config": asdict(config),
        "cost_assumptions": (
            asdict(costs)
            if isinstance(costs, (MarketCostSchedule, ExecutionCostModel))
            else None
        ),
        "benchmark": None if benchmark is None else {
            key: value for key, value in benchmark.items() if key != "result"
        },
        "assumptions": assumptions,
        "cost_breakdown": component_costs,
        "warnings": [
            "Historical evaluation is not evidence of future profitability.",
            *(["No benchmark data supplied; benchmark-relative performance is undefined."]
              if benchmark is None else []),
        ],
    }
    if benchmark is not None and benchmark_alignment == "intersection":
        report["warnings"].append(
            "Benchmark-relative metrics use common-date intersection observations "
            "and do not cover the full portfolio period."
        )
    identity = {
        "report": report,
        "input_fingerprint": input_fingerprint,
        "signal_fingerprint": signal_fingerprint,
        "config": asdict(config),
    }
    report["evaluation_id"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=str, separators=(",", ":")).encode()
    ).hexdigest()
    shared_report = normalize_report(report)
    return {
        "report": report,
        "unified_report": shared_report,
        "result": result,
        "benchmark_result": None if benchmark is None else benchmark["result"],
    }


def _simulate_weight_portfolio(
    prices: Mapping[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    *,
    initial_capital: float,
    fill: str,
    fee_rate: float,
    costs,
    liquidity: LiquidityConstraints | None,
    cash_rate: float,
    periods_per_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not prices:
        raise ValueError("prices must contain at least one asset")
    names = list(prices)
    frames = {name: _validate_prices(prices[name], name) for name in names}
    index = frames[names[0]].index
    if any(not frame.index.equals(index) for frame in frames.values()):
        raise ValueError("portfolio asset price dates must match exactly; no stale-price fill is applied")
    missing_columns = set(names).difference(target_weights.columns)
    if missing_columns:
        raise ValueError(f"target weights missing assets: {', '.join(sorted(missing_columns))}")
    targets = target_weights.reindex(index=index, columns=names)
    values = targets.to_numpy(dtype=float)
    no_instruction = np.isnan(values).all(axis=1)
    partial_instruction = np.isnan(values).any(axis=1) & ~no_instruction
    finite_rows = values[~no_instruction]
    if partial_instruction.any() or (
        len(finite_rows)
        and (
            not np.isfinite(finite_rows).all()
            or (finite_rows < -1e-10).any()
            or (finite_rows.sum(axis=1) > 1 + 1e-8).any()
        )
    ):
        raise ValueError("portfolio target weights must be finite, long-only and sum to at most one")
    if fill not in {"next_open", "close"}:
        raise ValueError("fill must be 'next_open' or 'close'")
    if initial_capital <= 0 or cash_rate < 0 or periods_per_year < 1:
        raise ValueError("capital, cash rate or periods_per_year is invalid")
    resolver, schedule = _cost_resolver(costs, fee_rate)
    model = costs if isinstance(costs, ExecutionCostModel) else None
    if resolver is None and fee_rate:
        model, _ = _cost_resolver(None, fee_rate)
        resolver = model
    liquidity = liquidity or LiquidityConstraints()
    quantities = dict.fromkeys(names, 0.0)
    cash = float(initial_capital)
    rows = []
    weight_rows = []
    previous_equity = float(initial_capital)
    total_cost = 0.0

    def apply_target(date, target, refs, current_equity, volume_row):
        nonlocal cash, total_cost
        desired = {name: float(target[name]) * current_equity for name in names}
        records = []
        pretrade = {name: quantities[name] * refs[name] for name in names}
        changes = {
            name: desired[name] - pretrade[name]
            for name in names
        }
        order_names = [name for name in names if changes[name] < -1e-10]
        order_names += [name for name in names if changes[name] > 1e-10]
        turnover = 0.0
        for name in order_names:
            change = changes[name]
            side = "buy" if change > 0 else "sell"
            order_qty = abs(change) / refs[name]
            available_volume = volume_row.get(name)
            execution_model = (
                resolver(date, side) if callable(resolver)
                else resolver or ExecutionCostModel()
            )
            if not isinstance(execution_model, ExecutionCostModel):
                raise ValueError("cost resolver must return ExecutionCostModel")
            record = simulate_order(
                side=side,
                order_type="market",
                requested_quantity=order_qty,
                reference_price=refs[name],
                available_volume=available_volume,
                liquidity=liquidity,
                cost_model=execution_model,
                signal_timestamp=target.name,
                order_timestamp=date,
            )
            signed_qty = (
                record["simulated_fill_quantity"] * (1 if side == "buy" else -1)
            )
            if side == "buy":
                outlay = (
                    record["simulated_fill_quantity"] * float(record["fill_price"] or 0)
                    + record["commission_cost"]
                )
                if outlay > cash + 1e-8:
                    if not liquidity.allow_partial_fills:
                        raise ValueError(f"{name}: insufficient cash for configured target weights")
                    low, high = 0.0, record["simulated_fill_quantity"]
                    best = None
                    for _ in range(40):
                        quantity = (low + high) / 2
                        candidate = simulate_order(
                            side=side,
                            order_type="market",
                            requested_quantity=quantity,
                            reference_price=refs[name],
                            available_volume=available_volume,
                            liquidity=liquidity,
                            cost_model=execution_model,
                            signal_timestamp=target.name,
                            order_timestamp=date,
                        )
                        candidate_outlay = (
                            candidate["simulated_fill_quantity"]
                            * float(candidate["fill_price"] or 0)
                            + candidate["commission_cost"]
                        )
                        if candidate_outlay <= cash + 1e-8:
                            low, best = quantity, candidate
                        else:
                            high = quantity
                    if best is None:
                        record = dict(record)
                        record.update({
                            "simulated_fill_quantity": 0.0,
                            "fill_price": None,
                            "commission_cost": 0.0,
                            "price_impact_cost": 0.0,
                            "execution_cost": 0.0,
                            "rejected_quantity": order_qty,
                            "remaining_quantity": order_qty,
                            "state": "rejected",
                            "reason": "insufficient_cash",
                        })
                    else:
                        record = best
                    signed_qty = record["simulated_fill_quantity"]
                    outlay = (
                        record["simulated_fill_quantity"] * float(record["fill_price"] or 0)
                        + record["commission_cost"]
                    )
                cash -= outlay
            else:
                proceeds = (
                    record["simulated_fill_quantity"] * float(record["fill_price"] or 0)
                    - record["commission_cost"]
                )
                cash += proceeds
            quantities[name] += signed_qty
            turnover += (
                record["simulated_fill_quantity"] * float(record["fill_price"] or refs[name])
            ) / current_equity
            total_cost += float(record["execution_cost"])
            records.append({"asset": name, **record})
        return turnover, records

    for offset, date in enumerate(index):
        frame_rows = {name: frames[name].iloc[offset] for name in names}
        if offset:
            cash *= 1 + cash_rate / periods_per_year
            opens = {name: float(frame_rows[name]["open"]) for name in names}
            equity_open = cash + sum(
                quantities[name] * opens[name] for name in names
            )
        else:
            opens = {name: float(frame_rows[name]["open"]) for name in names}
            equity_open = previous_equity

        turnover = 0.0
        order_records = []
        target_date = index[offset - 1] if fill == "close" and offset else date
        target = (
            targets.loc[target_date].copy()
            if fill != "close" or offset
            else pd.Series(np.nan, index=names, dtype=float)
        )
        has_target = target.notna().all()
        target.name = index[offset - 1] if offset else None
        if fill == "next_open" and has_target:
            turnover, order_records = apply_target(
                date, target, opens, equity_open,
                {name: frame_rows[name].get("volume") for name in names},
            )
        close_values = {
            name: quantities[name] * float(frame_rows[name]["close"])
            for name in names
        }
        equity_close = cash + sum(close_values.values())
        if fill == "close" and offset and has_target:
            refs = {name: float(frame_rows[name]["close"]) for name in names}
            turnover, order_records = apply_target(
                date, target, refs, equity_close,
                {name: frame_rows[name].get("volume") for name in names},
            )
            close_values = {
                name: quantities[name] * float(frame_rows[name]["close"])
                for name in names
            }
            equity_close = cash + sum(close_values.values())
        if equity_close <= 0 or not math.isfinite(equity_close):
            raise ValueError(f"portfolio equity became invalid on {date.date()}")
        daily_return = equity_close / previous_equity - 1
        current_weights = {
            name: (quantities[name] * float(frame_rows[name]["close"]) / equity_close)
            for name in names
        }
        cash_weight = cash / equity_close
        transaction_cost = sum(
            float(item["execution_cost"]) for item in order_records
        )
        rows.append({
            "portfolio_return": daily_return,
            "gross_portfolio_return": daily_return + transaction_cost / previous_equity,
            "equity": equity_close,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "cash_weight": cash_weight,
            "gross_exposure": sum(abs(value) for value in current_weights.values()),
            "execution_audit": order_records,
        })
        weight_rows.append({**current_weights, "cash": cash_weight})
        previous_equity = equity_close
    daily = pd.DataFrame(rows, index=index)
    daily["gross_equity"] = initial_capital * (
        1 + daily["gross_portfolio_return"]
    ).cumprod()
    daily.index.name = index.name
    weights = pd.DataFrame(weight_rows, index=index)
    weights.index.name = index.name
    daily.attrs["total_transaction_costs"] = total_cost
    daily.attrs["cost_schedule"] = schedule
    return daily, weights


def evaluate_portfolio(
    prices: Mapping[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    *,
    market: str,
    start=None,
    end=None,
    initial_capital: float = 100000.0,
    fill: str = "next_open",
    fee_rate: float = 0.0,
    costs: MarketCostSchedule | ExecutionCostModel | None = None,
    liquidity: LiquidityConstraints | None = None,
    cash_rate: float = 0.0,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    benchmark_prices: pd.DataFrame | None = None,
    benchmark_name: str | None = None,
    benchmark_alignment: str = "strict",
    strategy: str = "target_weight_portfolio",
) -> dict:
    """Run a multi-asset portfolio with next-open or next-close execution."""
    profile = evaluation_profile(market)
    names = list(prices)
    if not names:
        raise ValueError("at least one asset is required")
    validated_prices = {
        name: _validate_prices(prices[name], name)
        for name in names
    }
    markets = {infer_market(name).market for name in names}
    if markets and markets != {profile.market}:
        raise ValueError("portfolio assets cross the requested market boundary")
    if isinstance(costs, MarketCostSchedule):
        cost_profile = evaluation_profile(costs.market)
        if cost_profile.market != profile.market or costs.currency != profile.currency:
            raise ValueError("cost schedule market/currency does not match portfolio market")
    if benchmark_alignment not in {"strict", "intersection"}:
        raise ValueError("benchmark_alignment must be strict or intersection")
    common = set.intersection(*(set(frame.index) for frame in validated_prices.values()))
    if not common:
        raise ValueError("portfolio assets have no common trading dates")
    first = max(
        pd.Timestamp(start) if start is not None else min(prices[name].index)
        for name in names
    )
    last = min(
        pd.Timestamp(end) if end is not None else max(prices[name].index)
        for name in names
    )
    index = pd.DatetimeIndex(sorted(day for day in common if first <= day <= last))
    if len(index) < 2:
        raise ValueError("at least two matched portfolio sessions are required")
    selected_prices = {name: validated_prices[name].loc[index] for name in names}
    targets = target_weights.reindex(index=index)
    config = EvaluationConfig(
        market=profile.market,
        currency=profile.currency,
        fill=fill,
        initial_capital=initial_capital,
        fee_rate=fee_rate,
        cash_rate=cash_rate,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    daily, weights = _simulate_weight_portfolio(
        selected_prices,
        targets,
        initial_capital=initial_capital,
        fill=fill,
        fee_rate=fee_rate,
        costs=costs,
        liquidity=liquidity,
        cash_rate=cash_rate,
        periods_per_year=periods_per_year,
    )
    returns = daily["portfolio_return"].iloc[1:]
    metrics = _risk_metrics(
        returns,
        initial_capital,
        periods_per_year,
        risk_free_rate,
        turnover=daily["turnover"],
        transaction_cost=float(daily["transaction_cost"].sum()),
    )
    metrics["borrow_costs"] = 0.0
    metrics["gross_total_return"] = float(
        (1 + daily["gross_portfolio_return"]).prod() - 1
    )
    metrics["net_total_return"] = metrics["total_return"]
    metrics["average_exposure"] = float(daily["gross_exposure"].mean())
    benchmark = None
    if benchmark_prices is not None:
        benchmark_frame = _validate_prices(benchmark_prices, "benchmark")
        missing = index.difference(benchmark_frame.index)
        if benchmark_alignment == "strict" and len(missing):
            raise ValueError(
                f"benchmark missing {len(missing)} matched portfolio sessions"
            )
        matched_index = index.intersection(benchmark_frame.index).sort_values()
        if len(matched_index) < 2:
            raise ValueError("benchmark alignment needs at least two common price observations")
        alignment_report = align_benchmark_returns(
            returns.dropna(),
            benchmark_frame["close"].pct_change(fill_method=None).dropna(),
            mode=benchmark_alignment,
        ).report
        benchmark_frame = benchmark_frame.loc[matched_index].copy()
        benchmark_frame["signal"] = 1.0
        resolver, schedule = _cost_resolver(costs, fee_rate)
        base_result = run_backtest(
            benchmark_frame,
            initial_capital,
            0.0 if resolver else fee_rate,
            fill=fill,
            execution_cost=resolver,
            liquidity=liquidity,
        )
        benchmark_returns = base_result["strategy_return"].iloc[1:].fillna(0)
        benchmark_cost, _ = _cost_breakdown(
            base_result, schedule, initial_capital,
            fee_rate if resolver is None else 0.0,
        )
        benchmark_metrics = _risk_metrics(
            benchmark_returns, initial_capital, periods_per_year, risk_free_rate,
            position=base_result["position"], turnover=base_result["trade"],
            transaction_cost=benchmark_cost,
        )
        comparison_metrics = None
        if benchmark_alignment == "intersection":
            matched_daily = daily.loc[matched_index]
            matched_portfolio_returns = matched_daily["equity"].pct_change(
                fill_method=None
            ).dropna()
            if matched_portfolio_returns.empty:
                raise ValueError("benchmark intersection has fewer than two scored observations")
            comparison_metrics = _risk_metrics(
                matched_portfolio_returns,
                initial_capital,
                periods_per_year,
                risk_free_rate,
                turnover=matched_daily.get("turnover"),
                transaction_cost=float(matched_daily["transaction_cost"].sum()),
            )
        portfolio_comparison = comparison_metrics or metrics
        metrics["benchmark_relative_performance"] = (
            portfolio_comparison["total_return"] - benchmark_metrics["total_return"]
        )
        benchmark = {
            "name": benchmark_name or profile.benchmark,
            "start": matched_index[0].isoformat(),
            "end": matched_index[-1].isoformat(),
            "metrics": benchmark_metrics,
            "assumption": "matched sessions; same fill and cost assumptions",
            "alignment": alignment_report,
            "portfolio_comparison_metrics": comparison_metrics,
        }
    else:
        metrics["benchmark_relative_performance"] = None
    schedule = costs if isinstance(costs, MarketCostSchedule) else None
    dataset_fingerprints = {
        name: fingerprint_dataset(frame)
        for name, frame in selected_prices.items()
    }
    target_fingerprint = fingerprint_dataset(targets)
    report = {
        "schema_version": "1",
        "market": profile.market,
        "currency": profile.currency,
        "assets": names,
        "strategy": strategy,
        "evaluation_period": {
            "start": index[0].isoformat(),
            "end": index[-1].isoformat(),
            "observations": len(index),
        },
        "metrics": metrics,
        "dataset_fingerprints": dataset_fingerprints,
        "target_fingerprint": target_fingerprint,
        "evaluation_config": asdict(config),
        "cost_assumptions": (
            asdict(costs)
            if isinstance(costs, (MarketCostSchedule, ExecutionCostModel))
            else None
        ),
        "benchmark": benchmark,
        "assumptions": {
            "fill": fill,
            "fill_label": config.fill_label,
            "signal_information_cutoff": "daily close",
            "execution": "next available open" if fill == "next_open" else "next available close",
            "transaction_cost_classification": "simulated_estimate",
            "cost_schedule_source": schedule.source if schedule else "caller-supplied flat assumptions",
            "benchmark_alignment": benchmark_alignment,
            "currency": config.currency,
            "cash_rate": cash_rate,
        },
        "warnings": [
            "Historical evaluation is not evidence of future profitability.",
            *(["No benchmark data supplied; benchmark-relative performance is undefined."]
              if benchmark is None else []),
        ],
    }
    if benchmark is not None and benchmark_alignment == "intersection":
        report["warnings"].append(
            "Benchmark-relative metrics use common-date intersection observations "
            "and do not cover the full portfolio period."
        )
    report["evaluation_id"] = hashlib.sha256(json.dumps(
        {
            "report": report,
            "datasets": dataset_fingerprints,
            "targets": target_fingerprint,
        },
        sort_keys=True, default=str, separators=(",", ":"),
    ).encode()).hexdigest()
    return {
        "report": report,
        "unified_report": normalize_report(report),
        "daily": daily,
        "weights": weights,
    }


def evaluate_walk_forward(
    prices: pd.DataFrame,
    *,
    market: str,
    strategy: str,
    parameter_grid: Sequence[Mapping],
    walk_forward_config,
    costs=None,
    asset: str = "asset",
    selection_metric: str = "sharpe_ratio",
    config: EvaluationConfig | None = None,
):
    """Select parameters only on prior training/validation windows, then test once."""
    from research.validation import walk_forward_strategy_validation

    prices = _validate_prices(prices, asset)

    def evaluate(period, params):
        evaluation = evaluate_strategy(
            prices,
            market=market,
            strategy=strategy,
            strategy_params=params,
            asset=asset,
            start=period[0],
            end=period[-1],
            config=config,
            costs=costs,
        )
        return evaluation["report"]["metrics"]

    return walk_forward_strategy_validation(
        prices.index,
        walk_forward_config,
        parameter_grid,
        evaluate,
        evaluate,
        selection_metric=selection_metric,
    )


def write_evaluation_report(path: str | Path, report: Mapping) -> Path:
    """Write a deterministic JSON report (without runtime result objects)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path
