"""StockForge 3.0 portfolio execution and reporting interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from portfolio.risk import analyze_portfolio
from research.canonical_evaluation import evaluate_portfolio


@dataclass(frozen=True)
class PortfolioEngineConfig:
    """Configuration for canonical, portfolio-level historical evaluation."""

    market: str = "United States"
    initial_capital: float = 100000.0
    fill: str = "next_open"
    fee_rate: float = 0.0
    cash_rate: float = 0.0
    risk_free_rate: float = 0.0
    periods_per_year: int = 252
    var_confidence: float = 0.95

    def __post_init__(self):
        if self.fill not in {"next_open", "close"}:
            raise ValueError("fill must be 'next_open' or 'close'")
        if self.initial_capital <= 0 or not np.isfinite(self.initial_capital):
            raise ValueError("initial_capital must be finite and positive")
        if not np.isfinite(self.cash_rate) or self.cash_rate < 0:
            raise ValueError("cash_rate must be finite and nonnegative")
        if not np.isfinite(self.risk_free_rate):
            raise ValueError("risk_free_rate must be finite")
        if not np.isfinite(self.var_confidence) or not 0.5 < self.var_confidence < 1:
            raise ValueError("var_confidence must be between 0.5 and 1")


def historical_tail_risk(returns: pd.Series, confidence: float = 0.95) -> dict:
    """Calculate historical VaR and CVaR from realized portfolio returns."""
    values = pd.Series(returns, dtype=float).dropna()
    if values.empty:
        raise ValueError("returns must contain at least one observation")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("returns must be finite")
    quantile = float(values.quantile(1 - confidence))
    tail = values[values <= quantile]
    cvar = float(tail.mean()) if not tail.empty else quantile
    return {
        "method": "historical",
        "confidence": float(confidence),
        "horizon": "one portfolio observation",
        "var": quantile,
        "cvar": cvar,
    }


def _validate_targets(target_weights: pd.DataFrame, assets: list[str]) -> pd.DataFrame:
    if not isinstance(target_weights, pd.DataFrame):
        raise ValueError("target_weights must be a DataFrame")
    if target_weights.index.duplicated().any():
        raise ValueError("target weight dates must be unique")
    if not isinstance(target_weights.index, pd.DatetimeIndex):
        raise ValueError("target weight dates must use a DatetimeIndex")
    missing = set(assets).difference(target_weights.columns)
    if missing:
        raise ValueError(f"target weights missing assets: {', '.join(sorted(missing))}")
    targets = target_weights.reindex(columns=assets)
    values = targets.to_numpy(dtype=float)
    no_instruction = np.isnan(values).all(axis=1)
    for position, row in enumerate(values):
        if no_instruction[position]:
            continue
        if np.isnan(row).any():
            raise ValueError("target weight rows cannot partially omit assets")
        if not np.isfinite(row).all():
            raise ValueError("target weights must be finite")
        if (row < -1e-10).any():
            raise ValueError("target weights must be long-only")
        if row.sum() > 1 + 1e-8:
            raise ValueError("target weights cannot sum to more than one")
    return targets


class PortfolioEngineV3:
    """Shared portfolio-level execution and reporting entry point."""

    def __init__(self, config: PortfolioEngineConfig | None = None):
        self.config = config or PortfolioEngineConfig()

    def evaluate(
        self,
        prices: Mapping[str, pd.DataFrame],
        target_weights: pd.DataFrame,
        *,
        costs=None,
        liquidity=None,
        benchmark_prices: pd.DataFrame | None = None,
        benchmark_name: str | None = None,
        start=None,
        end=None,
    ) -> dict:
        if not prices:
            raise ValueError("at least one asset is required")
        targets = _validate_targets(target_weights, list(prices))
        evaluation = evaluate_portfolio(
            prices,
            targets,
            market=self.config.market,
            start=start,
            end=end,
            initial_capital=self.config.initial_capital,
            fill=self.config.fill,
            fee_rate=self.config.fee_rate,
            costs=costs,
            liquidity=liquidity,
            cash_rate=self.config.cash_rate,
            risk_free_rate=self.config.risk_free_rate,
            periods_per_year=self.config.periods_per_year,
            benchmark_prices=benchmark_prices,
            benchmark_name=benchmark_name,
            strategy="StockForge 3.0 target-weight portfolio",
        )
        daily = evaluation["daily"].copy()
        weights = evaluation["weights"].copy()
        returns = daily["portfolio_return"].iloc[1:].dropna()
        tail = historical_tail_risk(returns, self.config.var_confidence)
        portfolio_risk = analyze_portfolio(
            daily["portfolio_return"],
            weights=weights,
            asset_returns=pd.DataFrame(
                {
                    asset: prices[asset]["close"].pct_change(fill_method=None)
                    for asset in prices
                    if "close" in prices[asset]
                }
            ).reindex(daily.index),
            risk_free_rate=self.config.risk_free_rate,
            periods_per_year=self.config.periods_per_year,
        )
        reconciliation = {
            "initial_capital": float(self.config.initial_capital),
            "final_equity": float(daily["equity"].iloc[-1]),
            "cash_weight_last": float(daily["cash_weight"].iloc[-1]),
            "invested_exposure_last": float(
                weights.drop(columns=["cash"], errors="ignore").iloc[-1].sum()
            ),
            "gross_exposure_last": float(daily["gross_exposure"].iloc[-1]),
            "turnover_total": float(daily["turnover"].sum()),
            "transaction_cost_total": float(daily["transaction_cost"].sum()),
        }
        evaluation["report"]["schema_version"] = "3"
        evaluation["report"]["engine"] = "PortfolioEngineV3"
        evaluation["report"]["configuration"] = asdict(self.config)
        evaluation["report"]["tail_risk"] = tail
        evaluation["report"]["portfolio_risk"] = portfolio_risk
        evaluation["report"]["reconciliation"] = reconciliation
        evaluation["report"]["warnings"].append(
            "Tail-risk estimates are historical descriptive measures, not probabilistic forecasts."
        )
        evaluation["reconciliation"] = reconciliation
        evaluation["tail_risk"] = tail
        return evaluation
