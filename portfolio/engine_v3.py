"""StockForge 3.0 portfolio execution and reporting interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping

import numpy as np
import pandas as pd

from data.dataset import fingerprint_dataset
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
        if not isinstance(self.market, str) or not self.market.strip():
            raise ValueError("market must be a non-empty string")
        if self.fill not in {"next_open", "close"}:
            raise ValueError("fill must be 'next_open' or 'close'")
        numeric = {}
        for name in ("initial_capital", "fee_rate", "cash_rate", "risk_free_rate", "var_confidence"):
            raw_value = getattr(self, name)
            if isinstance(raw_value, (bool, np.bool_)) or not isinstance(
                raw_value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be numeric")
            try:
                numeric[name] = float(raw_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be numeric") from exc
            if not math.isfinite(numeric[name]):
                raise ValueError(f"{name} must be finite")
        if isinstance(self.initial_capital, bool) or numeric["initial_capital"] <= 0:
            raise ValueError("initial_capital must be finite and positive")
        if numeric["fee_rate"] < 0:
            raise ValueError("fee_rate must be finite and nonnegative")
        if numeric["cash_rate"] < 0:
            raise ValueError("cash_rate must be finite and nonnegative")
        if isinstance(self.periods_per_year, bool) or not isinstance(
            self.periods_per_year, (int, np.integer)
        ) or self.periods_per_year < 1:
            raise ValueError("periods_per_year must be a positive integer")
        if not 0.5 < numeric["var_confidence"] < 1:
            raise ValueError("var_confidence must be between 0.5 and 1")


def historical_tail_risk(returns: pd.Series, confidence: float = 0.95) -> dict:
    """Return historical loss VaR and expected shortfall at a confidence level.

    VaR is the empirical inverted-CDF quantile of one-period losses (-returns).
    CVaR/expected shortfall averages exactly the worst ``1 - confidence``
    probability mass, fractionally weighting the boundary observation when
    the finite sample does not contain an integer number of tail observations.
    Positive values denote losses; negative values denote gains.
    """
    try:
        confidence = float(confidence)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("confidence must be between 0.5 and 1") from exc
    if not math.isfinite(confidence) or not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    values = pd.Series(returns, dtype=float).dropna()
    if values.empty:
        raise ValueError("returns must contain at least one observation")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("returns must be finite")
    if (values < -1).any():
        raise ValueError("portfolio returns cannot be below -100%")
    losses = np.sort(-values.to_numpy(dtype=float))[::-1]
    var = float(np.quantile(losses, confidence, method="inverted_cdf"))
    tail_mass = (1 - confidence) * len(losses)
    full_count = int(math.floor(tail_mass))
    fraction = tail_mass - full_count
    tail_weights = np.ones(full_count, dtype=float)
    if fraction > 0:
        tail_weights = np.append(tail_weights, fraction)
    tail_losses = losses[:len(tail_weights)]
    scale = float(np.max(np.abs(tail_losses))) if len(tail_losses) else 0.0
    cvar = (
        float(scale * (
            math.fsum(
                float(loss / scale) * float(weight)
                for loss, weight in zip(tail_losses, tail_weights)
            ) / tail_mass
        ))
        if scale else 0.0
    )
    return {
        "method": "historical",
        "confidence": confidence,
        "horizon": "one portfolio observation",
        "observations": int(len(losses)),
        "sign_convention": "positive values denote losses; negative values denote gains",
        "quantile_estimator": "empirical inverted CDF",
        "var": var,
        "cvar": cvar,
    }


def _validate_targets(target_weights: pd.DataFrame, assets: list[str]) -> pd.DataFrame:
    if not isinstance(target_weights, pd.DataFrame):
        raise ValueError("target_weights must be a DataFrame")
    if target_weights.index.duplicated().any():
        raise ValueError("target weight dates must be unique")
    if not isinstance(target_weights.index, pd.DatetimeIndex):
        raise ValueError("target weight dates must use a DatetimeIndex")
    if target_weights.index.hasnans or not target_weights.index.is_monotonic_increasing:
        raise ValueError("target weight dates must be non-missing and sorted")
    if target_weights.columns.has_duplicates:
        raise ValueError("target weight asset columns must be unique")
    missing = set(assets).difference(target_weights.columns)
    if missing:
        raise ValueError(f"target weights missing assets: {', '.join(sorted(missing))}")
    targets = target_weights.reindex(columns=assets)
    values = targets.to_numpy(dtype=float, copy=True)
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
        if (row < 0).any() or row.sum() > 1:
            values[position] = np.maximum(row, 0.0)
            total = float(values[position].sum())
            if total > 1:
                values[position] /= total
    return pd.DataFrame(values, index=targets.index, columns=targets.columns)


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
        decision_target_fingerprint = fingerprint_dataset(targets)
        price_indexes = [frame.index for frame in prices.values()]
        if any(not isinstance(index, pd.DatetimeIndex) for index in price_indexes):
            raise ValueError("portfolio prices must use DatetimeIndex values")
        if any(index.tz != target_weights.index.tz for index in price_indexes):
            raise ValueError("target and price dates must use matching time zones")
        matched_index = pd.DatetimeIndex(
            sorted(set.intersection(*(set(index) for index in price_indexes)))
        )
        matched_targets = targets.reindex(matched_index)
        execution_targets = (
            matched_targets.shift(1) if self.config.fill == "next_open" else matched_targets
        )
        evaluation = evaluate_portfolio(
            prices,
            execution_targets,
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
        risk_weights = weights.reindex(returns.index)
        asset_returns = pd.DataFrame(
            {
                asset: prices[asset]["close"].pct_change(fill_method=None)
                for asset in prices
                if "close" in prices[asset]
            }
        ).reindex(returns.index)
        complete_asset_returns = asset_returns.dropna(how="any")
        risky_weights = (
            risk_weights.iloc[-1].drop(labels=["cash"], errors="ignore").to_numpy(dtype=float)
            if not risk_weights.empty else np.array([], dtype=float)
        )
        risk_variance = 0.0
        if len(complete_asset_returns) >= 2 and np.any(np.abs(risky_weights) > 0):
            covariance = complete_asset_returns.cov().to_numpy(dtype=float)
            risk_variance = float(risky_weights @ covariance @ risky_weights)
        risk_attribution_available = (
            len(complete_asset_returns) >= 2 and risk_variance > 1e-24
        )
        portfolio_risk = analyze_portfolio(
            returns,
            weights=risk_weights,
            asset_returns=asset_returns if risk_attribution_available else None,
            turnover=daily["turnover"].reindex(returns.index),
            risk_free_rate=self.config.risk_free_rate,
            periods_per_year=self.config.periods_per_year,
        )
        portfolio_risk["risk_attribution"] = {
            "available": bool(risk_attribution_available),
            "method": "historical close-return covariance using latest close weights",
            "observations": int(len(complete_asset_returns)),
            "reason": (
                None if risk_attribution_available
                else "insufficient observations or zero weighted portfolio variance"
            ),
        }
        evaluation["portfolio_risk"] = portfolio_risk
        final_equity = float(daily["equity"].iloc[-1])
        final_cash = float(daily["cash_weight"].iloc[-1] * final_equity)
        final_positions = {
            asset: float(weights.iloc[-1][asset] * final_equity)
            for asset in prices
        }
        trade_costs = daily["execution_audit"].map(
            lambda records: sum(float(record["execution_cost"]) for record in records)
        )
        if not np.allclose(trade_costs.to_numpy(), daily["transaction_cost"].to_numpy()):
            raise ArithmeticError("execution audit costs do not reconcile to portfolio ledger")
        daily_equity_identity = (
            daily["cash_weight"]
            + weights.drop(columns=["cash"], errors="ignore").sum(axis=1)
        ) * daily["equity"]
        if not np.allclose(
            daily_equity_identity.to_numpy(),
            daily["equity"].to_numpy(),
            rtol=1e-10,
            atol=1e-8,
        ):
            raise ArithmeticError("cash and marked positions do not reconcile to daily equity")
        equity_identity = (
            final_cash + math.fsum(final_positions.values())
        )
        if not math.isclose(equity_identity, final_equity, rel_tol=1e-10, abs_tol=1e-8):
            raise ArithmeticError("cash and marked positions do not reconcile to equity")
        reconciliation = {
            "initial_capital": float(self.config.initial_capital),
            "final_equity": final_equity,
            "cash_balance_last": final_cash,
            "position_market_values_last": final_positions,
            "positions_value_last": math.fsum(final_positions.values()),
            "equity_identity_error_last": float(equity_identity - final_equity),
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
        evaluation["report"]["target_timing"] = {
            "input": "target weights available at the dated close",
            "execution": (
                "next available open" if self.config.fill == "next_open"
                else "next available close"
            ),
            "alignment": (
                "V3 shifts close-dated target weights by one matched session"
                if self.config.fill == "next_open"
                else "canonical evaluator executes close-dated weights at the next close"
            ),
            "decision_target_fingerprint": decision_target_fingerprint,
        }
        evaluation["report"]["tail_risk"] = tail
        report_risk = dict(portfolio_risk)
        for key in ("risk_contributions", "correlation"):
            if isinstance(report_risk.get(key), pd.DataFrame):
                report_risk[key] = report_risk[key].to_dict(orient="index")
        evaluation["report"]["portfolio_risk"] = report_risk
        evaluation["report"]["reconciliation"] = reconciliation
        evaluation["report"]["warnings"].append(
            "Tail-risk estimates are historical descriptive measures, not probabilistic forecasts."
        )
        evaluation["report"]["warnings"].append(
            "Risk attribution uses latest close weights with historical close-to-close asset returns; "
            "it is context, not realized strategy return attribution."
        )
        evaluation["reconciliation"] = reconciliation
        evaluation["tail_risk"] = tail
        report = evaluation["report"]
        report_without_id = {key: value for key, value in report.items() if key != "evaluation_id"}
        report["evaluation_id"] = hashlib.sha256(json.dumps(
            {
                "report": report_without_id,
                "datasets": report["dataset_fingerprints"],
                "targets": report["target_fingerprint"],
            },
            sort_keys=True, default=str, separators=(",", ":"),
        ).encode()).hexdigest()
        return evaluation
