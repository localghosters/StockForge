"""Advanced portfolio intelligence: stress testing, scenarios, risk decomposition and rebalancing.

All functions are analytical and simulation-only. No orders are placed or transmitted.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from portfolio.risk import analyze_portfolio, risk_contributions

PERIODS_PER_YEAR = 252


def _validate_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns must be a non-empty DataFrame")
    if returns.columns.has_duplicates:
        raise ValueError("asset names must be unique")
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.index.has_duplicates \
            or not returns.index.is_monotonic_increasing:
        raise ValueError("returns must use a sorted unique DatetimeIndex")
    numeric = returns.astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("returns must be finite")
    if (numeric < -1).any().any():
        raise ValueError("returns cannot be below -100%")
    return numeric


def _weights_series(weights: Mapping[str, float] | pd.Series, assets: list[str]) -> pd.Series:
    if isinstance(weights, pd.Series):
        source = weights.to_dict()
    elif isinstance(weights, Mapping):
        source = dict(weights)
    else:
        raise ValueError("weights must be a mapping or Series")
    cleaned = {}
    for key, value in source.items():
        name = str(key)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("weights must be numeric")
        number = float(value)
        if not math.isfinite(number) or number < -1e-12:
            raise ValueError("weights must be finite and nonnegative (long-only analysis)")
        cleaned[name] = max(0.0, number)
    unknown = sorted(name for name, value in cleaned.items() if name not in assets and value > 1e-12)
    if unknown:
        raise ValueError(f"weights contain unknown assets: {', '.join(unknown)}")
    result = pd.Series({asset: float(cleaned.get(asset, 0.0)) for asset in assets}, dtype=float)
    total = float(sum(cleaned.values()))
    if total > 1 + 1e-8:
        raise ValueError("risky weights cannot sum to more than 1.0 (cash is the remainder)")
    return result


def _cash_weight(weights: pd.Series) -> float:
    return max(0.0, 1.0 - float(weights.sum()))


def _concentration(weights: pd.Series) -> dict[str, float]:
    risky = weights[weights > 0]
    hhi = float((weights ** 2).sum())
    return {
        "gross_exposure": float(weights.sum()),
        "cash_weight": _cash_weight(weights),
        "concentration_hhi": hhi,
        "effective_number_of_assets": float(1 / hhi) if hhi > 0 else 0.0,
        "largest_weight": float(weights.max()) if len(weights) else 0.0,
    }


def scenario_analysis(
    weights: Mapping[str, float] | pd.Series,
    shocks: Mapping[str, float],
    portfolio_value: float = 100000.0,
) -> dict[str, Any]:
    """Apply hypothetical price shocks to current holdings and report estimated effects.

    Shocks are fractional price changes per asset (for example ``-0.10`` for a 10% fall).
    Assets in weights without a shock are assumed unchanged. Cash earns no scenario return.
    """
    if not isinstance(shocks, Mapping) or not shocks:
        raise ValueError("shocks must be a non-empty mapping of asset to fractional price change")
    try:
        portfolio_value = float(portfolio_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("portfolio_value must be numeric") from exc
    if not math.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError("portfolio_value must be finite and positive")
    assets = sorted({str(key) for key in weights} | {str(key) for key in shocks})
    weight_series = _weights_series(weights, assets)
    cleaned_shocks = {}
    for asset in assets:
        value = float(shocks.get(asset, 0.0))
        if not math.isfinite(value) or value <= -1.0:
            raise ValueError("shocks must be finite and greater than -100%")
        cleaned_shocks[asset] = value
    contributions = {}
    portfolio_return = 0.0
    for asset in assets:
        asset_return = cleaned_shocks[asset]
        contribution = float(weight_series[asset]) * asset_return
        portfolio_return += contribution
        contributions[asset] = {
            "weight": float(weight_series[asset]),
            "shock": float(asset_return),
            "return_contribution": float(contribution),
            "value_change": float(portfolio_value * contribution),
        }
    total_value_change = float(portfolio_value * portfolio_return)
    value_after = float(portfolio_value * (1 + portfolio_return))
    after_weights = {}
    if 1 + portfolio_return > 0:
        for asset in assets:
            after_weights[asset] = float(
                weight_series[asset] * (1 + cleaned_shocks[asset]) / (1 + portfolio_return)
            )
        cash_after = _cash_weight(weight_series) / (1 + portfolio_return)
    else:
        after_weights = {asset: 0.0 for asset in assets}
        cash_after = 0.0
    after_series = pd.Series(after_weights, dtype=float)
    before = _concentration(weight_series)
    after = _concentration(after_series)
    return {
        "portfolio_value_before": float(portfolio_value),
        "portfolio_value_after": value_after,
        "estimated_value_change": total_value_change,
        "portfolio_return": float(portfolio_return),
        "potential_drawdown": float(min(0.0, portfolio_return)),
        "asset_contributions": contributions,
        "exposure_before": before,
        "exposure_after": {
            "risky_weight_after": after["gross_exposure"],
            "cash_weight_after": float(cash_after),
            "concentration_hhi_after": after["concentration_hhi"],
            "largest_weight_after": after["largest_weight"],
        },
        "assumptions": {
            "weights": "current risky weights; unallocated capital is cash at 0% scenario return",
            "shocks": "instantaneous fractional price changes with no trading or costs",
        },
    }


def _covariance_inputs(weights: pd.Series, returns: pd.DataFrame):
    assets = [asset for asset in weights.index if asset in returns.columns]
    missing = [asset for asset in weights.index if asset not in returns.columns and weights[asset] > 0]
    if missing:
        raise ValueError(f"returns missing for held assets: {', '.join(missing)}")
    aligned_weights = weights[assets]
    numeric = _validate_returns(returns[assets])
    complete = numeric.dropna(how="any")
    if len(complete) < 2:
        raise ValueError("at least two complete observations are needed for covariance")
    covariance = complete.cov().to_numpy(dtype=float) * PERIODS_PER_YEAR
    vector = aligned_weights.to_numpy(dtype=float)
    return assets, aligned_weights, complete, covariance, vector


def _portfolio_volatility(covariance: np.ndarray, vector: np.ndarray) -> float:
    variance = float(vector @ covariance @ vector)
    return float(math.sqrt(max(variance, 0.0)))


def risk_decomposition(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | pd.Series,
) -> dict[str, Any]:
    """Euler risk decomposition: marginal, component, volatility and correlation contributions."""
    if not isinstance(asset_returns, pd.DataFrame) or asset_returns.empty:
        raise ValueError("asset_returns must be a non-empty DataFrame")
    if asset_returns.columns.has_duplicates:
        raise ValueError("asset names must be unique")
    numeric = _validate_returns(asset_returns)
    columns = list(numeric.columns)
    raw_keys = list(weights.keys()) if isinstance(weights, Mapping) else list(weights.index)
    weight_series = _weights_series(
        weights, sorted(set(columns) | {str(key) for key in raw_keys})
    )
    assets, aligned_weights, complete, covariance, vector = _covariance_inputs(weight_series, numeric)
    portfolio_variance = float(vector @ covariance @ vector)
    portfolio_volatility = math.sqrt(max(portfolio_variance, 0.0))
    if portfolio_volatility <= 1e-15:
        component_risk = np.zeros(len(vector))
        pct = np.full(len(vector), np.nan)
    else:
        component_risk = vector * (covariance @ vector) / portfolio_volatility
        pct = component_risk / portfolio_volatility
    diagonal_vol = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    marginal = np.zeros(len(vector))
    correlation_with_portfolio = np.full(len(vector), np.nan)
    for index in range(len(vector)):
        if diagonal_vol[index] > 1e-15 and portfolio_volatility > 1e-15:
            marginal[index] = float((covariance @ vector)[index] / portfolio_volatility)
            correlation_with_portfolio[index] = float(
                (covariance @ vector)[index] / (diagonal_vol[index] * portfolio_volatility)
            )
    existing = risk_contributions(complete.tail(min(len(complete), 252)), aligned_weights)
    rows = []
    for index, asset in enumerate(assets):
        standalone = float(vector[index] * diagonal_vol[index])
        rows.append({
            "asset": asset,
            "weight": float(vector[index]),
            "annualized_volatility": float(diagonal_vol[index]),
            "standalone_volatility_contribution": standalone,
            "correlation_adjustment": float(component_risk[index] - standalone),
            "marginal_risk_contribution": float(marginal[index]),
            "component_risk_contribution": float(component_risk[index]),
            "component_risk_pct": None if not math.isfinite(float(pct[index])) else float(pct[index]),
            "correlation_with_portfolio": None
            if not math.isfinite(float(correlation_with_portfolio[index]))
            else float(correlation_with_portfolio[index]),
            "variance_contribution_pct": None
            if not math.isfinite(float(pct[index])) else float(pct[index]),
            "risk_contribution_252d": float(existing.loc[asset, "risk_contribution"]),
        })
    weighted_returns = (complete[assets] @ aligned_weights).tail(min(len(complete), 252))
    risk_summary = analyze_portfolio(
        weighted_returns,
        weights=aligned_weights,
        asset_returns=complete[assets].tail(min(len(complete), 252)),
        periods_per_year=PERIODS_PER_YEAR,
    )
    correlation = complete[assets].corr().round(8).to_dict()
    return {
        "assets": assets,
        "risk_contributions": rows,
        "portfolio": {
            "annualized_volatility": float(portfolio_volatility),
            "variance": float(portfolio_variance),
            "sum_component_risk": float(np.sum(component_risk)),
            "sum_component_risk_pct": float(np.nansum(pct)),
            "concentration": _concentration(aligned_weights),
            "historical_metrics": {
                key: value for key, value in risk_summary.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
            "correlation": correlation,
            "observations": int(len(complete)),
        },
        "assumptions": {
            "volatility": "annualized sample covariance multiplied by 252",
            "weights": "risky weights; cash is excluded from risk contributions",
            "euler": "component contributions sum to portfolio volatility when variance > 0",
        },
    }


def _correlation_spike_covariance(covariance: np.ndarray, shock: float) -> np.ndarray:
    if not 0 <= float(shock) <= 1:
        raise ValueError("correlation shock must be between zero and one")
    vols = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    safe_vols = np.where(vols > 0, vols, 1.0)
    correlation = covariance / np.outer(safe_vols, safe_vols)
    correlation = np.clip(correlation, -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)
    shocked = (1 - float(shock)) * correlation + float(shock) * np.ones_like(correlation)
    np.fill_diagonal(shocked, 1.0)
    return shocked * np.outer(safe_vols, safe_vols)


def _default_scenarios(weights: pd.Series, returns: pd.DataFrame) -> dict[str, dict[str, Any]]:
    largest = str(weights.idxmax()) if len(weights) and weights.max() > 0 else None
    shocks = {asset: -0.10 for asset in returns.columns}
    worst = {
        asset: float(returns[asset].min()) for asset in returns.columns
        if math.isfinite(float(returns[asset].min()))
    }
    scenarios = {
        "broad_market_decline": {"type": "shock", "shocks": shocks},
        "severe_market_decline": {"type": "shock", "shocks": {asset: -0.20 for asset in returns.columns}},
        "simultaneous_worst_history": {"type": "shock", "shocks": worst},
        "volatility_doubles": {"type": "volatility_shock", "multiplier": 2.0},
        "correlation_spike": {"type": "correlation_spike", "shock": 0.5},
    }
    if largest:
        scenarios["largest_holding_shock"] = {"type": "shock", "shocks": {largest: -0.20}}
    return scenarios


def stress_test(
    weights: Mapping[str, float] | pd.Series,
    returns: pd.DataFrame,
    *,
    portfolio_value: float = 100000.0,
    scenarios: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run documented historical-style and hypothetical stress scenarios on a portfolio."""
    numeric = _validate_returns(returns)
    weight_series = _weights_series(weights, list(numeric.columns))
    assets, aligned_weights, complete, covariance, vector = _covariance_inputs(weight_series, numeric)
    base_volatility = _portfolio_volatility(covariance, vector)
    if scenarios is None:
        scenario_definitions = _default_scenarios(aligned_weights, complete)
    else:
        if not isinstance(scenarios, Mapping) or not scenarios:
            raise ValueError("scenarios must be a non-empty mapping")
        scenario_definitions = dict(scenarios)
    results = []
    for name, definition in scenario_definitions.items():
        if not isinstance(definition, Mapping):
            raise ValueError(f"scenario {name!r} must be a mapping")
        kind = str(definition.get("type", "shock"))
        try:
            if kind == "shock":
                shocks = definition.get("shocks")
                if not isinstance(shocks, Mapping):
                    raise ValueError("shock scenario requires a shocks mapping")
                analysis = scenario_analysis(
                    aligned_weights.to_dict(), shocks, portfolio_value=portfolio_value,
                )
                results.append({"name": str(name), "type": "shock", "status": "completed", **analysis})
            elif kind == "volatility_shock":
                multiplier = float(definition.get("multiplier", 2.0))
                if not math.isfinite(multiplier) or multiplier <= 0:
                    raise ValueError("volatility multiplier must be finite and positive")
                stressed = covariance * multiplier ** 2
                stressed_volatility = _portfolio_volatility(stressed, vector)
                results.append({
                    "name": str(name), "type": "volatility_shock", "status": "completed",
                    "multiplier": multiplier,
                    "portfolio_volatility_before": base_volatility,
                    "portfolio_volatility_after": stressed_volatility,
                    "volatility_change": stressed_volatility - base_volatility,
                    "asset_volatility_multiplier": multiplier,
                    "assumptions": "asset covariance scaled by the multiplier squared; no price change assumed",
                })
            elif kind == "correlation_spike":
                shock = float(definition.get("shock", 0.5))
                stressed = _correlation_spike_covariance(covariance, shock)
                stressed_volatility = _portfolio_volatility(stressed, vector)
                results.append({
                    "name": str(name), "type": "correlation_spike", "status": "completed",
                    "correlation_shock": shock,
                    "portfolio_volatility_before": base_volatility,
                    "portfolio_volatility_after": stressed_volatility,
                    "volatility_change": stressed_volatility - base_volatility,
                    "assumptions": "correlations move linearly toward 1 by the shock fraction; volatilities unchanged",
                })
            elif kind == "historical_window":
                start = pd.Timestamp(definition["start"])
                end = pd.Timestamp(definition["end"])
                window = complete.loc[start:end]
                if len(window) < 1:
                    raise ValueError("historical window has no complete observations")
                cumulative = (1 + window).prod() - 1
                analysis = scenario_analysis(
                    aligned_weights.to_dict(), cumulative.to_dict(), portfolio_value=portfolio_value,
                )
                results.append({
                    "name": str(name), "type": "historical_window", "status": "completed",
                    "start": window.index[0].isoformat(), "end": window.index[-1].isoformat(),
                    **analysis,
                })
            else:
                raise ValueError(f"unknown scenario type: {kind}")
        except (ValueError, KeyError, TypeError) as exc:
            results.append({"name": str(name), "type": kind, "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}"})
    return {
        "portfolio": {
            "weights": {asset: float(aligned_weights[asset]) for asset in assets},
            "concentration": _concentration(aligned_weights),
            "annualized_volatility": base_volatility,
            "observations": int(len(complete)),
        },
        "scenarios": results,
        "assumptions": {
            "returns": "common complete daily observations from the supplied return frame",
            "hypothetical_shocks": "instantaneous asset moves; cash return is zero",
            "risk_scenarios": "covariance/correlation stresses change estimated volatility, not a forecast",
        },
        "note": "Stress results use historical information and documented assumptions; they are not predictions.",
    }


def worst_historical_window(
    weights: Mapping[str, float] | pd.Series,
    returns: pd.DataFrame,
    *,
    window: int = 20,
    portfolio_value: float = 100000.0,
) -> dict[str, Any]:
    """Find the worst rolling window for fixed weights and report it as a historical scenario."""
    numeric = _validate_returns(returns)
    weight_series = _weights_series(weights, list(numeric.columns))
    assets, aligned_weights, complete, _, _ = _covariance_inputs(weight_series, numeric)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    if len(complete) < int(window):
        raise ValueError("not enough complete observations for the requested window")
    vector = aligned_weights.to_numpy(dtype=float)
    asset_values = complete[assets].to_numpy(dtype=float)
    best = None
    for start in range(0, len(complete) - int(window) + 1):
        end = start + int(window)
        asset_total = np.prod(1 + asset_values[start:end], axis=0) - 1
        total = float(vector @ asset_total)
        if best is None or total < best[0]:
            best = (total, start, end, asset_total)
    total, start, end, asset_total = best
    scenario = scenario_analysis(
        aligned_weights.to_dict(),
        {asset: float(asset_total[index]) for index, asset in enumerate(assets)},
        portfolio_value,
    )
    return {
        **scenario,
        "window": int(window),
        "start": complete.index[start].isoformat(),
        "end": complete.index[end - 1].isoformat(),
        "assumptions": {
            **scenario.get("assumptions", {}),
            "window_weights": "fixed starting weights held buy-and-hold within the window; no rebalancing",
            "window_selection": "lowest weighted asset cumulative return over complete observations",
        },
    }


def _apply_max_weight(targets: pd.Series, max_weight: float) -> tuple[pd.Series, float]:
    if not math.isfinite(float(max_weight)) or not 0 < float(max_weight) <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    desired = targets.clip(lower=0.0)
    if float(desired.sum()) > 1 + 1e-9:
        raise ValueError("target weights cannot sum to more than 1.0")
    capped = desired.clip(upper=float(max_weight))
    excess = float(desired.sum() - capped.sum())
    for _ in range(len(capped) + 2):
        if excess <= 1e-12:
            break
        room = float(max_weight) - capped
        available = room > 1e-12
        if not available.any():
            break
        base = desired[available]
        if float(base.sum()) <= 1e-12:
            base = pd.Series(1.0, index=base.index)
        proposal = base / float(base.sum()) * excess
        addition = pd.Series(
            np.minimum(proposal.to_numpy(dtype=float), room[available].to_numpy(dtype=float)),
            index=base.index,
        )
        added = float(addition.sum())
        if added <= 1e-15:
            break
        capped[available] = capped[available] + addition
        excess -= added
    return capped, float(capped.sum())


def suggest_rebalance(
    current_weights: Mapping[str, float] | pd.Series,
    target_weights: Mapping[str, float] | pd.Series,
    *,
    fee_rate: float = 0.001,
    min_trade_fraction: float = 0.005,
    max_weight: float = 1.0,
    asset_returns: pd.DataFrame | None = None,
    portfolio_value: float = 100000.0,
) -> dict[str, Any]:
    """Evaluate a research rebalancing proposal with costs, turnover and risk constraints.

    Does not execute trades. Trades smaller than ``min_trade_fraction`` of portfolio value
    keep the current weight. Target weights are capped at ``max_weight`` (excess is
    redistributed to under-cap targets, or held as cash if all are capped).
    """
    for name, value in (("fee_rate", fee_rate), ("min_trade_fraction", min_trade_fraction)):
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    try:
        portfolio_value = float(portfolio_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("portfolio_value must be numeric") from exc
    if not math.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError("portfolio_value must be finite and positive")
    assets = sorted(
        {str(key) for key in current_weights} | {str(key) for key in target_weights}
    )
    current = _weights_series(current_weights, assets)
    target = _weights_series(target_weights, assets)
    target_sum = float(sum(float(value) for value in target_weights.values()))
    if target_sum > 1 + 1e-8:
        raise ValueError("target weights cannot sum to more than 1.0")
    capped, capped_total = _apply_max_weight(target, max_weight)
    proposed = current.copy()
    trades = []
    skipped = []
    turnover = 0.0
    for asset in assets:
        delta = float(capped[asset] - current[asset])
        if abs(delta) < float(min_trade_fraction):
            proposed[asset] = float(current[asset])
            action = "hold" if abs(delta) <= 1e-12 else "skipped_below_min_trade"
            if action != "hold":
                skipped.append(asset)
            effective_delta = 0.0
        else:
            proposed[asset] = float(capped[asset])
            action = "buy" if delta > 0 else "sell"
            effective_delta = delta
            turnover += abs(delta)
        trades.append({
            "asset": asset,
            "current_weight": float(current[asset]),
            "target_weight": float(target[asset]),
            "capped_target_weight": float(capped[asset]),
            "proposed_weight": float(proposed[asset]),
            "trade_weight": float(effective_delta),
            "trade_value": float(effective_delta * portfolio_value),
            "estimated_cost": float(abs(effective_delta * portfolio_value) * float(fee_rate)),
            "action": action,
        })
    estimated_cost = float(turnover * portfolio_value * float(fee_rate))
    target_concentration = _concentration(capped)
    current_concentration = _concentration(current)
    proposed_concentration = _concentration(proposed)
    risk_comparison = None
    if asset_returns is not None:
        try:
            before = risk_decomposition(asset_returns, current)
            after = risk_decomposition(asset_returns, proposed)
            risk_comparison = {
                "volatility_before": before["portfolio"]["annualized_volatility"],
                "volatility_after": after["portfolio"]["annualized_volatility"],
                "volatility_change": after["portfolio"]["annualized_volatility"]
                - before["portfolio"]["annualized_volatility"],
                "concentration_hhi_before": before["portfolio"]["concentration"]["concentration_hhi"],
                "concentration_hhi_after": after["portfolio"]["concentration"]["concentration_hhi"],
            }
        except ValueError as exc:
            risk_comparison = {"available": False, "reason": str(exc)}
    notes = [
        "Suggested allocation only; no trades are executed.",
        "Turnover is the sum of absolute risky weight changes; estimated cost = turnover * fee_rate * portfolio_value.",
        "Concentration is capped by redistributing excess target weight; if every asset is capped the remainder stays in cash.",
        "Trades below min_trade_fraction are skipped, which can leave weights away from targets.",
    ]
    if capped_total < float(target.sum()) - 1e-9:
        notes.append("Concentration cap reduced total risky exposure below the original target; the remainder is cash.")
    if skipped:
        notes.append(f"Skipped small trades: {', '.join(skipped)}")
    return {
        "assets": assets,
        "current_weights": {asset: float(current[asset]) for asset in assets},
        "target_weights": {asset: float(target[asset]) for asset in assets},
        "capped_target_weights": {asset: float(capped[asset]) for asset in assets},
        "proposed_weights": {asset: float(proposed[asset]) for asset in assets},
        "trades": trades,
        "turnover": float(turnover),
        "estimated_cost": estimated_cost,
        "estimated_cost_fraction": float(turnover * float(fee_rate)),
        "cash_weight_before": float(_cash_weight(current)),
        "cash_weight_target": float(max(0.0, 1 - float(target.sum()))),
        "cash_weight_proposed": float(_cash_weight(proposed)),
        "concentration": {
            "before": current_concentration,
            "target": target_concentration,
            "proposed": proposed_concentration,
        },
        "risk_comparison": risk_comparison,
        "notes": notes,
        "executed": False,
    }
