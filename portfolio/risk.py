"""Historical portfolio risk analytics; these are estimates, not forecasts."""

import math

import numpy as np
import pandas as pd


def _clean_returns(returns):
    values = pd.Series(returns, copy=True, dtype=float).dropna()
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("portfolio returns must be finite")
    if (values < -1).any():
        raise ValueError("portfolio returns cannot be below -100%")
    return values


def drawdown_series(returns):
    values = _clean_returns(returns)
    if values.empty:
        return pd.Series(dtype=float, index=values.index, name="drawdown")
    log_equity = np.log1p(values.to_numpy()).cumsum()
    peaks = np.maximum.accumulate(np.maximum(log_equity, 0.0))
    return pd.Series(np.expm1(log_equity - peaks), index=values.index, name="drawdown")


def risk_contributions(returns, weights):
    """Return marginal asset risk contributions and their shares of total risk."""
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("asset returns must be a non-empty DataFrame")
    try:
        numeric = returns.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("asset returns must be numeric") from exc
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("asset returns must be finite")
    if (numeric < -1).any().any():
        raise ValueError("asset returns cannot be below -100%")
    weights = pd.Series(weights, dtype=float).reindex(returns.columns)
    if weights.isna().any() or not np.isfinite(weights.to_numpy()).all():
        raise ValueError("weights must be finite and supplied for every return column")
    complete = numeric.dropna(how="any")
    if len(complete) < 2:
        raise ValueError("at least two complete observations are needed for risk contributions")
    covariance = complete.cov().to_numpy(dtype=float)
    if not np.isfinite(covariance).all():
        raise ValueError("estimated covariance contains non-finite values")
    w = weights.to_numpy()
    variance = float(w @ covariance @ w)
    if variance <= 1e-24:
        contributions = np.zeros(len(w))
        shares = np.full(len(w), np.nan)
    else:
        contributions = w * (covariance @ w) / math.sqrt(variance)
        shares = contributions / contributions.sum()
    return pd.DataFrame(
        {"risk_contribution": contributions, "risk_contribution_pct": shares},
        index=returns.columns,
    )


def analyze_portfolio(
    returns,
    weights=None,
    asset_returns=None,
    turnover=None,
    risk_free_rate=0.0,
    periods_per_year=252,
):
    """Summarize realized historical portfolio returns and optional exposures."""
    values = _clean_returns(returns)
    try:
        periods_per_year = float(periods_per_year)
        risk_free_rate = float(risk_free_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("risk_free_rate and periods_per_year must be numeric") from exc
    if periods_per_year <= 0 or not math.isfinite(periods_per_year):
        raise ValueError("periods_per_year must be finite and positive")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")

    if values.empty:
        annual_volatility = sharpe = sortino = annual_return = total_return = 0.0
        max_drawdown = current_drawdown = 0.0
    else:
        if np.max(np.abs(values.to_numpy())) > math.sqrt(np.finfo(float).max):
            raise ValueError("portfolio return moments exceed numeric range")
        log_wealth = float(np.log1p(values.to_numpy()).sum())
        if log_wealth > math.log(np.finfo(float).max):
            raise ValueError("cumulative portfolio return exceeds numeric range")
        daily_rf = risk_free_rate / periods_per_year
        excess = values - daily_rf
        std = values.std(ddof=1) if len(values) > 1 else 0.0
        annual_volatility = float(std * math.sqrt(periods_per_year))
        sharpe = (float(excess.mean() / std * math.sqrt(periods_per_year))
                  if std > 0 else 0.0)
        downside = np.minimum(excess.to_numpy(), 0.0)
        downside_deviation = float(np.sqrt(np.mean(downside**2)))
        sortino = (float(excess.mean() / downside_deviation * math.sqrt(periods_per_year))
                   if downside_deviation > 0 else 0.0)
        years = len(values) / periods_per_year
        if log_wealth == -math.inf:
            total_return = -1.0
            annual_return = -1.0
        elif not math.isfinite(log_wealth) or log_wealth > math.log(np.finfo(float).max):
            raise ValueError("cumulative portfolio return exceeds numeric range")
        else:
            total_return = math.expm1(log_wealth)
            annual_log_return = log_wealth / years if years > 0 else 0.0
            if annual_log_return > math.log(np.finfo(float).max):
                raise ValueError("annualized portfolio return exceeds numeric range")
            annual_return = math.expm1(annual_log_return) if years > 0 else 0.0
        drawdowns = drawdown_series(values)
        max_drawdown = float(drawdowns.min())
        current_drawdown = float(drawdowns.iloc[-1])

    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0.0
    result = {
        "annualized_volatility": annual_volatility,
        "max_drawdown": max_drawdown,
        "current_drawdown": current_drawdown,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "annual_return": float(annual_return),
        "total_return": float(total_return),
        "observations": int(len(values)),
    }

    if weights is not None:
        if isinstance(weights, pd.DataFrame):
            if weights.empty:
                raise ValueError("weight history cannot be empty")
            weight_history = weights.astype(float).copy()
            if not np.isfinite(weight_history.to_numpy()).all():
                raise ValueError("weights must be finite")
            risky_columns = [column for column in weight_history.columns if column != "cash"]
            if "cash" not in weight_history:
                weight_history["cash"] = (1 - weight_history[risky_columns].sum(axis=1)).clip(lower=0)
            weight_series = weight_history.iloc[-1]
            avg_invested = float(weight_history[risky_columns].sum(axis=1).mean())
            avg_cash = float(weight_history["cash"].mean())
            result["average_invested_exposure"] = avg_invested
            result["average_cash_exposure"] = avg_cash
        else:
            weight_series = pd.Series(weights, dtype=float)
        if not np.isfinite(weight_series.to_numpy()).all():
            raise ValueError("weights must be finite")
        risky = weight_series[weight_series.index != "cash"]
        result.update({
            "weight_breakdown": weight_series.to_dict(),
            "invested_exposure": float(risky.sum()),
            "cash_exposure": float(weight_series.get("cash", max(0.0, 1.0 - risky.sum()))),
            "gross_exposure": float(risky.abs().sum()),
            "net_exposure": float(risky.sum()),
            "concentration_hhi": float((risky**2).sum()),
            "effective_number_of_assets": (
                float(1 / (risky**2).sum()) if (risky**2).sum() > 0 else 0.0
            ),
            "largest_weight": float(risky.max()) if len(risky) else 0.0,
        })
        if asset_returns is not None:
            result["risk_contributions"] = risk_contributions(asset_returns, risky)
            result["correlation"] = asset_returns.astype(float).dropna(how="any").corr()
    if turnover is not None:
        traded = pd.Series(turnover, dtype=float).dropna()
        if not np.isfinite(traded.to_numpy()).all() or (traded < 0).any():
            raise ValueError("turnover must be finite and nonnegative")
        years = len(values) / periods_per_year
        result["total_turnover"] = float(traded.sum())
        result["turnover_per_year"] = float(traded.sum() / years) if years > 0 else 0.0
    for key, value in result.items():
        if isinstance(value, (float, int, np.floating, np.integer)) and not math.isfinite(float(value)):
            raise ValueError(f"{key} could not be calculated as a finite value")
    return result
