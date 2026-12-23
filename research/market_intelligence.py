"""Market intelligence: regime labels, volatility analysis and aligned cross-asset context.

These are descriptive historical analytics. Regime labels and volatility estimates do not
predict future market behaviour with certainty.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from data.validate import data_quality_report
from strategies.indicators import adx, vol_rank

PERIODS_PER_YEAR = 252


def _validate_prices(prices: pd.DataFrame, name: str = "asset") -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty or "close" not in prices:
        raise ValueError(f"{name}: prices must be a non-empty DataFrame with a close column")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates \
            or not prices.index.is_monotonic_increasing:
        raise ValueError(f"{name}: prices must use a sorted unique DatetimeIndex")
    close = pd.to_numeric(prices["close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        raise ValueError(f"{name}: close prices must be finite and positive")
    return prices


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def classify_market_regimes(
    prices: pd.DataFrame,
    *,
    adx_trend: float = 25.0,
    adx_range: float = 20.0,
    vol_cap: float = 0.8,
    vol_window: int = 20,
    vol_lookback: int = 252,
) -> pd.DataFrame:
    """Label each day's market condition using existing indicators and regime rules.

    Columns include the existing TREND/RANGE/CRISIS/NEUTRAL/WARMUP regime label,
    trend direction, volatility regime (high/normal/low), trend strength and a
    ``potential_transition`` flag when a label changes from the previous observation.
    """
    prices = _validate_prices(prices)
    for name, value in (("adx_trend", adx_trend), ("adx_range", adx_range), ("vol_cap", vol_cap)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if float(adx_range) > float(adx_trend):
        raise ValueError("adx_range cannot exceed adx_trend")
    if not 0 < float(vol_cap) <= 1:
        raise ValueError("vol_cap must be in (0, 1]")
    if isinstance(vol_window, bool) or int(vol_window) < 2 or int(vol_window) != vol_window:
        raise ValueError("vol_window must be an integer >= 2")
    if isinstance(vol_lookback, bool) or int(vol_lookback) < 5 or int(vol_lookback) != vol_lookback:
        raise ValueError("vol_lookback must be an integer >= 5")
    out = prices.copy()
    out["adx"] = adx(out)
    out["vol_rank"] = vol_rank(out["close"])
    regime = pd.Series("NEUTRAL", index=out.index, dtype=object)
    regime[out["adx"] >= float(adx_trend)] = "TREND"
    regime[out["adx"] <= float(adx_range)] = "RANGE"
    regime[out["vol_rank"] >= float(vol_cap)] = "CRISIS"
    regime[out["adx"].isna() | out["vol_rank"].isna()] = "WARMUP"
    out["regime"] = regime

    returns = out["close"].pct_change(fill_method=None)
    rolling_vol = returns.rolling(int(vol_window)).std(ddof=1) * math.sqrt(PERIODS_PER_YEAR)
    out["rolling_volatility"] = rolling_vol
    vol_percentile = rolling_vol.rolling(int(vol_lookback), min_periods=max(5, int(vol_window))).rank(pct=True)
    out["volatility_percentile"] = vol_percentile
    vol_regime = pd.Series("unknown", index=out.index, dtype=object)
    vol_regime[vol_percentile >= 0.8] = "high"
    vol_regime[vol_percentile <= 0.2] = "low"
    vol_regime[(vol_percentile > 0.2) & (vol_percentile < 0.8)] = "normal"
    out["volatility_regime"] = vol_regime

    sma_200 = out["close"].rolling(200).mean()
    trend_direction = pd.Series("unknown", index=out.index, dtype=object)
    trend_direction[out["close"] > sma_200] = "up"
    trend_direction[out["close"] < sma_200] = "down"
    out["trend_direction"] = trend_direction
    out["trend_condition"] = np.where(
        out["regime"] == "TREND", "trending",
        np.where(out["regime"] == "RANGE", "range_bound",
                 np.where(out["regime"] == "CRISIS", "high_volatility", "transitional")),
    )
    regime_changed = out["regime"] != out["regime"].shift(1)
    vol_changed = out["volatility_regime"] != out["volatility_regime"].shift(1)
    out["regime_changed"] = regime_changed.fillna(False)
    out["potential_transition"] = (regime_changed | vol_changed).fillna(False)
    return out


def regime_summary(regimes: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(regimes, pd.DataFrame) or "regime" not in regimes:
        raise ValueError("regimes must be the output of classify_market_regimes")
    if regimes.empty:
        raise ValueError("regimes cannot be empty")
    counts = regimes["regime"].value_counts().to_dict()
    transitions = int(regimes["regime_changed"].sum()) if "regime_changed" in regimes else 0
    transition_dates = regimes.index[regimes["regime_changed"]].tolist() if "regime_changed" in regimes else []
    return {
        "observations": int(len(regimes)),
        "current_regime": str(regimes["regime"].iloc[-1]),
        "current_volatility_regime": (
            str(regimes["volatility_regime"].iloc[-1]) if "volatility_regime" in regimes else None
        ),
        "current_trend_direction": (
            str(regimes["trend_direction"].iloc[-1]) if "trend_direction" in regimes else None
        ),
        "regime_counts": {str(key): int(value) for key, value in counts.items()},
        "regime_transitions": transitions,
        "last_transition_dates": [pd.Timestamp(date).isoformat() for date in transition_dates[-10:]],
        "adx_latest": _safe_float(regimes["adx"].iloc[-1]) if "adx" in regimes else None,
        "volatility_percentile_latest": (
            _safe_float(regimes["volatility_percentile"].iloc[-1])
            if "volatility_percentile" in regimes else None
        ),
        "note": "Regime labels describe past observations; they do not forecast regime changes.",
    }


# ---------------------------------------------------------------- volatility


def realized_volatility(returns, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    series = pd.Series(returns, dtype=float).dropna()
    if len(series) < 2:
        raise ValueError("realised volatility requires at least two observations")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("returns must be finite")
    if not math.isfinite(float(periods_per_year)) or float(periods_per_year) <= 0:
        raise ValueError("periods_per_year must be finite and positive")
    return float(series.std(ddof=1) * math.sqrt(float(periods_per_year)))


def rolling_volatility(returns, window: int = 20, periods_per_year: int = PERIODS_PER_YEAR):
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    if isinstance(returns, pd.DataFrame):
        return returns.astype(float).rolling(int(window)).std(ddof=1) * math.sqrt(float(periods_per_year))
    series = pd.Series(returns, dtype=float)
    if not np.isfinite(series.dropna().to_numpy()).all():
        raise ValueError("returns must be finite")
    return series.rolling(int(window)).std(ddof=1) * math.sqrt(float(periods_per_year))


def volatility_regime(
    returns,
    *,
    window: int = 20,
    lookback: int = 252,
    high: float = 0.8,
    low: float = 0.2,
) -> pd.DataFrame:
    series = pd.Series(returns, dtype=float)
    if not np.isfinite(series.dropna().to_numpy()).all():
        raise ValueError("returns must be finite")
    if not 0 < float(low) < float(high) <= 1:
        raise ValueError("require 0 < low < high <= 1")
    volatility = rolling_volatility(series, window=window)
    percentile = volatility.rolling(
        int(lookback), min_periods=min(int(lookback), max(5, int(window)))
    ).rank(pct=True)
    labels = pd.Series("unknown", index=series.index, dtype=object)
    labels[percentile >= float(high)] = "high"
    labels[percentile <= float(low)] = "low"
    labels[(percentile > float(low)) & (percentile < float(high))] = "normal"
    return pd.DataFrame({
        "volatility": volatility,
        "volatility_percentile": percentile,
        "volatility_regime": labels,
    })


def volatility_clustering(returns, lags=(1, 5, 10)) -> dict[str, Any]:
    series = pd.Series(returns, dtype=float).dropna()
    if len(series) < 10:
        raise ValueError("volatility clustering requires at least ten observations")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("returns must be finite")
    squared = series ** 2
    output = {}
    for lag in lags:
        if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError("lags must be positive integers")
        if lag >= len(series) - 1:
            continue
        output[str(int(lag))] = {
            "return_autocorrelation": _safe_float(series.autocorr(lag=lag)),
            "squared_return_autocorrelation": _safe_float(squared.autocorr(lag=lag)),
        }
    return {
        "lags": output,
        "note": "Positive squared-return autocorrelation is consistent with volatility clustering.",
    }


def forecast_volatility_ewma(returns, decay: float = 0.94, periods_per_year: int = PERIODS_PER_YEAR) -> dict[str, float]:
    """Deterministic EWMA volatility estimate (RiskMetrics-style), not a guarantee."""
    series = pd.Series(returns, dtype=float).dropna()
    if len(series) < 2:
        raise ValueError("EWMA volatility requires at least two observations")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("returns must be finite")
    if not 0 < float(decay) < 1:
        raise ValueError("decay must be strictly between zero and one")
    values = series.to_numpy(dtype=float)
    variance = float(values[0] ** 2)
    for value in values[1:]:
        variance = float(decay) * variance + (1 - float(decay)) * value ** 2
    daily = math.sqrt(max(variance, 0.0))
    return {
        "daily_volatility": float(daily),
        "annualized_volatility": float(daily * math.sqrt(float(periods_per_year))),
        "decay": float(decay),
        "observations": int(len(values)),
    }


# ---------------------------------------------------------------- cross-asset


def align_returns(prices_by_asset: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute simple returns and align on common complete dates."""
    if not isinstance(prices_by_asset, Mapping) or len(prices_by_asset) == 0:
        raise ValueError("prices_by_asset must be a non-empty mapping")
    series = {}
    for raw_name, prices in prices_by_asset.items():
        name = str(raw_name).strip().upper()
        if not name or name in series:
            raise ValueError(f"duplicate or empty asset name: {raw_name!r}")
        prices = _validate_prices(prices, name)
        series[name] = prices["close"].astype(float).pct_change(fill_method=None)
    aligned = pd.concat(series, axis=1, join="inner").dropna(how="any").sort_index()
    if aligned.empty:
        raise ValueError("assets have no common complete return observations")
    return aligned


def correlation_matrix(prices_by_asset: Mapping[str, pd.DataFrame], min_observations: int = 3) -> pd.DataFrame:
    aligned = align_returns(prices_by_asset)
    if len(aligned) < int(min_observations):
        raise ValueError(f"need at least {min_observations} aligned observations for correlation")
    return aligned.corr()


def rolling_correlation(prices_by_asset: Mapping[str, pd.DataFrame], window: int = 60) -> pd.DataFrame:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 3:
        raise ValueError("window must be an integer >= 3")
    aligned = align_returns(prices_by_asset)
    columns = list(aligned.columns)
    if len(columns) < 2:
        raise ValueError("rolling correlation requires at least two assets")
    result = {}
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            result[f"{first}-{second}"] = aligned[first].rolling(int(window)).corr(aligned[second])
    return pd.DataFrame(result)


def beta_to_benchmark(asset_returns, benchmark_returns) -> float:
    asset = pd.Series(asset_returns, dtype=float)
    benchmark = pd.Series(benchmark_returns, dtype=float)
    aligned = pd.concat([asset, benchmark], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        raise ValueError("beta requires at least two aligned observations")
    variance = float(aligned.iloc[:, 1].var(ddof=1))
    if variance <= 1e-24:
        raise ValueError("benchmark variance is zero")
    covariance = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]))
    return float(covariance / variance)


def relative_performance(prices_by_asset: Mapping[str, pd.DataFrame], benchmark: str, window: int = 252) -> dict[str, Any]:
    benchmark_key = str(benchmark).strip().upper()
    if benchmark_key not in {str(key).upper() for key in prices_by_asset}:
        raise ValueError(f"benchmark {benchmark_key!r} is not in the supplied prices")
    lookup = {str(key).upper(): prices for key, prices in prices_by_asset.items()}
    returns = align_returns({key: lookup[key] for key in lookup})
    if benchmark_key not in returns:
        raise ValueError(f"benchmark {benchmark_key!r} has no aligned returns")
    subset = returns.tail(int(window))
    if len(subset) < 2:
        raise ValueError("not enough aligned observations for relative performance")
    summary = {}
    for asset in subset.columns:
        if asset == benchmark_key:
            continue
        asset_total = float((1 + subset[asset]).prod() - 1)
        benchmark_total = float((1 + subset[benchmark_key]).prod() - 1)
        summary[asset] = {
            "asset_return": asset_total,
            "benchmark_return": benchmark_total,
            "relative_return": asset_total - benchmark_total,
            "correlation": float(subset[asset].corr(subset[benchmark_key])),
            "beta": beta_to_benchmark(subset[asset], subset[benchmark_key]),
            "observations": int(len(subset)),
        }
    return {
        "benchmark": benchmark_key,
        "window": int(len(subset)),
        "assets": summary,
    }


# ---------------------------------------------------------------- structured summary


def market_condition_summary(
    prices_by_asset: Mapping[str, pd.DataFrame],
    asset: str,
    *,
    benchmark: str | None = None,
    forecast_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Structured historical market-condition report for one asset."""
    lookup = {str(key).strip().upper(): value for key, value in prices_by_asset.items()}
    key = str(asset).strip().upper()
    if key not in lookup:
        raise ValueError(f"asset {key!r} not found in prices_by_asset")
    prices = _validate_prices(lookup[key], key)
    quality = data_quality_report(prices, ticker=key)
    regimes = classify_market_regimes(prices)
    latest = regimes.iloc[-1]
    close = prices["close"].astype(float)
    r = close.pct_change(fill_method=None).dropna()
    recent_returns = {}
    for days in (5, 20, 60, 252):
        if len(close) > days:
            recent_returns[f"{days}d"] = float(close.iloc[-1] / close.iloc[-1 - days] - 1)
    volatility = {}
    if len(r) >= 2:
        volatility["annualized_realized"] = realized_volatility(r)
    if len(r) >= 20:
        vol20 = float(r.tail(20).std(ddof=1) * math.sqrt(PERIODS_PER_YEAR))
        volatility["rolling_20d_annualized"] = vol20
        volatility["percentile_latest"] = _safe_float(latest.get("volatility_percentile"))
        volatility["regime"] = str(latest.get("volatility_regime"))
        volatility["clustering"] = volatility_clustering(r)
        volatility["ewma"] = forecast_volatility_ewma(r)
    summary: dict[str, Any] = {
        "asset": key,
        "as_of": prices.index[-1].isoformat(),
        "data_status": {
            "observations": int(len(prices)),
            "start": prices.index[0].isoformat(),
            "end": prices.index[-1].isoformat(),
            "quality_warnings": list(quality.get("warnings") or []),
            "stale": bool(quality.get("stale", False)),
        },
        "recent_returns": recent_returns,
        "trend": {
            "regime": str(latest["regime"]),
            "trend_condition": str(latest["trend_condition"]),
            "trend_direction": str(latest["trend_direction"]),
            "adx_latest": _safe_float(latest["adx"]),
            "distance_from_50d_mean": _safe_float(
                close.iloc[-1] / close.rolling(50).mean().iloc[-1] - 1
                if len(close) >= 50 and not np.isnan(close.rolling(50).mean().iloc[-1]) else None
            ),
            "distance_from_200d_mean": _safe_float(
                close.iloc[-1] / close.rolling(200).mean().iloc[-1] - 1
                if len(close) >= 200 and not np.isnan(close.rolling(200).mean().iloc[-1]) else None
            ),
        },
        "volatility": volatility,
        "regime": regime_summary(regimes),
        "correlation_context": {},
        "benchmark_comparison": None,
        "forecast_summary": forecast_summary,
        "warnings": list(quality.get("warnings") or []),
        "disclaimer": "Analytical historical summary only; it is not a guarantee or trading recommendation.",
    }
    if len(lookup) > 1:
        try:
            aligned = align_returns(lookup)
            if key in aligned and len(aligned) >= 5:
                correlations = aligned.corr()[key].drop(key)
                summary["correlation_context"] = {
                    "aligned_observations": int(len(aligned)),
                    "correlations": {str(name): _safe_float(value) for name, value in correlations.items()},
                    "average_correlation": _safe_float(correlations.mean()) if len(correlations) else None,
                }
        except ValueError as exc:
            summary["warnings"].append(f"cross-asset correlation unavailable: {exc}")
    benchmark_key = str(benchmark).strip().upper() if benchmark else None
    if benchmark_key and benchmark_key != key and benchmark_key in lookup:
        try:
            performance = relative_performance(lookup, benchmark_key)
            summary["benchmark_comparison"] = performance["assets"].get(key)
        except ValueError as exc:
            summary["warnings"].append(f"benchmark comparison unavailable: {exc}")
    return summary
