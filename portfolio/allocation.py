"""Long-only portfolio allocation methods using trailing return observations."""

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class AllocationError(ValueError):
    """Raised when an allocation cannot be estimated within its constraints."""


def _bounds(columns, min_weight, max_weight, cash_reserve):
    def values(value, default):
        if isinstance(value, Mapping):
            return np.array([float(value.get(name, default)) for name in columns])
        return np.full(len(columns), float(value))

    lower = values(min_weight, 0.0)
    upper = values(max_weight, 1.0)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise AllocationError("weight bounds must be finite")
    if (lower < 0).any() or (upper > 1).any() or (lower > upper).any():
        raise AllocationError("long-only weight bounds must satisfy 0 <= min <= max <= 1")
    try:
        cash_reserve = float(cash_reserve)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AllocationError("cash_reserve must be numeric and between 0 and 1") from exc
    if not math.isfinite(cash_reserve) or not 0 <= cash_reserve <= 1:
        raise AllocationError("cash_reserve must be between 0 and 1")
    budget = min(1.0 - cash_reserve, float(upper.sum()))
    if lower.sum() > budget + 1e-10:
        raise AllocationError("minimum weight bounds exceed the investable portfolio budget")
    return lower, upper, budget


def _bounded_simplex(values, lower, upper, budget):
    """Project nonnegative proportions onto a bounded simplex by water filling."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise AllocationError("allocation scores must be finite and nonnegative")
    if values.sum() <= 0:
        values = np.ones_like(values)
    values = values / values.sum()

    def projected(scale):
        return np.clip(values * scale, lower, upper)

    lo, hi = 0.0, 1.0
    while projected(hi).sum() < budget - 1e-12 and hi < 1e16:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if projected(mid).sum() < budget:
            lo = mid
        else:
            hi = mid
    weights = projected((lo + hi) / 2)
    residual = budget - weights.sum()
    if abs(residual) > 1e-9:
        for i in range(len(weights)):
            room = upper[i] - weights[i] if residual > 0 else weights[i] - lower[i]
            change = math.copysign(min(abs(residual), room), residual)
            weights[i] += change
            residual -= change
            if abs(residual) <= 1e-10:
                break
    if abs(weights.sum() - budget) > 1e-8:
        raise AllocationError("weight bounds could not be normalized to the investable budget")
    return weights


def _prepared_returns(returns, min_observations):
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise AllocationError("returns must be a non-empty DataFrame")
    if returns.columns.has_duplicates:
        raise AllocationError("asset names must be unique")
    if len(returns.columns) == 0:
        raise AllocationError("at least one asset is required")
    numeric = returns.apply(pd.to_numeric, errors="coerce")
    invalid = returns.notna() & numeric.isna()
    if invalid.any().any():
        raise AllocationError("returns contain non-numeric observations")
    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise AllocationError("returns cannot contain infinite values")
    complete = numeric.dropna(how="any")
    if len(complete) < min_observations:
        raise AllocationError(
            f"need at least {min_observations} complete return observations; got {len(complete)}"
        )
    return complete.astype(float)


def _regularized_covariance(returns, ridge):
    if not math.isfinite(float(ridge)) or ridge < 0:
        raise AllocationError("covariance ridge must be finite and nonnegative")
    covariance = returns.cov().to_numpy(dtype=float)
    covariance = (covariance + covariance.T) / 2
    if not np.isfinite(covariance).all():
        raise AllocationError("estimated covariance contains non-finite values")
    scale = max(float(np.trace(covariance) / len(covariance)), 1e-12)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues.min() < -1e-8 * scale:
        raise AllocationError("estimated covariance is not positive semidefinite")
    # A small diagonal floor stabilizes singular/near-singular estimates without
    # hiding a materially invalid covariance matrix.
    return covariance + np.eye(len(covariance)) * max(ridge * scale, 1e-12)


def allocate_weights(
    returns,
    method="equal_weight",
    min_weight=0.0,
    max_weight=1.0,
    risk_free_rate=0.0,
    min_observations=20,
    covariance_ridge=1e-8,
    cash_reserve=0.0,
):
    """Estimate long-only target weights from a trailing history of asset returns.

    The returned weights are risky-asset weights. Any residual to 100% is cash,
    which can occur when the sum of the configured maximum weights is below one.
    """
    try:
        min_observations = int(min_observations)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AllocationError("min_observations must be an integer") from exc
    if min_observations < 2:
        raise AllocationError("min_observations must be at least 2")
    if not math.isfinite(float(risk_free_rate)):
        raise AllocationError("risk_free_rate must be finite")

    history = _prepared_returns(returns, min_observations)
    columns = list(history.columns)
    lower, upper, budget = _bounds(columns, min_weight, max_weight, cash_reserve)
    method = str(method).strip().lower().replace("-", "_").replace(" ", "_")

    known_methods = {
        "equal", "equal_weight", "equal_weighted", "inverse_volatility", "inverse_vol", "inv_vol",
        "minimum_variance", "min_variance", "minvar", "maximum_sharpe", "max_sharpe",
        "risk_parity", "equal_risk",
    }
    if method not in known_methods:
        raise AllocationError(
            "unknown allocation method; choose equal_weight, inverse_volatility, "
            "minimum_variance, maximum_sharpe, or risk_parity"
        )
    if budget <= 1e-12:
        return pd.Series(0.0, index=columns, name="weight")

    if method in {"equal", "equal_weight", "equal_weighted"}:
        raw = np.ones(len(columns))
        weights = _bounded_simplex(raw, lower, upper, budget)
    elif method in {"inverse_volatility", "inverse_vol", "inv_vol"}:
        volatility = history.std(ddof=1).to_numpy(dtype=float)
        if (volatility <= 1e-12).any():
            raise AllocationError("inverse-volatility allocation is undefined for zero-volatility assets")
        raw = 1.0 / volatility
        weights = _bounded_simplex(raw, lower, upper, budget)
    elif method in {"minimum_variance", "min_variance", "minvar"}:
        if (history.std(ddof=1) <= 1e-12).any():
            raise AllocationError("minimum-variance optimization cannot distinguish a zero-volatility asset from cash")
        covariance = _regularized_covariance(history, covariance_ridge)
        weights = _optimize_quadratic(covariance, lower, upper, budget)
    elif method in {"maximum_sharpe", "max_sharpe"}:
        volatility = history.std(ddof=1).to_numpy(dtype=float)
        mean_excess = history.mean().to_numpy(dtype=float) - float(risk_free_rate) / 252
        if (volatility <= 1e-12).any() and (mean_excess[volatility <= 1e-12] > 0).any():
            raise AllocationError(
                "maximum-Sharpe allocation is undefined for a zero-volatility asset "
                "with positive estimated excess return"
            )
        covariance = _regularized_covariance(history, covariance_ridge)
        if not np.isfinite(mean_excess).all() or mean_excess.max() <= 0:
            raise AllocationError(
                "maximum-Sharpe allocation requires at least one asset with positive "
                "estimated return above the configured cash rate"
            )
        weights = _optimize_sharpe(covariance, mean_excess, lower, upper, budget)
    elif method in {"risk_parity", "equal_risk"}:
        if (history.std(ddof=1) <= 1e-12).any():
            raise AllocationError("risk parity is undefined for zero-volatility assets")
        covariance = _regularized_covariance(history, covariance_ridge)
        weights = _optimize_risk_parity(covariance, lower, upper, budget)
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise AllocationError("optimizer returned non-finite weights")
    if (weights < lower - 1e-8).any() or (weights > upper + 1e-8).any():
        raise AllocationError("optimizer returned weights outside configured bounds")
    if (weights < 0).any() or weights.sum() > 1 + 1e-8:
        raise AllocationError("optimizer returned invalid long-only weights")
    return pd.Series(weights, index=columns, name="weight")


def _optimize_quadratic(covariance, lower, upper, budget):
    initial = _bounded_simplex(np.ones(len(lower)), lower, upper, budget)
    result = minimize(
        lambda w: float(w @ covariance @ w),
        initial,
        jac=lambda w: 2 * covariance @ w,
        method="SLSQP",
        bounds=list(zip(lower, upper)),
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - budget),
                     "jac": lambda w: np.ones_like(w)},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise AllocationError(f"minimum-variance optimization failed: {result.message}")
    return _bounded_simplex(np.maximum(result.x, 0.0), lower, upper, budget)


def _optimize_sharpe(covariance, mean_excess, lower, upper, budget):
    starts = [
        _bounded_simplex(np.maximum(mean_excess, 0), lower, upper, budget),
        _bounded_simplex(np.ones(len(lower)), lower, upper, budget),
        _bounded_simplex(1.0 / np.sqrt(np.maximum(np.diag(covariance), 1e-24)),
                         lower, upper, budget),
    ]

    def objective(weights):
        variance = float(weights @ covariance @ weights)
        if variance <= 1e-24:
            return 1e12
        return -float(mean_excess @ weights) / math.sqrt(variance)

    def gradient(weights):
        variance = max(float(weights @ covariance @ weights), 1e-24)
        mean = float(mean_excess @ weights)
        return -mean_excess / math.sqrt(variance) + mean * (covariance @ weights) / variance**1.5

    results = [
        minimize(
            objective,
            initial,
            jac=gradient,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints={"type": "eq", "fun": lambda w: float(w.sum() - budget),
                         "jac": lambda w: np.ones_like(w)},
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        for initial in starts
    ]
    successful = [result for result in results if result.success and np.isfinite(result.fun)]
    if not successful:
        reasons = "; ".join(str(result.message) for result in results)
        raise AllocationError(f"maximum-Sharpe optimization failed: {reasons}")
    best = min(successful, key=lambda result: objective(result.x))
    return _bounded_simplex(np.maximum(best.x, 0.0), lower, upper, budget)


def _optimize_risk_parity(covariance, lower, upper, budget):
    volatility = np.sqrt(np.maximum(np.diag(covariance), 1e-24))
    starts = [
        _bounded_simplex(1.0 / volatility, lower, upper, budget),
        _bounded_simplex(np.ones(len(lower)), lower, upper, budget),
    ]
    n_assets = len(lower)

    def objective(weights):
        variance = float(weights @ covariance @ weights)
        if variance <= 1e-24:
            return 1e12
        contributions = weights * (covariance @ weights) / variance
        return float(np.sum((contributions - 1.0 / n_assets) ** 2))

    results = [
        minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints={"type": "eq", "fun": lambda w: float(w.sum() - budget),
                         "jac": lambda w: np.ones_like(w)},
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        for initial in starts
    ]
    successful = [result for result in results if result.success and np.isfinite(result.fun)]
    if not successful:
        reasons = "; ".join(str(result.message) for result in results)
        raise AllocationError(f"risk-parity optimization failed: {reasons}")
    best = min(successful, key=lambda result: objective(result.x))
    weights = _bounded_simplex(np.maximum(best.x, 0.0), lower, upper, budget)
    contributions = weights * (covariance @ weights)
    if (contributions < -1e-10).any() or contributions.sum() <= 1e-20:
        raise AllocationError(
            "risk-parity contributions are not all positive under the estimated covariance"
        )
    return weights
