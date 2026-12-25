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


def _group_constraints(columns, asset_groups, group_limits, lower, upper, budget):
    if asset_groups is None and group_limits is None:
        return None, None, budget
    if not isinstance(asset_groups, Mapping) or not isinstance(group_limits, Mapping):
        raise AllocationError("asset_groups and group_limits must both be mappings")
    unknown_assets = set(asset_groups).difference(columns)
    if unknown_assets:
        raise AllocationError(
            f"asset_groups contains unknown assets: {', '.join(sorted(map(str, unknown_assets)))}"
        )
    missing_assets = set(columns).difference(asset_groups)
    if missing_assets:
        raise AllocationError(
            f"asset_groups missing assets: {', '.join(sorted(map(str, missing_assets)))}"
        )
    labels = []
    for asset in columns:
        label = asset_groups[asset]
        if not isinstance(label, str) or not label.strip():
            raise AllocationError(f"asset group for {asset!r} must be a non-empty string")
        labels.append(label.strip())

    normalized_limits = {}
    for group, value in group_limits.items():
        if not isinstance(group, str) or not group.strip():
            raise AllocationError("group_limits must contain non-empty string group names")
        key = group.strip()
        if key in normalized_limits:
            raise AllocationError(f"duplicate normalized group limit: {key!r}")
        normalized_limits[key] = value
    groups = sorted(normalized_limits)
    if not groups or any(not group for group in groups):
        raise AllocationError("group_limits must contain non-empty group names")
    unknown_groups = set(groups).difference(labels)
    if unknown_groups:
        raise AllocationError(
            f"group_limits contains unknown groups: {', '.join(sorted(unknown_groups))}"
        )
    try:
        if any(isinstance(value, (bool, np.bool_)) for value in normalized_limits.values()):
            raise AllocationError("group exposure limits must be numeric, not boolean")
        caps = np.asarray([float(normalized_limits[group]) for group in groups], dtype=float)
    except AllocationError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise AllocationError("group exposure limits must be numeric") from exc
    if not np.isfinite(caps).all() or (caps < 0).any() or (caps > 1).any():
        raise AllocationError("group exposure limits must be finite and between zero and one")
    matrix = np.asarray([[label == group for label in labels] for group in groups], dtype=float)
    minimum_exposure = matrix @ lower
    if (minimum_exposure > caps + 1e-10).any():
        raise AllocationError("minimum position weights exceed a group exposure limit")

    capacity = math.fsum(
        min(float(upper[np.asarray(labels) == group].sum()), float(cap))
        for group, cap in zip(groups, caps)
    )
    limited = set(groups)
    capacity += math.fsum(
        float(upper[i]) for i, label in enumerate(labels) if label not in limited
    )
    if capacity < float(lower.sum()) - 1e-10:
        raise AllocationError("group exposure limits cannot satisfy minimum position weights")
    return matrix, caps, min(budget, capacity)


def _constraints(budget, group_matrix=None, group_caps=None):
    result = [
        {
            "type": "eq",
            "fun": lambda weights: float(weights.sum() - budget),
            "jac": lambda weights: np.ones_like(weights),
        }
    ]
    if group_matrix is not None:
        result.append({
            "type": "ineq",
            "fun": lambda weights: group_caps - group_matrix @ weights,
            "jac": lambda weights: -group_matrix,
        })
    return result


def _project_allocation(values, lower, upper, budget, group_matrix, group_caps):
    """Project a desired allocation onto the bounded, group-constrained simplex."""
    initial = _bounded_simplex(np.maximum(values, 0.0), lower, upper, budget)
    result = minimize(
        lambda weights: float(np.sum((weights - initial) ** 2)),
        initial,
        jac=lambda weights: 2 * (weights - initial),
        method="SLSQP",
        bounds=list(zip(lower, upper)),
        constraints=_constraints(budget, group_matrix, group_caps),
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise AllocationError(f"group-constrained allocation failed: {result.message}")
    weights = np.asarray(result.x, dtype=float)
    if (
        not np.isfinite(weights).all()
        or (weights < lower - 1e-8).any()
        or (weights > upper + 1e-8).any()
        or abs(float(weights.sum()) - budget) > 1e-8
        or (group_matrix @ weights > group_caps + 1e-8).any()
    ):
        raise AllocationError("group-constrained optimizer returned infeasible weights")
    return weights


def _normalized_risk_budgets(columns, risk_budgets):
    if not isinstance(risk_budgets, Mapping):
        raise AllocationError("risk_budgets must map every asset to a nonnegative budget")
    missing = set(columns).difference(risk_budgets)
    unknown = set(risk_budgets).difference(columns)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing assets: {', '.join(sorted(map(str, missing)))}")
        if unknown:
            details.append(f"unknown assets: {', '.join(sorted(map(str, unknown)))}")
        raise AllocationError("risk_budgets " + "; ".join(details))
    values = []
    for asset in columns:
        value = risk_budgets[asset]
        if isinstance(value, (bool, np.bool_)):
            raise AllocationError(f"risk budget for {asset!r} must be numeric, not boolean")
        try:
            values.append(float(value))
        except (TypeError, ValueError, OverflowError) as exc:
            raise AllocationError(f"risk budget for {asset!r} must be numeric") from exc
    budgets = np.asarray(values, dtype=float)
    if not np.isfinite(budgets).all() or (budgets < 0).any() or budgets.sum() <= 0:
        raise AllocationError("risk budgets must be finite, nonnegative, and sum to a positive value")
    return budgets / budgets.sum()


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
    asset_groups=None,
    group_limits=None,
    risk_budgets=None,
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
    group_matrix, group_caps, budget = _group_constraints(
        columns, asset_groups, group_limits, lower, upper, budget
    )
    method = str(method).strip().lower().replace("-", "_").replace(" ", "_")

    known_methods = {
        "equal", "equal_weight", "equal_weighted", "inverse_volatility", "inverse_vol", "inv_vol",
        "minimum_variance", "min_variance", "minvar", "maximum_sharpe", "max_sharpe",
        "risk_parity", "equal_risk", "momentum", "cross_sectional_momentum",
        "relative_momentum", "risk_budget", "risk_budgeting",
    }
    if method not in known_methods:
        raise AllocationError(
            "unknown allocation method; choose equal_weight, inverse_volatility, "
            "minimum_variance, maximum_sharpe, risk_parity, risk_budget, or momentum"
        )
    if method in {"risk_budget", "risk_budgeting"}:
        target_risk_budgets = _normalized_risk_budgets(columns, risk_budgets)
    else:
        if risk_budgets is not None:
            raise AllocationError("risk_budgets can only be used with the risk_budget method")
        target_risk_budgets = None
    if budget <= 1e-12:
        return pd.Series(0.0, index=columns, name="weight")

    if method in {"equal", "equal_weight", "equal_weighted"}:
        raw = np.ones(len(columns))
        weights = (
            _project_allocation(raw, lower, upper, budget, group_matrix, group_caps)
            if group_matrix is not None else _bounded_simplex(raw, lower, upper, budget)
        )
    elif method in {"inverse_volatility", "inverse_vol", "inv_vol"}:
        volatility = history.std(ddof=1).to_numpy(dtype=float)
        if (volatility <= 1e-12).any():
            raise AllocationError("inverse-volatility allocation is undefined for zero-volatility assets")
        raw = 1.0 / volatility
        weights = (
            _project_allocation(raw, lower, upper, budget, group_matrix, group_caps)
            if group_matrix is not None else _bounded_simplex(raw, lower, upper, budget)
        )
    elif method in {"momentum", "cross_sectional_momentum", "relative_momentum"}:
        log_returns = np.log1p(history.to_numpy(dtype=float))
        momentum = np.zeros(len(columns), dtype=float)
        for i in range(len(columns)):
            observations = log_returns[:, i]
            if np.isfinite(observations).all():
                average_log_return = float(observations.mean())
                if average_log_return > 0:
                    momentum[i] = math.expm1(average_log_return)
        if not np.any(momentum > 0) and np.any(lower > 0):
            raise AllocationError(
                "momentum has no positive trailing signal but minimum weights require investment"
            )
        if not np.any(momentum > 0):
            weights = np.zeros(len(columns), dtype=float)
        else:
            weights = (
                _project_allocation(
                    momentum, lower, upper, budget, group_matrix, group_caps
                )
                if group_matrix is not None else _bounded_simplex(momentum, lower, upper, budget)
            )
    elif method in {"minimum_variance", "min_variance", "minvar"}:
        if (history.std(ddof=1) <= 1e-12).any():
            raise AllocationError("minimum-variance optimization cannot distinguish a zero-volatility asset from cash")
        covariance = _regularized_covariance(history, covariance_ridge)
        weights = _optimize_quadratic(
            covariance, lower, upper, budget, group_matrix, group_caps
        )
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
        weights = _optimize_sharpe(
            covariance, mean_excess, lower, upper, budget, group_matrix, group_caps
        )
    elif method in {"risk_parity", "equal_risk", "risk_budget", "risk_budgeting"}:
        if (history.std(ddof=1) <= 1e-12).any():
            raise AllocationError("risk parity is undefined for zero-volatility assets")
        covariance = _regularized_covariance(history, covariance_ridge)
        weights = _optimize_risk_parity(
            covariance,
            lower,
            upper,
            budget,
            group_matrix,
            group_caps,
            target_risk_budgets,
        )
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise AllocationError("optimizer returned non-finite weights")
    if (weights < lower - 1e-8).any() or (weights > upper + 1e-8).any():
        raise AllocationError("optimizer returned weights outside configured bounds")
    if (weights < 0).any() or weights.sum() > 1 + 1e-8:
        raise AllocationError("optimizer returned invalid long-only weights")
    if group_matrix is not None and (group_matrix @ weights > group_caps + 1e-8).any():
        raise AllocationError("optimizer returned weights above a group exposure limit")
    return pd.Series(weights, index=columns, name="weight")


def _optimize_quadratic(covariance, lower, upper, budget, group_matrix=None, group_caps=None):
    initial = (
        _project_allocation(
            np.ones(len(lower)), lower, upper, budget, group_matrix, group_caps
        )
        if group_matrix is not None
        else _bounded_simplex(np.ones(len(lower)), lower, upper, budget)
    )
    result = minimize(
        lambda w: float(w @ covariance @ w),
        initial,
        jac=lambda w: 2 * covariance @ w,
        method="SLSQP",
        bounds=list(zip(lower, upper)),
        constraints=_constraints(budget, group_matrix, group_caps),
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise AllocationError(f"minimum-variance optimization failed: {result.message}")
    weights = np.maximum(result.x, 0.0)
    return _bounded_simplex(weights, lower, upper, budget) if group_matrix is None else weights


def _optimize_sharpe(
    covariance, mean_excess, lower, upper, budget, group_matrix=None, group_caps=None
):
    def project(values):
        return (
            _project_allocation(values, lower, upper, budget, group_matrix, group_caps)
            if group_matrix is not None else _bounded_simplex(values, lower, upper, budget)
        )

    starts = [
        project(np.maximum(mean_excess, 0)),
        project(np.ones(len(lower))),
        project(1.0 / np.sqrt(np.maximum(np.diag(covariance), 1e-24))),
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
            constraints=_constraints(budget, group_matrix, group_caps),
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        for initial in starts
    ]
    successful = [result for result in results if result.success and np.isfinite(result.fun)]
    if not successful:
        reasons = "; ".join(str(result.message) for result in results)
        raise AllocationError(f"maximum-Sharpe optimization failed: {reasons}")
    best = min(successful, key=lambda result: objective(result.x))
    weights = np.maximum(best.x, 0.0)
    return _bounded_simplex(weights, lower, upper, budget) if group_matrix is None else weights


def _optimize_risk_parity(
    covariance,
    lower,
    upper,
    budget,
    group_matrix=None,
    group_caps=None,
    target_risk_budgets=None,
):
    volatility = np.sqrt(np.maximum(np.diag(covariance), 1e-24))
    if group_matrix is not None:
        project = lambda values: _project_allocation(
            values, lower, upper, budget, group_matrix, group_caps
        )
    else:
        project = lambda values: _bounded_simplex(values, lower, upper, budget)
    starts = [
        project(1.0 / volatility),
        project(np.ones(len(lower))),
    ]
    risk_budgets = (
        np.full(len(lower), 1.0 / len(lower))
        if target_risk_budgets is None else target_risk_budgets
    )

    def objective(weights):
        variance = float(weights @ covariance @ weights)
        if variance <= 1e-24:
            return 1e12
        contributions = weights * (covariance @ weights) / variance
        return float(np.sum((contributions - risk_budgets) ** 2))

    results = [
        minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=_constraints(budget, group_matrix, group_caps),
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        for initial in starts
    ]
    successful = [result for result in results if result.success and np.isfinite(result.fun)]
    if not successful:
        reasons = "; ".join(str(result.message) for result in results)
        raise AllocationError(f"risk-parity optimization failed: {reasons}")
    best = min(successful, key=lambda result: objective(result.x))
    weights = np.maximum(best.x, 0.0)
    if group_matrix is None:
        weights = _bounded_simplex(weights, lower, upper, budget)
    contributions = weights * (covariance @ weights)
    if (contributions < -1e-10).any() or contributions.sum() <= 1e-20:
        raise AllocationError(
            "risk-parity contributions are not all positive under the estimated covariance"
        )
    return weights
