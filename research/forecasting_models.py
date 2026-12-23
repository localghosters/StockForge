"""Forecasting model primitives: linear/tree ensembles, calibration, intervals and ensembles.

All models fit preprocessing (standardisation or tree structure) on supplied training rows
only. Missing rows are dropped by the existing ``research.predictive._prepare_xy`` helper.
No new dependency is required: tree ensembles are small deterministic numpy implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from research.predictive import (
    _prepare_xy,
    classification_metrics,
    fit_logistic,
    fit_ridge,
    predict_logistic,
    predict_ridge,
    regression_metrics,
)

REGRESSION_MODELS = ("ridge", "linear", "random_forest", "gradient_boosting")
CLASSIFICATION_MODELS = ("logistic", "random_forest", "gradient_boosting")
ALL_MODELS = ("ridge", "linear", "logistic", "random_forest", "gradient_boosting")


# ---------------------------------------------------------------- shared linear models


def fit_linear(features, target, alpha=0.0):
    """Ordinary least squares with training-only standardisation."""
    x, y = _prepare_xy(features, target)
    if len(x) < 2:
        raise ValueError("linear regression requires at least two observations")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    coef, *_ = np.linalg.lstsq(z, y, rcond=None)
    if not np.isfinite(coef).all():
        raise ValueError("linear fit produced non-finite coefficients")
    return {"mean": mean, "scale": scale, "coef": coef, "kind": "linear"}


def predict_linear(model, features):
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    z = np.column_stack([np.ones(len(x)), (x - model["mean"]) / model["scale"]])
    return z @ model["coef"]


# ---------------------------------------------------------------- regression trees


@dataclass
class _TreeNode:
    feature: int | None = None
    threshold: float | None = None
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None
    value: float = 0.0


def _fit_tree(
    x: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    max_features: float,
    rng: np.random.Generator,
    importance: np.ndarray,
    max_thresholds: int = 16,
) -> _TreeNode:
    node = _TreeNode(value=float(np.mean(y[indices])))
    if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
        return node
    n_features = x.shape[1]
    features = np.arange(n_features)
    if max_features < 1.0:
        count = max(1, int(math.ceil(max_features * n_features)))
        features = rng.choice(n_features, size=count, replace=False)
    parent_sse = float(np.sum((y[indices] - np.mean(y[indices])) ** 2))
    best = None
    for feature in sorted(int(item) for item in features):
        values = x[indices, feature]
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_y = y[indices][order]
        if len(np.unique(sorted_values)) < 2:
            continue
        positions = np.unique(np.linspace(
            min_samples_leaf, len(indices) - min_samples_leaf, num=max_thresholds, dtype=int
        ))
        positions = positions[(positions >= min_samples_leaf) & (positions <= len(indices) - min_samples_leaf)]
        cumulative = np.cumsum(sorted_y)
        total = cumulative[-1]
        for position in positions:
            left_value = sorted_values[position - 1]
            right_value = sorted_values[position]
            if left_value == right_value:
                continue
            threshold = float((left_value + right_value) / 2.0)
            left_count = int(position)
            right_count = len(indices) - left_count
            left_sum = cumulative[position - 1]
            right_sum = total - left_sum
            sse = (
                float(np.sum(sorted_y[:position] ** 2)) - left_sum ** 2 / left_count
                + float(np.sum(sorted_y[position:] ** 2)) - right_sum ** 2 / right_count
            )
            gain = parent_sse - sse
            if best is None or gain > best[0] + 1e-15:
                best = (gain, feature, threshold, sse)
    if best is None or best[0] <= 1e-15:
        return node
    gain, feature, threshold, _ = best
    left_mask = x[indices, feature] <= threshold
    if left_mask.sum() < min_samples_leaf or (~left_mask).sum() < min_samples_leaf:
        return node
    importance[feature] += gain
    node.feature = feature
    node.threshold = threshold
    node.left = _fit_tree(
        x, y, indices[left_mask], depth + 1, max_depth, min_samples_leaf,
        max_features, rng, importance, max_thresholds,
    )
    node.right = _fit_tree(
        x, y, indices[~left_mask], depth + 1, max_depth, min_samples_leaf,
        max_features, rng, importance, max_thresholds,
    )
    return node


def _predict_tree(node: _TreeNode, row: np.ndarray) -> float:
    while node.feature is not None:
        node = node.left if row[node.feature] <= node.threshold else node.right
    return float(node.value)


def _normalise_importance(importance: np.ndarray) -> np.ndarray:
    total = float(importance.sum())
    if total <= 1e-15:
        return np.zeros_like(importance, dtype=float)
    return importance.astype(float) / total


def fit_random_forest(
    features,
    target,
    *,
    classification: bool = False,
    n_estimators: int = 25,
    max_depth: int = 5,
    min_samples_leaf: int = 5,
    max_features: float = 0.7,
    seed: int = 0,
):
    """Deterministic bootstrap random forest for regression or binary probability."""
    x, y = _prepare_xy(features, target)
    if len(x) < 2:
        raise ValueError("random forest requires at least two observations")
    if n_estimators < 1 or max_depth < 1 or min_samples_leaf < 1:
        raise ValueError("random forest size and depth must be positive")
    if not 0 < float(max_features) <= 1.0:
        raise ValueError("max_features must be in (0, 1]")
    if classification and (not np.isin(y, [0.0, 1.0]).all() or len(np.unique(y)) != 2):
        raise ValueError("random forest classification requires both binary target classes 0 and 1")
    rng = np.random.default_rng(int(seed))
    trees = []
    importance = np.zeros(x.shape[1], dtype=float)
    n = len(x)
    for _ in range(int(n_estimators)):
        sample = rng.integers(0, n, size=n)
        tree_importance = np.zeros(x.shape[1], dtype=float)
        tree = _fit_tree(
            x, y, sample, 0, int(max_depth), int(min_samples_leaf),
            float(max_features), rng, tree_importance,
        )
        trees.append(tree)
        importance += tree_importance
    return {
        "kind": "random_forest",
        "classification": bool(classification),
        "trees": trees,
        "feature_importances": _normalise_importance(importance),
        "model_name": "random_forest",
    }


def predict_random_forest(model, features):
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    predictions = np.zeros(len(x), dtype=float)
    for tree in model["trees"]:
        predictions += np.asarray([_predict_tree(tree, row) for row in x])
    predictions /= max(1, len(model["trees"]))
    if model.get("classification"):
        return np.clip(predictions, 1e-12, 1 - 1e-12)
    return predictions


def _fit_boost_tree(x, y, residual, max_depth, min_samples_leaf, rng, importance):
    indices = np.arange(len(x))
    tree_importance = np.zeros(x.shape[1], dtype=float)
    tree = _fit_tree(
        x, residual, indices, 0, int(max_depth), int(min_samples_leaf),
        1.0, rng, tree_importance,
    )
    importance += tree_importance
    return tree


def fit_gradient_boosting(
    features,
    target,
    *,
    classification: bool = False,
    n_estimators: int = 50,
    learning_rate: float = 0.1,
    max_depth: int = 2,
    min_samples_leaf: int = 5,
    seed: int = 0,
):
    """Deterministic shallow-tree gradient boosting (squared error / logistic loss)."""
    x, y = _prepare_xy(features, target)
    if len(x) < 2:
        raise ValueError("gradient boosting requires at least two observations")
    if n_estimators < 1 or max_depth < 1 or min_samples_leaf < 1:
        raise ValueError("gradient boosting size and depth must be positive")
    if not math.isfinite(float(learning_rate)) or float(learning_rate) <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if classification and (not np.isin(y, [0.0, 1.0]).all() or len(np.unique(y)) != 2):
        raise ValueError("gradient boosting classification requires both binary classes 0 and 1")
    rng = np.random.default_rng(int(seed))
    importance = np.zeros(x.shape[1], dtype=float)
    trees = []
    if classification:
        prevalence = float(np.clip(np.mean(y), 1e-6, 1 - 1e-6))
        initial = float(logit(prevalence))
        logits = np.full(len(x), initial, dtype=float)
        for _ in range(int(n_estimators)):
            probabilities = expit(logits)
            residual = y - probabilities
            tree = _fit_boost_tree(x, y, residual, max_depth, min_samples_leaf, rng, importance)
            trees.append(tree)
            logits += float(learning_rate) * np.asarray(
                [_predict_tree(tree, row) for row in x]
            )
        return {
            "kind": "gradient_boosting",
            "classification": True,
            "initial": initial,
            "learning_rate": float(learning_rate),
            "trees": trees,
            "feature_importances": _normalise_importance(importance),
            "model_name": "gradient_boosting",
        }
    initial = float(np.mean(y))
    prediction = np.full(len(x), initial, dtype=float)
    for _ in range(int(n_estimators)):
        residual = y - prediction
        tree = _fit_boost_tree(x, y, residual, max_depth, min_samples_leaf, rng, importance)
        trees.append(tree)
        prediction += float(learning_rate) * np.asarray(
            [_predict_tree(tree, row) for row in x]
        )
    return {
        "kind": "gradient_boosting",
        "classification": False,
        "initial": initial,
        "learning_rate": float(learning_rate),
        "trees": trees,
        "feature_importances": _normalise_importance(importance),
        "model_name": "gradient_boosting",
    }


def predict_gradient_boosting(model, features):
    x = np.asarray(features, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    if model.get("classification"):
        logits = np.full(len(x), float(model["initial"]), dtype=float)
        for tree in model["trees"]:
            logits += float(model["learning_rate"]) * np.asarray(
                [_predict_tree(tree, row) for row in x]
            )
        return np.clip(expit(logits), 1e-12, 1 - 1e-12)
    prediction = np.full(len(x), float(model["initial"]), dtype=float)
    for tree in model["trees"]:
        prediction += float(model["learning_rate"]) * np.asarray(
            [_predict_tree(tree, row) for row in x]
        )
    return prediction


# ---------------------------------------------------------------- unified dispatch


def fit_model(model_name, features, target, *, classification=False, **params):
    """Fit one named model on training rows only and attach metadata."""
    if classification:
        if model_name not in CLASSIFICATION_MODELS:
            raise ValueError(f"{model_name} cannot fit a classification target; choose from {CLASSIFICATION_MODELS}")
    elif model_name not in REGRESSION_MODELS:
        raise ValueError(f"{model_name} cannot fit a regression target; choose from {REGRESSION_MODELS}")
    features_frame = pd.DataFrame(features)
    numeric_target = pd.Series(target)
    if model_name == "ridge":
        fitted = fit_ridge(features_frame, numeric_target, alpha=params.get("alpha", 1.0))
    elif model_name == "linear":
        fitted = fit_linear(features_frame, numeric_target)
    elif model_name == "logistic":
        fitted = fit_logistic(features_frame, numeric_target, alpha=params.get("alpha", 1e-4))
    elif model_name == "random_forest":
        fitted = fit_random_forest(
            features_frame, numeric_target, classification=classification,
            n_estimators=int(params.get("n_estimators", 25)),
            max_depth=int(params.get("max_depth", 5)),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            max_features=float(params.get("max_features", 0.7)),
            seed=int(params.get("seed", 0)),
        )
    elif model_name == "gradient_boosting":
        fitted = fit_gradient_boosting(
            features_frame, numeric_target, classification=classification,
            n_estimators=int(params.get("n_estimators", 50)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            max_depth=int(params.get("max_depth", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            seed=int(params.get("seed", 0)),
        )
    else:  # pragma: no cover - validated above
        raise ValueError(f"unknown model: {model_name}")
    fitted["model_name"] = model_name
    fitted["classification"] = bool(classification)
    fitted["features"] = list(features_frame.columns)
    cleaned = features_frame.dropna()
    if len(cleaned):
        fitted["feature_means"] = cleaned.mean().to_dict()
        fitted["feature_medians"] = cleaned.median().to_dict()
    else:
        fitted["feature_means"] = {name: 0.0 for name in features_frame.columns}
        fitted["feature_medians"] = {name: 0.0 for name in features_frame.columns}
    return fitted


def predict_model(model, features):
    """Predict values (regression) or probabilities (classification) from a fitted model."""
    if not isinstance(model, Mapping) or "model_name" not in model:
        raise ValueError("model must be returned by fit_model")
    frame = pd.DataFrame(features)
    expected = list(model.get("features", []))
    if expected and list(frame.columns) != expected:
        frame = frame[expected]
    name = model["model_name"]
    if name == "ridge":
        return predict_ridge(model, frame)
    if name == "linear":
        return predict_linear(model, frame)
    if name == "logistic":
        return np.clip(predict_logistic(model, frame), 1e-12, 1 - 1e-12)
    if name == "random_forest":
        return predict_random_forest(model, frame)
    if name == "gradient_boosting":
        return predict_gradient_boosting(model, frame)
    raise ValueError(f"unknown model name in fitted model: {name}")


# ---------------------------------------------------------------- calibration / intervals


def _binary_arrays(actual, probabilities):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(actual) != len(probabilities) or len(actual) == 0:
        raise ValueError("actual and probabilities must be non-empty and aligned")
    if not np.isfinite(actual).all() or not np.isin(actual, [0.0, 1.0]).all():
        raise ValueError("actual values must be finite binary labels")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite and between zero and one")
    return actual, probabilities


def calibration_curve(actual, probabilities, bins=10):
    """Equal-width reliability bins, expected calibration error and Brier/log loss."""
    actual, probabilities = _binary_arrays(actual, probabilities)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    bins = int(bins)
    rows = []
    expected_calibration_error = 0.0
    max_calibration_error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        if index == bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_predicted = float(probabilities[mask].mean())
        observed = float(actual[mask].mean())
        gap = abs(observed - mean_predicted)
        expected_calibration_error += (count / len(actual)) * gap
        max_calibration_error = max(max_calibration_error, gap)
        rows.append({
            "lower": float(lower),
            "upper": float(upper),
            "count": count,
            "mean_predicted": mean_predicted,
            "observed_frequency": observed,
        })
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return {
        "bins": rows,
        "expected_calibration_error": float(expected_calibration_error),
        "max_calibration_error": float(max_calibration_error),
        "brier_score": float(np.mean((probabilities - actual) ** 2)),
        "log_loss": float(-np.mean(actual * np.log(clipped) + (1 - actual) * np.log1p(-clipped))),
        "observations": int(len(actual)),
    }


def fit_platt_calibration(actual, probabilities):
    """Fit a one-dimensional logistic calibration on validation probabilities only."""
    actual, probabilities = _binary_arrays(actual, probabilities)
    if len(np.unique(actual)) != 2:
        raise ValueError("Platt calibration requires both classes in the validation sample")
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    logits = logit(clipped)
    features = pd.DataFrame({"logit": logits}, index=pd.RangeIndex(len(actual)))
    target = pd.Series(actual, index=features.index)
    fitted = fit_logistic(features, target, alpha=1e-6)
    coef = fitted["coef"]
    return {
        "method": "platt",
        "slope": float(coef[1] / fitted["scale"][0]) if fitted["scale"][0] > 0 else float(coef[1]),
        "intercept": float(coef[0] - coef[1] * fitted["mean"][0] / fitted["scale"][0]),
        "observations": int(len(actual)),
    }


def apply_platt_calibration(calibration, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite and between zero and one")
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    calibrated = expit(float(calibration["slope"]) * logit(clipped) + float(calibration["intercept"]))
    return np.clip(calibrated, 1e-12, 1 - 1e-12)


def residual_quantiles(actual, predicted, coverage=0.8):
    """Empirical residual quantiles from historical predictions; not a normal-theory claim."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("actual and predicted values must be non-empty and aligned")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("residuals require finite values")
    if not 0 < float(coverage) < 1:
        raise ValueError("coverage must be strictly between zero and one")
    residuals = actual - predicted
    alpha = (1 - float(coverage)) / 2
    lower, upper = np.quantile(residuals, [alpha, 1 - alpha])
    return {"lower": float(lower), "upper": float(upper), "coverage": float(coverage)}


def prediction_interval(predicted, residuals, coverage=0.8):
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    residuals = np.asarray(residuals, dtype=float).reshape(-1)
    if not np.isfinite(predicted).all() or not np.isfinite(residuals).all():
        raise ValueError("interval inputs must be finite")
    if len(residuals) == 0:
        raise ValueError("residuals must be non-empty")
    if not 0 < float(coverage) < 1:
        raise ValueError("coverage must be strictly between zero and one")
    alpha = (1 - float(coverage)) / 2
    lower_q, upper_q = np.quantile(residuals, [alpha, 1 - alpha])
    return {
        "lower": predicted + float(lower_q),
        "upper": predicted + float(upper_q),
        "coverage": float(coverage),
    }


def interval_coverage(actual, lower, upper):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    lower = np.asarray(lower, dtype=float).reshape(-1)
    upper = np.asarray(upper, dtype=float).reshape(-1)
    if not (len(actual) == len(lower) == len(upper)) or len(actual) == 0:
        raise ValueError("actual and interval bounds must be non-empty and aligned")
    if not (np.isfinite(actual).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("interval inputs must be finite")
    if (lower > upper).any():
        raise ValueError("lower interval bound cannot exceed upper bound")
    return float(np.mean((actual >= lower) & (actual <= upper)))


# ---------------------------------------------------------------- ensemble methods


def validation_weights(
    validation_errors: Mapping[str, float],
    *,
    power: float = 1.0,
    max_weight: float | None = None,
) -> dict[str, float]:
    """Weights from validation errors only: inverse error raised to ``power``.

    Zero errors receive equal shares among the best models; negative or non-finite errors
    are rejected. Callers must never pass final-test performance here.
    """
    if not isinstance(validation_errors, Mapping) or not validation_errors:
        raise ValueError("validation_errors must be a non-empty mapping")
    if not math.isfinite(float(power)) or float(power) < 0:
        raise ValueError("power must be finite and nonnegative")
    errors = {}
    for model, error in validation_errors.items():
        value = float(error)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"validation error for {model!r} must be finite and nonnegative")
        errors[str(model)] = value
    minimum = min(errors.values())
    raw = {}
    for model, value in errors.items():
        if minimum <= 0 and value <= 0:
            raw[model] = 1.0
        elif value <= 1e-12:
            raw[model] = 1e6
        else:
            raw[model] = 1.0 / (value ** float(power))
    total = sum(raw.values())
    weights = {model: value / total for model, value in raw.items()}
    if max_weight is not None:
        limit = float(max_weight)
        if not 0 < limit <= 1 or limit * len(weights) < 1:
            raise ValueError("max_weight must allow normalized weights")
        # Iterative capping redistributes excess to uncapped models.
        capped = {}
        remaining = 1.0
        pending = dict(weights)
        while pending:
            over = {model: weight for model, weight in pending.items() if weight > limit}
            if not over:
                break
            for model in over:
                capped[model] = limit
                remaining -= limit
                pending.pop(model)
            if not pending:
                break
            pending_total = sum(pending.values())
            if pending_total <= 0:
                break
            pending = {model: weight / pending_total * remaining for model, weight in pending.items()}
        capped.update(pending)
        weights = capped
    return {model: float(weights[model]) for model in errors}


def combine_predictions(
    predictions: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
    method: str = "weighted_mean",
):
    """Combine model predictions by mean, median or validation-weighted mean."""
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("predictions must be a non-empty mapping of model name to prediction")
    series = {}
    index = None
    for model, values in predictions.items():
        if isinstance(values, pd.Series):
            if index is None:
                index = values.index
            elif not values.index.equals(index):
                values = values.reindex(index)
            series[str(model)] = pd.Series(values, dtype=float)
        else:
            array = np.asarray(values, dtype=float).reshape(-1)
            if index is None:
                index = pd.RangeIndex(len(array))
            series[str(model)] = pd.Series(array, index=index[: len(array)])
    frame = pd.DataFrame(series)
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("predictions must be aligned, finite and complete")
    if method not in {"mean", "median", "weighted_mean"}:
        raise ValueError("method must be mean, median or weighted_mean")
    if method == "mean":
        combined = frame.mean(axis=1)
    elif method == "median":
        combined = frame.median(axis=1)
    else:
        if weights is None:
            weights = {model: 1.0 for model in frame.columns}
        if set(weights) != set(frame.columns):
            raise ValueError("weights must be supplied for every model")
        vector = np.asarray([float(weights[model]) for model in frame.columns], dtype=float)
        if not np.isfinite(vector).all() or (vector < 0).any() or vector.sum() <= 0:
            raise ValueError("weights must be finite, nonnegative and sum to a positive value")
        combined = pd.Series(frame.to_numpy(dtype=float) @ (vector / vector.sum()), index=frame.index)
    return combined.rename("ensemble")


def disagreement_summary(predictions: Mapping[str, Any]) -> dict[str, Any]:
    """Model disagreement per observation and in aggregate."""
    if not isinstance(predictions, Mapping) or len(predictions) < 2:
        raise ValueError("disagreement requires predictions from at least two models")
    series = {}
    index = None
    for model, values in predictions.items():
        if isinstance(values, pd.Series):
            if index is None:
                index = values.index
            else:
                values = values.reindex(index)
            series[str(model)] = pd.Series(values, dtype=float)
        else:
            array = np.asarray(values, dtype=float).reshape(-1)
            if index is None:
                index = pd.RangeIndex(len(array))
            series[str(model)] = pd.Series(array, index=index[: len(array)])
    frame = pd.DataFrame(series)
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("predictions must be aligned, finite and complete")
    std = frame.std(axis=1, ddof=0)
    spread = frame.max(axis=1) - frame.min(axis=1)
    return {
        "per_observation": pd.DataFrame({
            "mean": frame.mean(axis=1), "std": std, "range": spread,
        }),
        "mean_std": float(std.mean()),
        "max_std": float(std.max()),
        "mean_range": float(spread.mean()),
        "models": list(frame.columns),
    }


def metric_for_kind(kind: str, actual, predicted) -> dict[str, float]:
    """Evaluate predictions with the existing metric helpers."""
    if kind in {"direction", "classification"}:
        return classification_metrics(np.asarray(actual, dtype=float),
                                      np.asarray(predicted, dtype=float))
    return regression_metrics(np.asarray(actual, dtype=float),
                              np.asarray(predicted, dtype=float))
