"""Feature importance and transparent prediction explanations."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from research.forecasting_models import predict_model
from research.predictive import classification_metrics, regression_metrics


def linear_coefficient_importance(model: Mapping[str, Any]) -> dict[str, Any]:
    """Standardised coefficients for linear/logistic models (association, not causation)."""
    name = model.get("model_name")
    if name not in {"ridge", "linear", "logistic"}:
        raise ValueError("coefficient importance requires a ridge, linear or logistic model")
    features = list(model.get("features") or [])
    coef = np.asarray(model["coef"], dtype=float)
    if len(coef) != len(features) + 1:
        raise ValueError("model coefficients do not match the stored features")
    rows = []
    for feature, value in zip(features, coef[1:]):
        rows.append({
            "feature": feature,
            "coefficient": float(value),
            "absolute_coefficient": float(abs(value)),
        })
    rows.sort(key=lambda row: (-row["absolute_coefficient"], row["feature"]))
    return {
        "method": "standardized_coefficient",
        "model": name,
        "intercept": float(coef[0]),
        "features": rows,
        "scale": "coefficients are per one training-standard-deviation change in the feature",
        "caveats": [
            "Coefficients describe associations conditional on other features in this model.",
            "Collinear features can share or reverse signs; this is not evidence of causation.",
        ],
    }


def permutation_importance(
    model: Mapping[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    *,
    kind: str = "regression",
    n_repeats: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Model-agnostic permutation importance on the rows supplied by the caller.

    Supply validation or training rows explicitly. To avoid test leakage, do not compute
    importance on the untouched final test period when the importance will guide choices.
    """
    if not isinstance(features, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError("features must be a DataFrame and target a Series")
    if features.empty or features.columns.has_duplicates:
        raise ValueError("features must be non-empty with unique columns")
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer")
    classification = kind in {"direction", "classification"}
    frame = features.join(target.rename("target"), how="inner").dropna()
    if frame.empty:
        raise ValueError("no complete rows remain for permutation importance")
    x = frame[features.columns]
    y = frame["target"]
    baseline_prediction = np.asarray(predict_model(model, x), dtype=float)
    if classification:
        baseline = classification_metrics(y.to_numpy(dtype=float), baseline_prediction)["log_loss"]
        metric_name = "log_loss"
    else:
        baseline = regression_metrics(y.to_numpy(dtype=float), baseline_prediction)["rmse"]
        metric_name = "rmse"
    rng = np.random.default_rng(int(seed))
    rows = []
    for feature in features.columns:
        values = []
        for _ in range(int(n_repeats)):
            shuffled = x.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            prediction = np.asarray(predict_model(model, shuffled), dtype=float)
            if classification:
                error = classification_metrics(y.to_numpy(dtype=float), prediction)["log_loss"]
            else:
                error = regression_metrics(y.to_numpy(dtype=float), prediction)["rmse"]
            values.append(float(error) - float(baseline))
        rows.append({
            "feature": str(feature),
            "mean_importance": float(np.mean(values)),
            "std_importance": float(np.std(values, ddof=0)),
        })
    rows.sort(key=lambda row: (-row["mean_importance"], row["feature"]))
    return {
        "method": "permutation_importance",
        "metric": metric_name,
        "metric_direction": "higher importance means the metric worsens when the feature is shuffled",
        "baseline_metric": float(baseline),
        "n_repeats": int(n_repeats),
        "observations": int(len(frame)),
        "features": rows,
        "caveats": [
            "Permutation importance measures reliance on a feature for these rows, not causality.",
            "Correlated features can share importance and create misleadingly low individual scores.",
            "Only validation-fold rows should guide model choices; final test rows must stay untouched.",
        ],
    }


def feature_importance(
    model: Mapping[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    *,
    kind: str = "regression",
    method: str = "auto",
    n_repeats: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Choose or run an appropriate feature-importance technique."""
    if method == "coefficient":
        return linear_coefficient_importance(model)
    if method == "permutation":
        return permutation_importance(
            model, features, target, kind=kind, n_repeats=n_repeats, seed=seed,
        )
    if method == "tree":
        if model.get("model_name") not in {"random_forest", "gradient_boosting"}:
            raise ValueError("tree importance requires a random_forest or gradient_boosting model")
        names = list(model.get("features") or [])
        values = np.asarray(model["feature_importances"], dtype=float)
        if len(names) != len(values):
            raise ValueError("stored tree importances do not match feature names")
        rows = [
            {"feature": feature, "importance": float(value)}
            for feature, value in sorted(zip(names, values), key=lambda item: (-item[1], item[0]))
        ]
        return {
            "method": "tree_impurity",
            "model": model.get("model_name"),
            "features": rows,
            "normalized": True,
            "caveats": [
                "Impurity importance favours high-cardinality or continuous features and is not causal.",
                "Permutation importance on validation rows can be used as a complementary check.",
            ],
        }
    if method != "auto":
        raise ValueError("method must be auto, coefficient, permutation or tree")
    if model.get("model_name") in {"ridge", "linear", "logistic"}:
        return linear_coefficient_importance(model)
    return feature_importance(model, features, target, kind=kind, method="tree")


def explain_prediction(
    model: Mapping[str, Any],
    sample: Mapping[str, Any] | pd.Series,
    *,
    baseline: Mapping[str, Any] | None = None,
    top_n: int = 5,
    historical_performance: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, Any] | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Explain one prediction by replacing each feature with its baseline value (ablation).

    This is a local sensitivity description, not a causal attribution. Baseline values
    default to the training medians stored in the fitted model.
    """
    if not isinstance(model, Mapping) or "model_name" not in model:
        raise ValueError("model must be returned by fit_model")
    names = list(model.get("features") or [])
    if not names:
        raise ValueError("model has no stored feature list")
    if isinstance(sample, pd.Series):
        sample_dict = sample.to_dict()
    elif isinstance(sample, Mapping):
        sample_dict = dict(sample)
    else:
        raise ValueError("sample must be a mapping or Series")
    missing = [name for name in names if name not in sample_dict]
    if missing:
        raise ValueError(f"sample is missing features: {', '.join(missing)}")
    values = {}
    for name in names:
        number = float(sample_dict[name])
        if not np.isfinite(number):
            raise ValueError("sample features must be finite")
        values[name] = number
    if baseline is None:
        stored = model.get("feature_medians") or model.get("feature_means") or {}
        baseline_values = {name: float(stored.get(name, 0.0)) for name in names}
    else:
        baseline_values = {name: float(baseline.get(name, 0.0)) for name in names}
    if not all(np.isfinite(value) for value in baseline_values.values()):
        raise ValueError("baseline features must be finite")
    sample_frame = pd.DataFrame([values], columns=names)
    baseline_frame = pd.DataFrame([baseline_values], columns=names)
    prediction = float(np.asarray(predict_model(model, sample_frame), dtype=float)[0])
    baseline_prediction = float(np.asarray(predict_model(model, baseline_frame), dtype=float)[0])
    contributions = []
    for name in names:
        ablated = dict(values)
        ablated[name] = baseline_values[name]
        ablated_prediction = float(np.asarray(
            predict_model(model, pd.DataFrame([ablated], columns=names)), dtype=float
        )[0])
        contribution = prediction - ablated_prediction
        contributions.append({
            "feature": name,
            "value": float(values[name]),
            "baseline_value": float(baseline_values[name]),
            "contribution": float(contribution),
            "direction": "positive" if contribution > 1e-12 else ("negative" if contribution < -1e-12 else "neutral"),
        })
    contributions.sort(key=lambda row: (-abs(row["contribution"]), row["feature"]))
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    return {
        "prediction": prediction,
        "baseline_prediction": baseline_prediction,
        "model": {
            "name": model.get("model_name"),
            "version": model_version,
            "classification": bool(model.get("classification")),
        },
        "contributing_features": contributions[:top_n],
        "method": "local_feature_ablation",
        "uncertainty": dict(uncertainty) if uncertainty is not None else None,
        "historical_performance": (
            dict(historical_performance) if historical_performance is not None else None
        ),
        "known_limitations": [
            "Ablation measures model sensitivity on this row, not causation.",
            "Correlated features can mask each other when one is replaced by a baseline value.",
            "Model predictions can be wrong; historical performance does not guarantee future accuracy.",
        ],
    }
