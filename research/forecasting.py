"""High-level forecasting: chronological evaluation, ensembles and recorded predictions."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
import pandas as pd

from research.forecasting_models import (
    ALL_MODELS,
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    apply_platt_calibration,
    calibration_curve,
    combine_predictions,
    disagreement_summary,
    fit_model,
    fit_platt_calibration,
    metric_for_kind,
    predict_model,
    residual_quantiles,
    validation_weights,
)
from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    make_features,
    make_targets,
    walk_forward_splits,
)

TARGET_KINDS = ("return", "direction", "price", "volatility")


def _version_hash(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _validate_model_target(model: str, target: str):
    if target not in TARGET_KINDS:
        raise ValueError(f"target must be one of {', '.join(TARGET_KINDS)}")
    classification = target == "direction"
    if model not in ALL_MODELS:
        raise ValueError(f"model must be one of {', '.join(ALL_MODELS)}")
    if classification and model not in CLASSIFICATION_MODELS:
        raise ValueError(f"{model} cannot predict direction; choose from {CLASSIFICATION_MODELS}")
    if not classification and model not in REGRESSION_MODELS:
        raise ValueError(f"{model} cannot predict {target}; choose from {REGRESSION_MODELS}")
    return classification


def _aggregate_metrics(folds: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    names = sorted({
        name
        for fold in folds
        for name, value in fold["metrics"].items()
        if value is not None and isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(float(value))
    })
    return {
        name: float(np.mean([fold["metrics"][name] for fold in folds
                             if fold["metrics"].get(name) is not None]))
        for name in names
    }


def walk_forward_evaluate_extended(
    features: pd.DataFrame,
    target: pd.Series,
    config: WalkForwardConfig,
    *,
    kind: str = "return",
    model: str = "ridge",
    horizon: int = 1,
    model_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Purged walk-forward evaluation for all supported forecasting models.

    Preprocessing and model weights are fit inside each training fold only. Public
    predictions cover later test rows; the horizon embargo purges immature labels.
    """
    if not isinstance(config, WalkForwardConfig):
        raise ValueError("config must be a WalkForwardConfig")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    if config.embargo < horizon:
        raise ValueError("embargo must be at least the target horizon to prevent label leakage")
    classification = kind in {"direction", "classification"}
    target_kind = "direction" if classification else kind
    _validate_model_target(model, target_kind)
    if not isinstance(features, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError("features must be a DataFrame and target must be a Series")
    if features.empty or features.columns.has_duplicates:
        raise ValueError("features must be non-empty with unique columns")
    if features.index.has_duplicates or target.index.has_duplicates:
        raise ValueError("feature and target indices must be unique")
    if not features.index.is_monotonic_increasing:
        raise ValueError("feature dates must be sorted")
    common = features.join(target.rename("target"), how="inner").dropna()
    if not common.index.is_monotonic_increasing:
        raise ValueError("feature and target dates must be sorted")
    minimum = config.train_size + config.embargo + config.test_size
    if len(common) < minimum:
        raise ValueError(
            f"insufficient complete observations for one purged fold: need {minimum}, got {len(common)}"
        )
    params = dict(model_params or {})
    x_features = common[features.columns]
    y = common["target"]
    folds = []
    for train, test in walk_forward_splits(common.index, config):
        train_features = x_features.loc[train]
        train_target = y.loc[train]
        test_features = x_features.loc[test]
        test_target = y.loc[test]
        fitted = fit_model(
            model, train_features, train_target,
            classification=classification, **params,
        )
        prediction = np.asarray(predict_model(fitted, test_features), dtype=float)
        metrics = metric_for_kind("direction" if classification else "return", test_target, prediction)
        if classification:
            train_prevalence = float(train_target.mean())
            baseline = metric_for_kind(
                "direction", test_target, np.full(len(test_target), train_prevalence)
            )
            reference = np.full(len(test_target), train_prevalence)
        else:
            zero = metric_for_kind("return", test_target, np.zeros(len(test_target)))
            mean_baseline = metric_for_kind(
                "return", test_target, np.full(len(test_target), float(train_target.mean()))
            )
            baseline = {**{f"zero_{k}": v for k, v in zero.items()},
                        **{f"train_mean_{k}": v for k, v in mean_baseline.items()}}
            reference = np.zeros(len(test_target))
        metrics = {**metrics, **{f"baseline_{name}": value for name, value in baseline.items()}}
        folds.append({
            "train_start": train[0],
            "train_end": train[-1],
            "test_start": test[0],
            "test_end": test[-1],
            "train_count": int(len(train)),
            "test_count": int(len(test)),
            "actual": test_target.astype(float),
            "prediction": pd.Series(prediction, index=test, name="prediction"),
            "baseline_prediction": pd.Series(reference, index=test, name="baseline"),
            "metrics": metrics,
        })
    if not folds:
        raise ValueError("walk-forward configuration produced no test folds")
    return {
        "folds": folds,
        "aggregate": _aggregate_metrics(folds),
        "kind": kind,
        "model": model,
        "model_params": params,
        "horizon": horizon,
    }


def walk_forward_compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    config: WalkForwardConfig,
    models: Sequence[str],
    *,
    kind: str = "return",
    horizon: int = 1,
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate several models on identical chronological folds and rank them."""
    models = tuple(dict.fromkeys(str(model) for model in models))
    if not models:
        raise ValueError("supply at least one model")
    classification = kind in {"direction", "classification"}
    metric_name = "brier_score" if classification else "rmse"
    results = {}
    for model in models:
        params = dict((model_params or {}).get(model, {}))
        results[model] = walk_forward_evaluate_extended(
            features, target, config, kind=kind, model=model, horizon=horizon, model_params=params,
        )
    ranking = []
    for model, result in results.items():
        value = result["aggregate"].get(metric_name)
        ranking.append({
            "model": model,
            "metric": metric_name,
            "value": None if value is None else float(value),
            "direction": "lower_is_better",
        })
    ranking.sort(key=lambda row: (
        row["value"] is None,
        row["value"] if row["value"] is not None else float("inf"),
        row["model"],
    ))
    return {
        "kind": kind,
        "horizon": int(horizon),
        "models": results,
        "ranking": ranking,
        "ranking_metric": metric_name,
        "note": "Ranking uses out-of-sample walk-forward aggregate metrics; historical ranking is not a guarantee.",
    }


def walk_forward_ensemble_evaluate(
    features: pd.DataFrame,
    target: pd.Series,
    config: WalkForwardConfig,
    models: Sequence[str],
    *,
    kind: str = "return",
    horizon: int = 1,
    ensemble_method: str = "weighted_mean",
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_individual: bool = False,
    coverage: float = 0.8,
) -> dict[str, Any]:
    """Walk-forward ensemble whose weights use an inner validation split of each train fold.

    Fold test observations never influence model weights. For each fold a trailing inner
    validation window is created from the training rows with a horizon purge before it;
    models are fit on the earlier part, errors on the inner validation choose inverse-error
    weights, and the models are then refit on the full training fold to predict the test.
    """
    models = tuple(dict.fromkeys(str(model) for model in models))
    if not models:
        raise ValueError("supply at least one model")
    classification = kind in {"direction", "classification"}
    target_kind = "direction" if classification else kind
    for model in models:
        _validate_model_target(model, target_kind)
    if not isinstance(config, WalkForwardConfig):
        raise ValueError("config must be a WalkForwardConfig")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    if config.embargo < horizon:
        raise ValueError("embargo must be at least the target horizon to prevent label leakage")
    common = features.join(target.rename("target"), how="inner").dropna()
    if not common.index.is_monotonic_increasing:
        raise ValueError("feature and target dates must be sorted")
    minimum = config.train_size + config.embargo + config.test_size
    if len(common) < minimum:
        raise ValueError(
            f"insufficient complete observations for one purged fold: need {minimum}, got {len(common)}"
        )
    x_features = common[features.columns]
    y = common["target"]
    folds = []
    weights_by_fold = []
    model_actual = []
    model_predictions = {model: [] for model in models}
    for fold_number, (train, test) in enumerate(
        walk_forward_splits(common.index, config), start=1
    ):
        train_features = x_features.loc[train]
        train_target = y.loc[train]
        test_features = x_features.loc[test]
        test_target = y.loc[test]
        weights = {model: 1.0 / len(models) for model in models}
        validation_errors: dict[str, float] = {}
        val_size = max(5, int(round(len(train) * 0.2)))
        val_start = len(train) - val_size
        fit_end = val_start - horizon
        if fit_end >= 5 and val_size >= 2:
            inner_train_index = train[:fit_end]
            inner_val_index = train[val_start:]
            inner_errors = {}
            for model in models:
                try:
                    params = dict((model_params or {}).get(model, {}))
                    inner_fitted = fit_model(
                        model, x_features.loc[inner_train_index], y.loc[inner_train_index],
                        classification=classification, **params,
                    )
                    inner_prediction = np.asarray(
                        predict_model(inner_fitted, x_features.loc[inner_val_index]), dtype=float
                    )
                    inner_metrics = metric_for_kind(
                        "direction" if classification else "return",
                        y.loc[inner_val_index], inner_prediction,
                    )
                    error = (
                        float(inner_metrics["brier_score"]) if classification
                        else float(inner_metrics["mae"])
                    )
                    inner_errors[model] = max(0.0, error)
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"inner validation failed for {model}: {exc}") from exc
            validation_errors = inner_errors
            weights = validation_weights(validation_errors, power=1.0)
        fold_predictions = {}
        for model in models:
            params = dict((model_params or {}).get(model, {}))
            fitted = fit_model(
                model, train_features, train_target,
                classification=classification, **params,
            )
            prediction = np.asarray(predict_model(fitted, test_features), dtype=float)
            fold_predictions[model] = pd.Series(prediction, index=test, name=model)
        combined = combine_predictions(
            fold_predictions,
            weights=weights if ensemble_method == "weighted_mean" else None,
            method=ensemble_method,
        )
        ensemble_prediction = combined.loc[test]
        metrics = metric_for_kind(
            "direction" if classification else "return", test_target, ensemble_prediction
        )
        if classification:
            baseline = metric_for_kind(
                "direction", test_target,
                np.full(len(test_target), float(train_target.mean())),
            )
            reference = np.full(len(test_target), float(train_target.mean()))
        else:
            zero = metric_for_kind("return", test_target, np.zeros(len(test_target)))
            mean_baseline = metric_for_kind(
                "return", test_target, np.full(len(test_target), float(train_target.mean()))
            )
            baseline = {**{f"zero_{k}": v for k, v in zero.items()},
                        **{f"train_mean_{k}": v for k, v in mean_baseline.items()}}
            reference = np.zeros(len(test_target))
        metrics = {**metrics, **{f"baseline_{name}": value for name, value in baseline.items()}}
        disagreement = disagreement_summary(fold_predictions)
        model_metrics = {}
        for model, prediction in fold_predictions.items():
            model_metrics[model] = metric_for_kind(
                "direction" if classification else "return", test_target, prediction
            )
        folds.append({
            "fold": fold_number,
            "train_start": train[0],
            "train_end": train[-1],
            "test_start": test[0],
            "test_end": test[-1],
            "train_count": int(len(train)),
            "test_count": int(len(test)),
            "actual": test_target.astype(float),
            "prediction": pd.Series(ensemble_prediction, index=test, name="ensemble"),
            "baseline_prediction": pd.Series(reference, index=test, name="baseline"),
            "model_predictions": fold_predictions,
            "model_metrics": model_metrics,
            "weights": weights,
            "validation_errors": validation_errors,
            "disagreement": {
                "mean_std": disagreement["mean_std"],
                "max_std": disagreement["max_std"],
                "mean_range": disagreement["mean_range"],
            },
            "metrics": metrics,
        })
        weights_by_fold.append({"fold": fold_number, "weights": weights,
                                "validation_errors": validation_errors})
        model_actual.append(test_target.astype(float))
        for model in models:
            model_predictions[model].append(fold_predictions[model])
    if not folds:
        raise ValueError("walk-forward configuration produced no test folds")
    actual_all = pd.concat(model_actual)
    prediction_all = pd.concat([fold["prediction"] for fold in folds])
    out_of_sample = {
        "actual": actual_all,
        "prediction": prediction_all,
        "model_predictions": {
            model: pd.concat(parts) for model, parts in model_predictions.items()
        },
    }
    aggregate = _aggregate_metrics(folds)
    evaluation = {
        "aggregate": aggregate,
        "kind": kind,
        "horizon": horizon,
        "models": list(models),
        "ensemble_method": ensemble_method,
        "folds": folds,
        "fold_weights": weights_by_fold,
        "out_of_sample": out_of_sample,
        "disagreement": {
            "mean_fold_std": float(np.mean([fold["disagreement"]["mean_std"] for fold in folds])),
            "max_fold_std": float(np.max([fold["disagreement"]["max_std"] for fold in folds])),
        },
        "note": "Weights are selected on inner validation rows inside each training fold only.",
    }
    if classification:
        probabilities = np.clip(prediction_all.to_numpy(dtype=float), 1e-12, 1 - 1e-12)
        evaluation["calibration"] = calibration_curve(actual_all.to_numpy(), probabilities)
    else:
        residuals = actual_all.to_numpy() - prediction_all.to_numpy()
        intervals = residual_quantiles(actual_all.to_numpy(), prediction_all.to_numpy(), coverage)
        lower = prediction_all.to_numpy() + intervals["lower"]
        upper = prediction_all.to_numpy() + intervals["upper"]
        evaluation["intervals"] = {
            "coverage": float(coverage),
            "residual_quantiles": intervals,
            "observed_coverage_of_validation_residual_interval": float(np.mean(
                (actual_all.to_numpy() >= lower) & (actual_all.to_numpy() <= upper)
            )),
        }
    if include_individual:
        evaluation["individual"] = {
            model: walk_forward_evaluate_extended(
                features, target, config, kind=kind, model=model, horizon=horizon,
                model_params=dict((model_params or {}).get(model, {})),
            )
            for model in models
        }
    return evaluation


def generate_forecast(
    prices: pd.DataFrame,
    asset: str,
    model: str,
    target: str,
    horizon: int = 1,
    *,
    train_size: int = 252,
    test_size: int = 63,
    feature_config: FeatureConfig | None = None,
    model_params: Mapping[str, Any] | None = None,
    coverage: float = 0.8,
    calibrate: bool = True,
    store: Any = None,
    config_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate one transparent forecast and evaluate it chronologically on history.

    The information cutoff is the last price row. Features are built only from data up to
    that row. A model is fit on historical rows whose future target is known, then applied
    to the latest feature row. Reported uncertainty comes from chronological out-of-sample
    validation residuals or validation-only Platt probability calibration.
    """
    if not isinstance(prices, pd.DataFrame) or prices.empty or "close" not in prices:
        raise ValueError("prices must be a non-empty DataFrame with a close column")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates \
            or not prices.index.is_monotonic_increasing:
        raise ValueError("prices must use a sorted unique DatetimeIndex")
    closes = pd.to_numeric(prices["close"], errors="coerce")
    if closes.isna().any() or not np.isfinite(closes.to_numpy()).all() or (closes <= 0).any():
        raise ValueError("close prices must be finite and positive")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    if isinstance(train_size, bool) or not isinstance(train_size, (int, np.integer)) or train_size < 20:
        raise ValueError("train_size must be an integer of at least 20 observations")
    if isinstance(test_size, bool) or not isinstance(test_size, (int, np.integer)) or test_size < 5:
        raise ValueError("test_size must be an integer of at least 5 observations")
    classification = _validate_model_target(model, target)
    if not 0 < float(coverage) < 1:
        raise ValueError("coverage must be strictly between zero and one")
    features = make_features(prices, feature_config or FeatureConfig())
    target_series = make_targets(prices, horizon=horizon, kind=target)
    config = WalkForwardConfig(
        train_size=int(train_size), test_size=int(test_size), expanding=True, embargo=horizon,
    )
    parameters = dict(model_params or {})
    evaluation = walk_forward_evaluate_extended(
        features, target_series, config,
        kind="direction" if classification else target,
        model=model, horizon=horizon, model_params=parameters,
    )
    common = features.join(target_series.rename("target"), how="inner").dropna()
    if len(common) < int(train_size):
        raise ValueError("insufficient complete historical rows to fit the final model")
    fitted = fit_model(
        model, common[features.columns], common["target"],
        classification=classification, **parameters,
    )
    latest_features = features.iloc[[-1]]
    if latest_features.isna().any().any() or not np.isfinite(latest_features.to_numpy(dtype=float)).all():
        raise ValueError("latest feature row has missing values; use more history or fewer rolling windows")
    raw_prediction = float(np.asarray(predict_model(fitted, latest_features), dtype=float)[0])
    latest_close = float(prices["close"].iloc[-1])
    cutoff = prices.index[-1]
    actual_all = pd.concat([fold["actual"] for fold in evaluation["folds"]])
    prediction_all = pd.concat([fold["prediction"] for fold in evaluation["folds"]])
    asset = str(asset).strip().upper()
    record: dict[str, Any] = {
        "prediction_id": f"fc-{cutoff.strftime('%Y%m%d')}-{uuid.uuid4().hex[:10]}",
        "asset": asset,
        "model": model,
        "target": target,
        "horizon": horizon,
        "prediction_timestamp": cutoff.isoformat(),
        "information_cutoff": cutoff.isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "pending",
        "features": {
            name: float(latest_features.iloc[0][name]) for name in features.columns
        },
    }
    details: dict[str, Any] = {
        "prediction": record,
        "aggregate": evaluation["aggregate"],
        "folds": [
            {
                "train_end": fold["train_end"].isoformat(),
                "test_start": fold["test_start"].isoformat(),
                "test_end": fold["test_end"].isoformat(),
                "metrics": dict(fold["metrics"]),
            }
            for fold in evaluation["folds"]
        ],
        "out_of_sample": {"actual": actual_all, "prediction": prediction_all},
        "features_used": record["features"],
        "limitations": [
            "Historical validation metrics are not a guarantee of future performance.",
            "Prediction intervals are empirical residual quantiles from chronological validation.",
            "Feature importance and forecasts describe relationships, not causation.",
        ],
    }
    if classification:
        clipped_all = np.clip(prediction_all.to_numpy(dtype=float), 1e-12, 1 - 1e-12)
        probability = float(np.clip(raw_prediction, 1e-12, 1 - 1e-12))
        platt = None
        if calibrate and len(np.unique(actual_all.to_numpy())) == 2:
            platt = fit_platt_calibration(actual_all.to_numpy(), clipped_all)
            probability = float(apply_platt_calibration(platt, [probability])[0])
        record.update({
            "predicted_probability": probability,
            "predicted_value": probability,
            "predicted_direction": "up" if probability >= 0.5 else "down",
        })
        details["calibration"] = {
            "raw_probability": raw_prediction,
            "calibrated_probability": probability,
            "platt": platt,
            "validation_curve": calibration_curve(actual_all.to_numpy(), clipped_all),
            "note": "Probability is a calibrated estimate from validation evidence, not certainty.",
        }
    else:
        residuals = actual_all.to_numpy(dtype=float) - prediction_all.to_numpy(dtype=float)
        interval = residual_quantiles(
            actual_all.to_numpy(dtype=float), prediction_all.to_numpy(dtype=float), coverage
        )
        lower = raw_prediction + interval["lower"]
        upper = raw_prediction + interval["upper"]
        record.update({
            "predicted_value": raw_prediction,
            "lower_bound": float(lower),
            "upper_bound": float(upper),
        })
        interval_details: dict[str, Any] = {
            "coverage": float(coverage),
            "lower": float(lower),
            "upper": float(upper),
            "residual_quantiles": interval,
        }
        if target == "return":
            predicted_price = latest_close * (1 + raw_prediction)
            record["predicted_price"] = float(predicted_price)
            details["price_conversion"] = {
                "last_close": latest_close,
                "formula": "predicted_price = last_close * (1 + predicted_return)",
                "predicted_price": float(predicted_price),
                "lower_price": float(latest_close * (1 + lower)),
                "upper_price": float(latest_close * (1 + upper)),
                "predicted_return": raw_prediction,
            }
        elif target == "price":
            record["predicted_price"] = float(raw_prediction)
            details["return_conversion"] = {
                "last_close": latest_close,
                "formula": "predicted_return = predicted_price / last_close - 1",
                "predicted_return": float(raw_prediction / latest_close - 1),
            }
            interval_details["lower_price"] = float(lower)
            interval_details["upper_price"] = float(upper)
        elif target == "volatility":
            interval_details["annualized_prediction"] = float(raw_prediction * np.sqrt(252))
            details["volatility_note"] = (
                "Target is per-period forward return dispersion (existing make_targets semantics); "
                "annualized value multiplies by sqrt(252)."
            )
        details["interval"] = interval_details
        details["out_of_sample_intervals"] = {
            "lower": prediction_all.to_numpy(dtype=float) + interval["lower"],
            "upper": prediction_all.to_numpy(dtype=float) + interval["upper"],
        }
    model_version = _version_hash({
        "model": model,
        "model_params": parameters,
        "target": target,
        "horizon": horizon,
        "train_size": int(train_size),
        "test_size": int(test_size),
        "features": features.columns.tolist(),
    })
    record["model_version"] = model_version
    record["config"] = {
        "model_params": parameters,
        "train_size": int(train_size),
        "test_size": int(test_size),
        "coverage": float(coverage),
        "calibrate": bool(calibrate),
        "feature_columns": features.columns.tolist(),
        "walk_forward_aggregate": evaluation["aggregate"],
        "metadata": dict(config_metadata or {}),
    }
    if store is not None:
        store.record(record)
    details["model_version"] = model_version
    return details
