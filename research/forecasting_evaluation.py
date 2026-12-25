"""Reproducible, multi-market walk-forward forecasting research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from data.dataset import fingerprint_dataset
from data.markets import exchange_from_symbol, get_market_profile, infer_market
from data.universe import INDEX_UNIVERSES, PointInTimeUniverse
from reporting.migrations import normalize_report
from research.forecasting import (
    walk_forward_ensemble_evaluate,
    walk_forward_evaluate_extended,
)
from research.forecasting_models import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
    apply_platt_calibration,
    calibration_curve,
    combine_predictions,
    fit_model,
    fit_platt_calibration,
    interval_coverage,
    metric_for_kind,
    predict_model,
    residual_quantiles,
    validation_weights,
)
from research.market_intelligence import classify_market_regimes
from research.predictive import FeatureConfig, WalkForwardConfig, make_features, make_targets

FORECASTING_HORIZONS = (1, 5, 10, 20)
FORECAST_TARGETS = ("return", "direction")
FORECAST_ENSEMBLES = ("weighted_mean", "mean", "median")


@dataclass(frozen=True)
class ForecastEvaluationConfig:
    train_size: int = 252
    test_size: int = 63
    final_test_size: int = 63
    horizons: tuple[int, ...] = FORECASTING_HORIZONS
    targets: tuple[str, ...] = FORECAST_TARGETS
    models: tuple[str, ...] | None = None
    include_ensembles: bool = True
    feature_config: FeatureConfig = FeatureConfig()
    model_params: Mapping[str, Mapping[str, Any]] | None = None
    seed: int = 0

    def __post_init__(self):
        for name in ("train_size", "test_size", "final_test_size"):
            value = getattr(self, name)
            minimum = 20 if name == "train_size" else 1
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not self.horizons or len(set(self.horizons)) != len(self.horizons):
            raise ValueError("horizons must be a non-empty sequence of unique positive integers")
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1
               for value in self.horizons):
            raise ValueError("horizons must contain positive integers")
        if not self.targets or len(set(self.targets)) != len(self.targets) \
                or any(target not in FORECAST_TARGETS for target in self.targets):
            raise ValueError(f"targets must be unique values from {FORECAST_TARGETS}")
        if self.models is not None and (
            not self.models or len(set(self.models)) != len(self.models)
            or any(model not in (*REGRESSION_MODELS, *CLASSIFICATION_MODELS) for model in self.models)
        ):
            raise ValueError("models must contain unique supported forecasting model names")
        compatible = set()
        if "return" in self.targets:
            compatible.update(REGRESSION_MODELS)
        if "direction" in self.targets:
            compatible.update(CLASSIFICATION_MODELS)
        if self.models is not None and not set(self.models).intersection(compatible):
            raise ValueError("selected models are not compatible with any selected target")
        if not isinstance(self.include_ensembles, bool):
            raise ValueError("include_ensembles must be a boolean")


def _safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _model_parameters(config: ForecastEvaluationConfig, model: str) -> dict[str, Any]:
    defaults = {
        "ridge": {"alpha": 1.0},
        "linear": {},
        "logistic": {"alpha": 1e-4},
        "random_forest": {
            "n_estimators": 25,
            "max_depth": 5,
            "min_samples_leaf": 5,
            "max_features": 0.7,
            "seed": config.seed,
        },
        "gradient_boosting": {
            "n_estimators": 50,
            "learning_rate": 0.1,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "seed": config.seed,
        },
    }
    params = dict(defaults[model])
    params.update((config.model_params or {}).get(model, {}))
    return params


def _ensemble_name(method: str) -> str:
    return f"ensemble_{method}"


def _eligible_dates(
    index: pd.DatetimeIndex,
    asset: str,
    universe: PointInTimeUniverse | None,
) -> pd.Series:
    if universe is None:
        return pd.Series(True, index=index)
    member = pd.Series(False, index=index)
    records = [
        record for record in universe.records
        if record.ticker.strip().upper() == asset
    ]
    for record in records:
        start = pd.Timestamp(record.start)
        end = pd.Timestamp(record.end) if record.end is not None else index[-1]
        member |= (index >= start) & (index <= end)
    return member


def _metric_mean(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    names = sorted({name for row in rows for name, value in row.items()
                    if isinstance(value, (int, float, np.integer, np.floating))
                    and value is not None and np.isfinite(float(value))})
    return {
        name: float(np.mean([float(row[name]) for row in rows
                             if row.get(name) is not None and np.isfinite(float(row[name]))]))
        for name in names
    }


def _fit_final_ensemble(
    training: pd.DataFrame,
    test: pd.DataFrame,
    features: pd.DataFrame,
    models: Sequence[str],
    *,
    kind: str,
    horizon: int,
    config: ForecastEvaluationConfig,
    method: str,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], bool]:
    classification = kind == "direction"
    validation_size = max(5, int(round(len(training) * 0.2)))
    validation_start = len(training) - validation_size
    fit_end = validation_start - horizon
    errors: dict[str, float] = {}
    used_validation = fit_end >= 5 and validation_size >= 2
    if used_validation:
        inner_train = training.iloc[:fit_end]
        validation = training.iloc[validation_start:]
        for model in models:
            fitted = fit_model(
                model,
                inner_train[features.columns],
                inner_train["target"],
                classification=classification,
                **_model_parameters(config, model),
            )
            prediction = predict_model(fitted, validation[features.columns])
            metrics = metric_for_kind(kind, validation["target"], prediction)
            errors[model] = float(
                metrics["brier_score"] if classification else metrics["mae"]
            )
        weights = validation_weights(errors)
    else:
        weights = {model: 1.0 / len(models) for model in models}
    predictions = {}
    for model in models:
        fitted = fit_model(
            model,
            training[features.columns],
            training["target"],
            classification=classification,
            **_model_parameters(config, model),
        )
        predictions[model] = predict_model(fitted, test[features.columns])
    combined = combine_predictions(
        predictions,
        weights=weights if method == "weighted_mean" else None,
        method=method,
    )
    return combined.to_numpy(dtype=float), weights, errors, used_validation


def _evaluate_model(
    prices: pd.DataFrame,
    features: pd.DataFrame,
    target: pd.Series,
    eligible: pd.Series,
    *,
    asset: str,
    model: str,
    kind: str,
    horizon: int,
    config: ForecastEvaluationConfig,
    base_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    classification = kind == "direction"
    ensemble = model.startswith("ensemble_")
    ensemble_method = model.removeprefix("ensemble_") if ensemble else None
    if ensemble and ensemble_method not in FORECAST_ENSEMBLES:
        raise ValueError(f"unknown ensemble method {ensemble_method!r}")
    joined = features.join(target.rename("target"), how="inner")
    feature_complete_count = int(features.notna().all(axis=1).sum())
    target_complete_count = int(target.notna().sum())
    joined_complete_count = int(len(joined.dropna()))
    common = joined.dropna()
    common = common.loc[eligible.reindex(common.index).fillna(False)]
    final_count = config.final_test_size
    if len(common) <= final_count:
        return {
            "status": "insufficient_data",
            "reason": f"need more than {final_count} eligible observations for final test",
            "eligible_count": int(len(common)),
            "feature_complete_count": feature_complete_count,
            "target_complete_count": target_complete_count,
            "joint_complete_count": joined_complete_count,
        }
    test = common.iloc[-final_count:]
    first_test_position = common.index.get_loc(test.index[0])
    development_end = first_test_position - horizon
    development = common.iloc[:development_end]
    minimum = config.train_size + horizon + config.test_size
    if len(development) < minimum:
        return {
            "status": "insufficient_data",
            "reason": f"walk-forward development period needs at least {minimum} observations",
            "eligible_count": int(len(common)),
            "development_count": int(len(development)),
            "final_test_count": int(len(test)),
            "feature_complete_count": feature_complete_count,
            "target_complete_count": target_complete_count,
            "joint_complete_count": joined_complete_count,
        }

    ensemble_models = tuple(base_models or ())
    if ensemble and len(ensemble_models) < 2:
        return {
            "status": "unavailable",
            "reason": "an ensemble requires at least two applicable base models",
            "eligible_count": int(len(common)),
        }
    params = (
        {
            "method": ensemble_method,
            "base_models": list(ensemble_models),
            "seed": config.seed,
        }
        if ensemble else _model_parameters(config, model)
    )
    walk_config = WalkForwardConfig(
        train_size=config.train_size,
        test_size=config.test_size,
        expanding=True,
        embargo=horizon,
    )
    try:
        training = development
        if ensemble:
            base_params = {
                name: _model_parameters(config, name)
                for name in ensemble_models
            }
            walk_forward = walk_forward_ensemble_evaluate(
                features.loc[development.index],
                target.loc[development.index],
                walk_config,
                ensemble_models,
                kind=kind,
                horizon=horizon,
                ensemble_method=ensemble_method,
                model_params=base_params,
                include_individual=False,
            )
            final_prediction, final_weights, final_validation_errors, used_validation = (
                _fit_final_ensemble(
                    training,
                    test,
                    features,
                    ensemble_models,
                    kind=kind,
                    horizon=horizon,
                    config=config,
                    method=ensemble_method,
                )
            )
        else:
            walk_forward = walk_forward_evaluate_extended(
                features.loc[development.index],
                target.loc[development.index],
                walk_config,
                kind=kind,
                model=model,
                horizon=horizon,
                model_params=params,
            )
            fitted = fit_model(
                model,
                training[features.columns],
                training["target"],
                classification=classification,
                **params,
            )
            final_prediction = np.asarray(
                predict_model(fitted, test[features.columns]), dtype=float
            )
    except ValueError as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "eligible_count": int(len(common)),
            "development_count": int(len(development)),
            "final_test_count": int(len(test)),
            "feature_complete_count": feature_complete_count,
            "target_complete_count": target_complete_count,
            "joint_complete_count": joined_complete_count,
        }

    actual = test["target"].to_numpy(dtype=float)
    raw_metrics = metric_for_kind(kind, actual, final_prediction)
    prior_horizon_return = (
        pd.to_numeric(prices["close"], errors="coerce")
        .pct_change(periods=horizon, fill_method=None)
        .reindex(test.index)
        .to_numpy(dtype=float)
    )
    if classification:
        training_prevalence = float(training["target"].mean())
        baselines = {
            "training_prevalence": np.full(len(test), training_prevalence),
            "neutral_probability": np.full(len(test), 0.5),
            "last_observed_direction": (prior_horizon_return > 0).astype(float),
        }
    else:
        baselines = {
            "zero_return": np.zeros(len(test)),
            "historical_mean_return": np.full(len(test), float(training["target"].mean())),
            "last_observed_horizon_return": prior_horizon_return,
        }
    baseline_metrics = {
        name: metric_for_kind(kind, actual, prediction)
        for name, prediction in baselines.items()
    }
    test_details: dict[str, Any] = {
        "period": {
            "start": test.index[0],
            "end": test.index[-1],
            "training_end": training.index[-1],
        },
        "sample_count": int(len(test)),
        "training_sample_count": int(len(training)),
        "metrics": raw_metrics,
        "baselines": baseline_metrics,
    }
    if ensemble:
        test_details["ensemble_weights"] = final_weights
        test_details["inner_validation_errors"] = final_validation_errors
        test_details["weights_selected_on_validation"] = used_validation
    if {"high", "low"} <= set(prices.columns):
        regimes = classify_market_regimes(prices)
        regime_groups = {}
        labels = regimes["regime"].reindex(test.index)
        for label in sorted(labels.dropna().unique()):
            mask = labels.to_numpy() == label
            regime_groups[str(label)] = {
                "sample_count": int(mask.sum()),
                "metrics": metric_for_kind(kind, actual[mask], final_prediction[mask]),
            }
        test_details["by_asset_regime"] = regime_groups
        test_details["regime_context"] = (
            "asset-local regime labels from causal historical price/ADX/volatility indicators; "
            "not a broad-market index regime"
        )

    fold_summaries = []
    naive_fold_metrics = []
    for fold in walk_forward["folds"]:
        actual_fold = fold["actual"].to_numpy(dtype=float)
        past_return = (
            pd.to_numeric(prices["close"], errors="coerce")
            .pct_change(periods=horizon, fill_method=None)
            .reindex(fold["actual"].index)
            .to_numpy(dtype=float)
        )
        naive_prediction = (past_return > 0).astype(float) if classification else past_return
        naive_fold_metrics.append(metric_for_kind(kind, actual_fold, naive_prediction))
        fold_summaries.append({
            "train_start": fold["train_start"],
            "train_end": fold["train_end"],
            "test_start": fold["test_start"],
            "test_end": fold["test_end"],
            "training_sample_count": fold["train_count"],
            "test_sample_count": fold["test_count"],
            "metrics": fold["metrics"],
        })
    validation_actual = pd.concat([fold["actual"] for fold in walk_forward["folds"]]).to_numpy(dtype=float)
    validation_prediction = pd.concat(
        [fold["prediction"] for fold in walk_forward["folds"]]
    ).to_numpy(dtype=float)
    walk_forward["aggregate"]["sample_count"] = int(len(validation_actual))
    uncertainty = None
    calibration = None
    if classification:
        validation_probability = np.clip(validation_prediction, 1e-12, 1 - 1e-12)
        calibration = {
            "validation": calibration_curve(validation_actual, validation_probability),
            "final_test": calibration_curve(actual, np.clip(final_prediction, 0, 1)),
            "method": "raw probabilities; no final-test calibration",
        }
        if len(np.unique(validation_actual)) == 2:
            calibrator = fit_platt_calibration(validation_actual, validation_probability)
            calibrated = apply_platt_calibration(calibrator, final_prediction)
            calibration["validation_fitted_platt"] = calibrator
            calibration["final_test_calibrated_metrics"] = metric_for_kind(
                kind, actual, calibrated
            )
    else:
        residuals = validation_actual - validation_prediction
        residual_quantile = residual_quantiles(validation_actual, validation_prediction, 0.8)
        lower = final_prediction + residual_quantile["lower"]
        upper = final_prediction + residual_quantile["upper"]
        uncertainty = {
            "method": "empirical residual quantiles from prior walk-forward predictions",
            "nominal_coverage": 0.8,
            "validation_residual_count": int(len(residuals)),
            "validation_residual_mean": float(np.mean(residuals)),
            "validation_residual_median": float(np.median(residuals)),
            "validation_residual_std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None,
            "validation_residual_min": float(np.min(residuals)),
            "validation_residual_max": float(np.max(residuals)),
            "final_test_coverage": interval_coverage(actual, lower, upper),
            "final_test_mean_width": float(np.mean(upper - lower)),
            "residual_quantiles": residual_quantile,
        }

    warnings = []
    if len(test) < 30:
        warnings.append("Final test has fewer than 30 observations; metrics have high sampling uncertainty.")
    if len(validation_actual) < 30:
        warnings.append("Walk-forward validation has fewer than 30 predictions; uncertainty estimates are weak.")
    return {
        "status": "evaluated",
        "model_params": params,
        "data_availability": {
            "feature_complete_count": feature_complete_count,
            "target_complete_count": target_complete_count,
            "joint_complete_count": joined_complete_count,
            "eligible_count": int(len(common)),
            "excluded_for_features_or_targets": int(len(prices) - joined_complete_count),
            "excluded_by_point_in_time_membership": int(joined_complete_count - len(common)),
        },
        "model_limitations": _model_limitations(model, kind),
        "feature_columns": list(features.columns),
        "training_period": {"start": training.index[0], "end": training.index[-1]},
        "walk_forward": {
            "folds": fold_summaries,
            "aggregate": walk_forward["aggregate"],
            "out_of_sample_sample_count": int(len(validation_actual)),
            "aggregation": "unweighted arithmetic mean of chronological fold metrics",
            "naive_last_fold_average": _metric_mean(naive_fold_metrics),
        },
        "final_test": test_details,
        "uncertainty": uncertainty,
        "calibration": calibration,
        "warnings": warnings,
    }


def _model_limitations(model: str, kind: str) -> list[str]:
    if model.startswith("ensemble_"):
        limitations = [
            (
                "Weighted-mean weights use validation data within training; mean and median are unweighted. "
                "The final test does not select ensemble weights."
            ),
            "An ensemble inherits the limitations and calibration behavior of its base models.",
        ]
        if kind == "direction":
            limitations.append("Direction classification does not estimate return magnitude.")
        return limitations
    limitations = {
        "ridge": ["Linear response assumption; regularization strength is not tuned on the final test."],
        "linear": ["Ordinary least squares can be unstable with correlated features and small samples."],
        "logistic": ["Binary direction probabilities only; requires both classes in each training fold."],
        "random_forest": ["Small deterministic NumPy forest; no native missing-value handling or calibrated probabilities."],
        "gradient_boosting": ["Shallow-tree boosting is deterministic and un-tuned; probabilities may require calibration."],
    }[model]
    if kind == "direction":
        limitations.append("Direction classification does not estimate return magnitude.")
    return limitations


def evaluate_asset_forecasts(
    prices: pd.DataFrame,
    asset: str,
    market: str,
    *,
    config: ForecastEvaluationConfig | None = None,
    provenance: Mapping[str, Any] | None = None,
    universe: PointInTimeUniverse | None = None,
) -> dict[str, Any]:
    """Evaluate every applicable model over each horizon, reserving a final holdout."""
    config = config or ForecastEvaluationConfig()
    if not isinstance(prices, pd.DataFrame) or prices.empty or "close" not in prices:
        raise ValueError("prices must be a non-empty OHLCV DataFrame with close")
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates \
            or not prices.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique and sorted")
    profile = get_market_profile(market)
    asset = str(asset).strip().upper()
    if infer_market(asset).market != profile.market:
        raise ValueError(f"asset {asset!r} does not match the {profile.market} market profile")
    if universe is not None and not isinstance(universe, PointInTimeUniverse):
        raise ValueError("universe must be a PointInTimeUniverse")
    if universe is not None and not universe.records:
        raise ValueError(f"{universe.name} has no verified point-in-time constituent records")

    features = make_features(prices, config.feature_config)
    eligible = _eligible_dates(prices.index, asset, universe)
    requested_models = config.models
    results: dict[str, Any] = {}
    active_models: set[str] = set()
    for target_kind in config.targets:
        applicable = CLASSIFICATION_MODELS if target_kind == "direction" else REGRESSION_MODELS
        selected_models = [model for model in applicable if requested_models is None or model in requested_models]
        selected_ensembles = (
            [_ensemble_name(method) for method in FORECAST_ENSEMBLES]
            if config.include_ensembles else []
        )
        if not selected_models and not selected_ensembles:
            continue
        active_models.update(selected_models)
        active_models.update(selected_ensembles)
        results[target_kind] = {}
        target_models = {}
        for horizon in config.horizons:
            target = make_targets(prices, horizon=horizon, kind=target_kind)
            target_models[str(horizon)] = {}
            for model in selected_models:
                target_models[str(horizon)][model] = _evaluate_model(
                    prices,
                    features,
                    target,
                    eligible,
                    asset=asset,
                    model=model,
                    kind=target_kind,
                    horizon=int(horizon),
                    config=config,
                )
            for model in selected_ensembles:
                target_models[str(horizon)][model] = _evaluate_model(
                    prices,
                    features,
                    target,
                    eligible,
                    asset=asset,
                    model=model,
                    kind=target_kind,
                    horizon=int(horizon),
                    config=config,
                    base_models=selected_models,
                )
        results[target_kind] = target_models

    manifest = dict(provenance or {})
    classification = str(manifest.get("data_classification", "user-supplied dataset; not independently verified"))
    report = {
        "schema_version": "1",
        "report_type": "StockForge Comprehensive Forecasting Evaluation",
        "market": profile.market,
        "currency": profile.currency,
        "asset": asset,
        "exchange": exchange_from_symbol(asset),
        "dataset": {
            "fingerprint_sha256": fingerprint_dataset(prices),
            "start": prices.index[0],
            "end": prices.index[-1],
            "row_count": int(len(prices)),
            "columns": list(prices.columns),
            "classification": classification,
            "provenance": manifest,
            "constituent_universe": (
                None if universe is None else {
                    "name": universe.name,
                    "source": universe.source,
                    "coverage": universe.coverage,
                    "membership_filter": "point-in-time; features retain pre-membership causal history",
                }
            ),
        },
        "configuration": {
            **asdict(config),
            "feature_config": asdict(config.feature_config),
            "models": requested_models or {
                target: list(
                    REGRESSION_MODELS if target == "return" else CLASSIFICATION_MODELS
                )
                for target in config.targets
            },
            "include_ensembles": config.include_ensembles,
            "ensemble_methods": list(FORECAST_ENSEMBLES) if config.include_ensembles else [],
            "resolved_model_params": {
                model: _model_parameters(config, model)
                for model in dict.fromkeys((*REGRESSION_MODELS, *CLASSIFICATION_MODELS))
                if model in active_models
            },
            "target_models": {
                target: [
                    model for model in (
                        REGRESSION_MODELS if target == "return" else CLASSIFICATION_MODELS
                    )
                    if model in active_models
                ] + (
                    [_ensemble_name(method) for method in FORECAST_ENSEMBLES]
                    if config.include_ensembles else []
                )
                for target in config.targets
            },
            "final_test_policy": (
                "final eligible rows held out; development rows whose target overlaps the "
                "holdout are embargoed; per-candidate final metrics are calculated only after "
                "training, never used for fit, calibration, parameter selection, or ensemble weighting"
            ),
        },
        "results": results,
        "limitations": [
            "Forecast evaluation is research only and is not connected to trading signals or orders.",
            "A selected asset is not an index universe; universe results require verified point-in-time membership records.",
            "Provider revisions, survivorship, delistings and corporate-action completeness depend on supplied data provenance.",
            "No profitability or future-performance claim is made.",
        ],
    }
    canonical = json.dumps(_safe(report), sort_keys=True, separators=(",", ":"), allow_nan=False)
    report["reproducibility"] = {
        "evaluation_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "seed": config.seed,
        "generated_at": None,
    }
    report["unified_report"] = normalize_report(report)
    return _safe(report)


def evaluate_multi_market_forecasts(
    market_prices: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    config: ForecastEvaluationConfig | None = None,
    provenance: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    universes: Mapping[str, PointInTimeUniverse] | None = None,
) -> dict[str, Any]:
    """Evaluate supplied assets separately under India and US market profiles."""
    config = config or ForecastEvaluationConfig()
    markets: dict[str, Any] = {}
    for market, assets in market_prices.items():
        profile = get_market_profile(market)
        if not isinstance(assets, Mapping) or not assets:
            raise ValueError(f"{profile.market} requires at least one explicitly supplied asset dataset")
        markets[profile.market] = {}
        for asset, prices in assets.items():
            universe = (universes or {}).get(asset) or (universes or {}).get(profile.market)
            markets[profile.market][str(asset).upper()] = evaluate_asset_forecasts(
                prices,
                asset,
                profile.market,
                config=config,
                provenance=((provenance or {}).get(profile.market, {}).get(asset, {})),
                universe=universe,
            )
    report = {
        "schema_version": "1",
        "report_type": "StockForge Multi-Market Forecasting Evaluation",
        "markets": markets,
        "limitations": [
            "Markets are evaluated independently in native currency; metrics are not pooled across markets.",
            "Reports do not imply point-in-time index coverage unless verified universe records are supplied.",
            "No profitability or future-performance claim is made.",
        ],
    }
    canonical = json.dumps(_safe(report), sort_keys=True, separators=(",", ":"), allow_nan=False)
    report["reproducibility"] = {
        "evaluation_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "generated_at": None,
    }
    report["unified_report"] = normalize_report(report)
    return _safe(report)


def evaluate_named_universe(
    prices_by_asset: Mapping[str, pd.DataFrame],
    universe_name: str,
    market: str,
    *,
    config: ForecastEvaluationConfig | None = None,
    provenance: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate assets selected by verified named-universe membership."""
    key = str(universe_name).strip().lower()
    if key not in INDEX_UNIVERSES:
        raise ValueError(f"unknown point-in-time universe {universe_name!r}")
    universe = INDEX_UNIVERSES[key]
    if not universe.records:
        raise ValueError(
            f"{universe.name} has no verified historical constituent records; "
            "supply an authoritative PointInTimeUniverse instead of current constituents"
        )
    profile = get_market_profile(market)
    selected = {
        asset: frame for asset, frame in prices_by_asset.items()
        if any(record.ticker.strip().upper() == str(asset).upper() for record in universe.records)
    }
    if not selected:
        raise ValueError(f"no supplied prices match point-in-time universe {universe.name}")
    return evaluate_multi_market_forecasts(
        {profile.market: selected},
        config=config,
        provenance={profile.market: dict(provenance or {})},
        universes={profile.market: universe},
    )


def export_forecasting_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Export a stable JSON or Markdown forecasting report."""
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    output = Path(path)
    suffix = output.suffix.lower()
    if suffix and suffix not in {".json", ".md", ".markdown"}:
        raise ValueError("report path must use .json, .md, or .markdown")
    output.parent.mkdir(parents=True, exist_ok=True)
    normalized = _safe(report)
    if suffix in {".md", ".markdown"}:
        lines = [
            f"# {report.get('report_type', 'StockForge Forecasting Evaluation')}",
            "",
            f"- Market: {report.get('market', 'multiple')}",
            f"- Asset: {report.get('asset', 'multiple')}",
            f"- Evaluation ID: {(report.get('reproducibility') or {}).get('evaluation_id', 'not available')}",
            "",
            "## Complete report payload",
            "",
            "```json",
            json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False),
            "```",
            "",
        ]
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        output.write_text(
            json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return output.resolve()
