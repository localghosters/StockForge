"""Interpretable, chronological predictive modelling primitives."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from strategies.indicators import adx as calculate_adx
from strategies.indicators import macd as calculate_macd
from strategies.indicators import rsi as calculate_rsi


@dataclass(frozen=True)
class FeatureConfig:
    return_lags: tuple = (1, 2, 5)
    rolling_windows: tuple = (5, 20)
    volume_lag: int = 0
    include_technical_indicators: bool = True
    regime_lookback: int = 252
    regime_min_periods: int = 60


@dataclass(frozen=True)
class WalkForwardConfig:
    train_size: int
    test_size: int
    expanding: bool = True
    embargo: int = 0

    def __post_init__(self):
        if isinstance(self.train_size, bool) or self.train_size < 2:
            raise ValueError("train_size must be an integer >= 2")
        if isinstance(self.test_size, bool) or self.test_size < 1:
            raise ValueError("test_size must be a positive integer")
        if isinstance(self.embargo, bool) or self.embargo < 0:
            raise ValueError("embargo must be a nonnegative integer")


def _finite_frame(prices):
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if prices.index.hasnans or prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique, non-missing and sorted")
    if "close" not in prices:
        raise ValueError("prices must contain a close column")
    close = pd.to_numeric(prices["close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        raise ValueError("close prices must be finite and positive")
    return prices.copy()


def make_features(prices, config=None):
    """Create features available at each row's close, without future observations."""
    prices = _finite_frame(prices)
    config = config or FeatureConfig()
    close = pd.to_numeric(prices["close"], errors="coerce").astype(float)
    returns = close.pct_change(fill_method=None)
    features = pd.DataFrame(index=prices.index)

    for lag in config.return_lags:
        if isinstance(lag, bool) or int(lag) != lag or lag < 1:
            raise ValueError("return_lags must contain positive integers")
        features[f"return_lag_{lag}"] = returns.shift(lag - 1)
    for window in config.rolling_windows:
        if isinstance(window, bool) or int(window) != window or window < 2:
            raise ValueError("rolling_windows must contain integers >= 2")
        features[f"return_mean_{window}"] = returns.rolling(window).mean()
        features[f"volatility_{window}"] = returns.rolling(window).std(ddof=1)
        features[f"momentum_{window}"] = close.pct_change(window)
    if "high" in prices and "low" in prices:
        high = pd.to_numeric(prices["high"], errors="coerce")
        low = pd.to_numeric(prices["low"], errors="coerce")
        previous_close = close.shift(1)
        tr = pd.concat([
            (high - low).abs(),
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ], axis=1).max(axis=1)
        features["atr_14"] = tr.rolling(14).mean()
    if "volume" in prices:
        if isinstance(config.volume_lag, bool) or config.volume_lag < 0:
            raise ValueError("volume_lag must be a nonnegative integer")
        volume = pd.to_numeric(prices["volume"], errors="coerce")
        features["volume_lag"] = volume.shift(config.volume_lag)
        features["volume_change_lag"] = volume.pct_change(fill_method=None).shift(config.volume_lag)
        volume_average = volume.rolling(20, min_periods=5).mean()
        features["volume_to_mean_20"] = volume / volume_average
    if not isinstance(config.include_technical_indicators, bool):
        raise ValueError("include_technical_indicators must be a boolean")
    if config.include_technical_indicators:
        if ("high" in prices) and ("low" in prices):
            high = pd.to_numeric(prices["high"], errors="coerce")
            low = pd.to_numeric(prices["low"], errors="coerce")
            ohlc = pd.DataFrame({"high": high, "low": low, "close": close}, index=prices.index)
            features["atr_14_relative"] = tr.rolling(14).mean() / close
            features["adx_14"] = calculate_adx(ohlc, window=14)
            features["regime_trending"] = (features["adx_14"] >= 25.0).astype(float)
        features["rsi_14"] = calculate_rsi(close, window=14) / 100.0
        macd_line, macd_signal = calculate_macd(close)
        features["macd_relative"] = macd_line / close
        features["macd_signal_relative"] = macd_signal / close
        for window in (20, 50):
            average = close.rolling(window).mean()
            features[f"moving_average_distance_{window}"] = close / average - 1.0
        regime_lookback = config.regime_lookback
        regime_min_periods = config.regime_min_periods
        if (isinstance(regime_lookback, bool) or not isinstance(regime_lookback, (int, np.integer))
                or regime_lookback < 2):
            raise ValueError("regime_lookback must be an integer >= 2")
        if (isinstance(regime_min_periods, bool)
                or not isinstance(regime_min_periods, (int, np.integer))
                or not 2 <= regime_min_periods <= regime_lookback):
            raise ValueError("regime_min_periods must be between 2 and regime_lookback")
        realized_volatility = returns.rolling(20).std(ddof=1)
        volatility_threshold = realized_volatility.rolling(
            regime_lookback, min_periods=min(regime_min_periods, len(prices))
        ).quantile(0.8).shift(1)
        features["regime_high_volatility"] = (
            realized_volatility > volatility_threshold
        ).where(volatility_threshold.notna()).astype(float)
    return features.replace([np.inf, -np.inf], np.nan)


def make_targets(prices, horizon=1, kind="return"):
    """Create future return, direction or realized-volatility targets."""
    prices = _finite_frame(prices)
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    close = pd.to_numeric(prices["close"], errors="coerce").astype(float)
    kind = str(kind).strip().lower()
    if kind in {"return", "returns"}:
        target = close.shift(-horizon) / close - 1
    elif kind in {"direction", "classification"}:
        target = (close.shift(-horizon) > close).astype(float)
        target.iloc[-horizon:] = np.nan
    elif kind in {"price", "future_price"}:
        target = close.shift(-horizon)
    elif kind in {"volatility", "realized_volatility"}:
        returns = close.pct_change(fill_method=None)
        forward_returns = pd.concat(
            [returns.shift(-step).rename(step) for step in range(1, horizon + 1)],
            axis=1,
        )
        if horizon == 1:
            target = forward_returns.iloc[:, 0].abs()
        else:
            target = forward_returns.std(axis=1, ddof=1)
            target.iloc[-horizon:] = np.nan
    else:
        raise ValueError("unknown target kind; choose return, direction, price or volatility")
    return target.replace([np.inf, -np.inf], np.nan)


def chronological_split(index, train_size, test_size, validation_size=0):
    """Return non-overlapping chronological train, validation and test slices."""
    if not isinstance(index, pd.Index) or len(index) == 0:
        raise ValueError("index must be a non-empty pandas Index")
    sizes = (train_size, test_size, validation_size)
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in sizes):
        raise ValueError("train, validation and test sizes must be integers")
    train_size, test_size, validation_size = map(int, sizes)
    if train_size < 2 or test_size < 1 or validation_size < 0:
        raise ValueError("require train_size >= 2, test_size >= 1 and validation_size >= 0")
    required = train_size + validation_size + test_size
    if len(index) < required:
        raise ValueError(f"insufficient chronological observations: need {required}, got {len(index)}")
    train_end = train_size
    validation_end = train_end + validation_size
    test_end = validation_end + test_size
    return (
        index[:train_end],
        index[train_end:validation_end] if validation_size else index[:0],
        index[validation_end:test_end],
    )


def walk_forward_splits(index, config):
    """Yield train/test slices separated by a target-maturity embargo."""
    if not isinstance(config, WalkForwardConfig):
        raise ValueError("config must be a WalkForwardConfig")
    if not isinstance(index, pd.Index) or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("walk-forward index must be unique and sorted")
    start = 0
    while True:
        train_end = start + config.train_size
        test_start = train_end + config.embargo
        test_end = test_start + config.test_size
        if test_end > len(index):
            break
        train = index[:train_end] if config.expanding else index[start:train_end]
        yield train, index[test_start:test_end]
        start += config.test_size


def _prepare_xy(features, target):
    if not isinstance(features, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError("features must be a DataFrame and target must be a Series")
    if features.empty or features.columns.has_duplicates:
        raise ValueError("features must be non-empty with unique columns")
    if features.index.has_duplicates or target.index.has_duplicates:
        raise ValueError("feature and target indices must be unique")
    try:
        numeric_features = features.apply(pd.to_numeric, errors="raise")
        numeric_target = pd.to_numeric(target, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("model inputs must be numeric") from exc
    frame = numeric_features.join(numeric_target.rename("target"), how="inner")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError("no observations remain after missing-feature and target handling")
    x = frame[features.columns].to_numpy(dtype=float)
    y = frame["target"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("model inputs must be finite")
    return x, y


def fit_ridge(features, target, alpha=1.0):
    """Fit standardized ridge regression; means/scales come only from supplied rows."""
    x, y = _prepare_xy(features, target)
    if len(x) < 2:
        raise ValueError("ridge regression requires at least two observations")
    if not math.isfinite(float(alpha)) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    penalties = np.eye(z.shape[1])
    penalties[0, 0] = 0.0
    gram = z.T @ z + float(alpha) * penalties
    try:
        coef = np.linalg.solve(gram, z.T @ y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("ridge fit could not solve the regularized system") from exc
    if not np.isfinite(coef).all():
        raise ValueError("ridge fit produced non-finite coefficients")
    return {"mean": mean, "scale": scale, "coef": coef, "kind": "ridge"}


def predict_ridge(model, features):
    x = features.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    z = np.column_stack([np.ones(len(x)), (x - model["mean"]) / model["scale"]])
    return z @ model["coef"]


def fit_logistic(features, target, alpha=1e-4):
    """Fit deterministic L2-regularized logistic regression by convex optimization."""
    x, y = _prepare_xy(features, target)
    if len(x) < 2:
        raise ValueError("logistic regression requires at least two observations")
    if not np.isfinite(float(alpha)) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not np.isin(y, [0.0, 1.0]).all() or len(np.unique(y)) != 2:
        raise ValueError("logistic regression requires both binary target classes 0 and 1")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    penalty = np.ones(z.shape[1])
    penalty[0] = 0.0

    def objective(coef):
        logits = z @ coef
        loss = np.logaddexp(0.0, logits) - y * logits
        value = float(loss.mean() + 0.5 * alpha * np.dot(penalty * coef, coef))
        gradient = z.T @ (expit(logits) - y) / len(y) + alpha * penalty * coef
        return value, gradient

    result = minimize(
        objective,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"logistic optimization failed: {result.message}")
    return {"mean": mean, "scale": scale, "coef": result.x, "kind": "logistic"}


def predict_logistic(model, features):
    x = features.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("features contain non-finite values")
    z = np.column_stack([np.ones(len(x)), (x - model["mean"]) / model["scale"]])
    return expit(z @ model["coef"])


def regression_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("actual and predicted values must be non-empty and aligned")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metrics require finite values")
    errors = actual - predicted
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    if not math.isfinite(mae) or not math.isfinite(rmse):
        raise ValueError("regression metric exceeds numeric range")
    actual_variance = float(np.sum((actual - np.mean(actual)) ** 2))
    r_squared = (
        float(1.0 - np.sum(errors ** 2) / actual_variance)
        if actual_variance > 0 else None
    )
    correlation = (
        float(np.corrcoef(actual, predicted)[0, 1])
        if len(actual) >= 2 and np.std(actual) > 0 and np.std(predicted) > 0 else None
    )
    directional_accuracy = (
        float(np.mean(np.sign(actual) == np.sign(predicted)))
        if len(actual) else None
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r_squared,
        "forecast_bias": float(np.mean(predicted - actual)),
        "directional_accuracy": directional_accuracy,
        "prediction_actual_correlation": correlation,
        "sample_count": int(len(actual)),
    }


def _roc_auc(actual, probabilities):
    positive = actual == 1
    n_positive = int(positive.sum())
    n_negative = int(len(actual) - n_positive)
    if not n_positive or not n_negative:
        return None
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    ranks = np.empty(len(probabilities), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_probabilities[end] == sorted_probabilities[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[positive].sum())
    return float((positive_rank_sum - n_positive * (n_positive + 1) / 2)
                 / (n_positive * n_negative))


def classification_metrics(actual, probabilities):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(actual) != len(probabilities) or len(actual) == 0:
        raise ValueError("actual and probability values must be non-empty and aligned")
    if not np.isfinite(actual).all() or not np.isin(actual, [0.0, 1.0]).all():
        raise ValueError("classification actual values must be finite binary labels")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite and between zero and one")
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)
    predicted = (probabilities >= 0.5).astype(float)
    accuracy = float(np.mean(predicted == actual))
    present_classes = np.unique(actual)
    recalls = [float(np.mean(predicted[actual == label] == label)) for label in present_classes]
    balanced = float(np.mean(recalls)) if len(present_classes) == 2 else None
    log_loss = float(-np.mean(actual * np.log(probabilities) + (1 - actual) * np.log1p(-probabilities)))
    brier = float(np.mean((probabilities - actual) ** 2))
    calibration_errors = []
    for bin_index in range(10):
        lower = bin_index / 10
        upper = (bin_index + 1) / 10
        mask = (
            (probabilities >= lower) & (probabilities < upper)
            if upper < 1.0 else (probabilities >= lower) & (probabilities <= upper)
        )
        if mask.any():
            calibration_errors.append(
                (int(mask.sum()), abs(float(probabilities[mask].mean() - actual[mask].mean())))
            )
    ece = float(sum(count * error for count, error in calibration_errors) / len(actual))
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    precision = float(tp / (tp + fp)) if tp + fp else None
    recall = float(tp / (tp + fn)) if tp + fn else None
    specificity = float(tn / (tn + fp)) if tn + fp else None
    f1 = float(2 * precision * recall / (precision + recall)) if (
        precision is not None and recall is not None and precision + recall > 0
    ) else None
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "log_loss": log_loss,
        "brier_score": brier,
        "roc_auc": _roc_auc(actual, probabilities),
        "calibration_ece": ece,
        "calibration_mce": max((error for _, error in calibration_errors), default=0.0),
        "sample_count": int(len(actual)),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def walk_forward_evaluate(features, target, config, kind="return", model="ridge",
                          alpha=1.0, horizon=1):
    """Evaluate fold-local models only on later test rows; purge immature training labels."""
    if not isinstance(config, WalkForwardConfig):
        raise ValueError("config must be a WalkForwardConfig")
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if config.embargo < horizon:
        raise ValueError("embargo must be at least the target horizon to prevent label leakage")
    if kind not in {"return", "volatility", "direction", "classification"}:
        raise ValueError("kind must be return, volatility or direction")
    if model not in {"ridge", "logistic"}:
        raise ValueError("model must be ridge or logistic")
    classification = kind in {"direction", "classification"}
    if (model == "logistic") != classification:
        raise ValueError("Logistic requires direction targets; Ridge requires return or volatility targets")
    if not isinstance(features, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError("features must be a DataFrame and target must be a Series")
    if features.index.has_duplicates or target.index.has_duplicates:
        raise ValueError("feature and target indices must be unique")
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
    for train, test in walk_forward_splits(common.index, config):
        train_features = x_features.loc[train]
        train_target = y.loc[train]
        test_features = x_features.loc[test]
        test_target = y.loc[test]
        if model == "logistic":
            fitted = fit_logistic(train_features, train_target, alpha=alpha)
            prediction = predict_logistic(fitted, test_features)
            metrics = classification_metrics(test_target.to_numpy(), prediction)
            train_prevalence = float(train_target.mean())
            baseline = classification_metrics(
                test_target.to_numpy(),
                np.full(len(test_target), train_prevalence),
            )
        else:
            fitted = fit_ridge(train_features, train_target, alpha=alpha)
            prediction = predict_ridge(fitted, test_features)
            metrics = regression_metrics(test_target.to_numpy(), prediction)
            zero = np.zeros(len(test_target))
            train_mean = np.full(len(test_target), float(train_target.mean()))
            baseline = {
                **{f"zero_{k}": v for k, v in regression_metrics(test_target.to_numpy(), zero).items()},
                **{f"train_mean_{k}": v for k, v in regression_metrics(test_target.to_numpy(), train_mean).items()},
            }
        metrics = {**metrics, **{f"baseline_{name}": value for name, value in baseline.items()}}
        folds.append({
            "train_end": train[-1],
            "test_start": test[0],
            "test_end": test[-1],
            "actual": test_target,
            "prediction": pd.Series(prediction, index=test, name="prediction"),
            "metrics": metrics,
        })
    if not folds:
        raise ValueError("walk-forward configuration produced no test folds")
    names = sorted({
        name
        for fold in folds
        for name, value in fold["metrics"].items()
        if value is not None and isinstance(value, (int, float, np.integer, np.floating))
    })
    aggregate = {
        name: float(np.mean([fold["metrics"][name] for fold in folds if fold["metrics"].get(name) is not None]))
        for name in names
    }
    return {"folds": folds, "aggregate": aggregate, "kind": kind, "model": model}
