"""Rolling model performance, calibration and distribution-shift monitoring."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, t, ttest_ind

from research.forecasting_models import calibration_curve


def _aligned_series(actual, prediction):
    a = pd.Series(actual, dtype=float)
    p = pd.Series(prediction, dtype=float)
    if isinstance(actual, pd.Series) and isinstance(prediction, pd.Series):
        joined = pd.concat([a.rename("actual"), p.rename("prediction")], axis=1, join="inner").dropna()
        if not joined.index.is_monotonic_increasing:
            joined = joined.sort_index()
        return joined["actual"], joined["prediction"]
    if len(a) != len(p):
        raise ValueError("actual and prediction lengths must match")
    index = pd.RangeIndex(len(a))
    return pd.Series(a.to_numpy(), index=index), pd.Series(p.to_numpy(), index=index)


def rolling_performance(
    actual,
    prediction,
    *,
    kind: str = "regression",
    window: int = 20,
) -> pd.DataFrame:
    """Rolling forecast error metrics for regression or probability classification."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    a, p = _aligned_series(actual, prediction)
    joined = pd.concat([a.rename("actual"), p.rename("prediction")], axis=1).dropna()
    if joined.empty or not np.isfinite(joined.to_numpy(dtype=float)).all():
        raise ValueError("actual and prediction must be finite and non-empty")
    classification = kind in {"direction", "classification"}
    if classification:
        values = joined["actual"].to_numpy(dtype=float)
        probabilities = joined["prediction"].to_numpy(dtype=float)
        if not np.isin(values, [0.0, 1.0]).all():
            raise ValueError("classification actual values must be binary labels")
        if (probabilities < 0).any() or (probabilities > 1).any():
            raise ValueError("classification predictions must be probabilities in [0, 1]")
        clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
        frame = pd.DataFrame({
            "brier_score": (probabilities - values) ** 2,
            "log_loss": -(values * np.log(clipped) + (1 - values) * np.log1p(-clipped)),
            "correct": ((probabilities >= 0.5) == (values == 1.0)).astype(float),
        }, index=joined.index)
        rolling = pd.DataFrame({
            "brier_score": frame["brier_score"].rolling(int(window), min_periods=int(window)).mean(),
            "log_loss": frame["log_loss"].rolling(int(window), min_periods=int(window)).mean(),
            "accuracy": frame["correct"].rolling(int(window), min_periods=int(window)).mean(),
        }, index=joined.index)
        return rolling
    errors = joined["prediction"] - joined["actual"]
    absolute = errors.abs()
    frame = pd.DataFrame({
        "absolute_error": absolute,
        "squared_error": errors ** 2,
        "bias": errors,
    }, index=joined.index)
    rolling = pd.DataFrame({
        "mae": frame["absolute_error"].rolling(int(window), min_periods=int(window)).mean(),
        "rmse": np.sqrt(frame["squared_error"].rolling(int(window), min_periods=int(window)).mean()),
        "bias": frame["bias"].rolling(int(window), min_periods=int(window)).mean(),
    }, index=joined.index)
    return rolling


def performance_degradation_test(
    actual,
    prediction,
    *,
    kind: str = "regression",
    window: int = 20,
    min_observations: int = 20,
    alpha: float = 0.05,
    relative_increase: float = 0.25,
) -> dict[str, Any]:
    """Test whether recent errors are significantly worse than earlier errors.

    Requires both a Welch one-sided t-test p-value below ``alpha`` and a relative increase
    above ``relative_increase`` so ordinary noise does not raise alerts.
    """
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must be between zero and one")
    if not math.isfinite(float(relative_increase)) or float(relative_increase) < 0:
        raise ValueError("relative_increase must be finite and nonnegative")
    a, p = _aligned_series(actual, prediction)
    joined = pd.concat([a.rename("actual"), p.rename("prediction")], axis=1).dropna()
    if len(joined) < int(min_observations) + int(window):
        return {
            "available": False,
            "degraded": False,
            "reason": "insufficient observations for baseline and recent windows",
            "observations": int(len(joined)),
        }
    classification = kind in {"direction", "classification"}
    if classification:
        if not np.isin(joined["actual"].to_numpy(), [0.0, 1.0]).all():
            raise ValueError("classification actual values must be binary labels")
        if (joined["prediction"] < 0).any() or (joined["prediction"] > 1).any():
            raise ValueError("classification predictions must be probabilities")
        errors = (joined["prediction"] - joined["actual"]).abs().to_numpy()
        error_name = "absolute_probability_error"
    else:
        errors = (joined["prediction"] - joined["actual"]).abs().to_numpy()
        error_name = "absolute_error"
    recent = errors[-int(window):]
    baseline = errors[:-int(window)]
    if len(baseline) < int(min_observations):
        return {"available": False, "degraded": False,
                "reason": "not enough baseline observations", "observations": int(len(joined))}
    baseline_mean = float(np.mean(baseline))
    recent_mean = float(np.mean(recent))
    recent_variance = float(np.var(recent, ddof=1))
    baseline_variance = float(np.var(baseline, ddof=1))
    if recent_variance == 0 and baseline_variance == 0:
        p_value = 1.0
    elif recent_variance == 0 or baseline_variance == 0:
        # Welch's statistic is defined when only one sample variance is zero,
        # but scipy warns while computing moments for the constant sample.
        recent_component = recent_variance / len(recent)
        baseline_component = baseline_variance / len(baseline)
        standard_error_squared = recent_component + baseline_component
        difference = recent_mean - baseline_mean
        if standard_error_squared == 0:
            p_value = 0.0 if difference > 0 else 1.0
        else:
            degrees_of_freedom = standard_error_squared**2 / (
                recent_component**2 / (len(recent) - 1)
                + baseline_component**2 / (len(baseline) - 1)
            )
            statistic = difference / math.sqrt(standard_error_squared)
            p_value = float(t.sf(statistic, degrees_of_freedom))
    else:
        test = ttest_ind(recent, baseline, equal_var=False, alternative="greater")
        p_value = float(test.pvalue) if math.isfinite(float(test.pvalue)) else 1.0
    relative_change = (
        (recent_mean - baseline_mean) / baseline_mean
        if baseline_mean > 1e-15 else None
    )
    significant = bool(p_value < float(alpha))
    large_enough = bool(
        recent_mean > baseline_mean * (1 + float(relative_increase)) if baseline_mean > 1e-15
        else recent_mean > 1e-12
    )
    return {
        "available": True,
        "degraded": bool(significant and large_enough),
        "error_metric": error_name,
        "baseline_mean_error": baseline_mean,
        "recent_mean_error": recent_mean,
        "relative_change": relative_change,
        "p_value": p_value,
        "alpha": float(alpha),
        "significant": significant,
        "effect_threshold": float(relative_increase),
        "large_enough_effect": large_enough,
        "window": int(window),
        "baseline_observations": int(len(baseline)),
        "note": "One-sided Welch test on absolute errors; alerts require significance and effect size.",
    }


def calibration_degradation(actual, probabilities, *, min_observations: int = 10) -> dict[str, Any]:
    """Compare first-half and second-half probability calibration."""
    a, p = _aligned_series(actual, probabilities)
    joined = pd.concat([a.rename("actual"), p.rename("prediction")], axis=1).dropna()
    if len(joined) < 2 * int(min_observations):
        return {"available": False, "reason": "insufficient observations", "observations": int(len(joined))}
    midpoint = len(joined) // 2
    first = calibration_curve(joined["actual"].iloc[:midpoint], joined["prediction"].iloc[:midpoint])
    second = calibration_curve(joined["actual"].iloc[midpoint:], joined["prediction"].iloc[midpoint:])
    return {
        "available": True,
        "first_half": {
            "brier_score": first["brier_score"],
            "log_loss": first["log_loss"],
            "expected_calibration_error": first["expected_calibration_error"],
        },
        "second_half": {
            "brier_score": second["brier_score"],
            "log_loss": second["log_loss"],
            "expected_calibration_error": second["expected_calibration_error"],
        },
        "change": {
            "brier_score": second["brier_score"] - first["brier_score"],
            "log_loss": second["log_loss"] - first["log_loss"],
            "expected_calibration_error": second["expected_calibration_error"] - first["expected_calibration_error"],
        },
        "note": "Positive changes indicate worse calibration in the later half of the sample.",
    }


def distribution_shift(reference, current, *, bins: int = 10, psi_threshold: float = 0.2,
                       alpha: float = 0.05) -> dict[str, Any]:
    """Population stability index plus a two-sample Kolmogorov-Smirnov test.

    An alert requires both a KS p-value below ``alpha`` and PSI above ``psi_threshold``.
    """
    ref = np.asarray(reference, dtype=float).reshape(-1)
    cur = np.asarray(current, dtype=float).reshape(-1)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return {"available": False, "reason": "need at least ten finite observations per sample",
                "alert": False}
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    if not 0 < float(alpha) < 1 or float(psi_threshold) < 0:
        raise ValueError("alpha and psi_threshold are invalid")
    edges = np.quantile(ref, np.linspace(0, 1, int(bins) + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return {"available": False, "reason": "reference distribution has no variation", "alert": False,
                "psi": 0.0, "ks_p_value": 1.0}
    edges[0] = -np.inf
    edges[-1] = np.inf
    reference_counts, _ = np.histogram(ref, bins=edges)
    current_counts, _ = np.histogram(cur, bins=edges)
    reference_share = np.clip(reference_counts / max(1, len(ref)), 1e-6, None)
    current_share = np.clip(current_counts / max(1, len(cur)), 1e-6, None)
    psi = float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))
    ks = ks_2samp(ref, cur)
    p_value = float(ks.pvalue) if math.isfinite(float(ks.pvalue)) else 1.0
    return {
        "available": True,
        "psi": psi,
        "psi_threshold": float(psi_threshold),
        "ks_statistic": float(ks.statistic),
        "ks_p_value": p_value,
        "alpha": float(alpha),
        "significant": bool(p_value < float(alpha)),
        "alert": bool(psi > float(psi_threshold) and p_value < float(alpha)),
        "reference_observations": int(len(ref)),
        "current_observations": int(len(cur)),
    }


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, **kwargs) -> dict[str, Any]:
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise ValueError("reference and current features must be DataFrames")
    common = sorted(set(reference.columns).intersection(current.columns))
    if not common:
        raise ValueError("reference and current features share no columns")
    features = {}
    alerts = []
    for column in common:
        result = distribution_shift(
            reference[column].to_numpy(dtype=float), current[column].to_numpy(dtype=float), **kwargs,
        )
        features[column] = result
        if result.get("alert"):
            alerts.append(column)
    return {"features": features, "alerts": alerts}


def monitor_model(
    records: Sequence[Mapping[str, Any]],
    *,
    kind: str = "regression",
    window: int = 20,
    alpha: float = 0.05,
    relative_increase: float = 0.25,
    feature_reference: pd.DataFrame | None = None,
    feature_current: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Summarise evaluated forecast history into rolling metrics and justified alerts."""
    rows = []
    for record in records:
        actual = record.get("actual_value")
        if actual is None:
            continue
        if kind in {"direction", "classification"}:
            prediction = record.get("predicted_probability")
            if prediction is None:
                prediction = record.get("predicted_value")
        else:
            prediction = record.get("predicted_value")
            if prediction is None and record.get("target") == "price":
                prediction = record.get("predicted_price")
        if prediction is None:
            continue
        rows.append({
            "timestamp": record.get("prediction_timestamp") or record.get("created_at"),
            "actual": float(actual),
            "prediction": float(prediction),
        })
    if not rows:
        return {"available": False, "reason": "no evaluated predictions with numeric values",
                "alerts": []}
    frame = pd.DataFrame(rows)
    if frame["timestamp"].notna().all():
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.sort_values("timestamp").reset_index(drop=True)
    actual = pd.Series(frame["actual"].to_numpy(), index=pd.RangeIndex(len(frame)))
    prediction = pd.Series(frame["prediction"].to_numpy(), index=pd.RangeIndex(len(frame)))
    rolling_kind = "classification" if kind in {"direction", "classification"} else "regression"
    rolling = rolling_performance(actual, prediction, kind=rolling_kind, window=window)
    latest = rolling.dropna(how="all").tail(1)
    latest_metrics = {}
    if len(latest):
        latest_metrics = {
            key: float(value) for key, value in latest.iloc[0].items() if pd.notna(value)
        }
    degradation = performance_degradation_test(
        actual, prediction, kind=rolling_kind, window=window,
        alpha=alpha, relative_increase=relative_increase,
    )
    alerts = []
    if degradation.get("degraded"):
        alerts.append({
            "type": "performance_degradation",
            "severity": "warning",
            "description": "recent forecast errors are significantly and materially worse than baseline",
            "p_value": degradation["p_value"],
            "relative_change": degradation["relative_change"],
        })
    result: dict[str, Any] = {
        "available": True,
        "observations": int(len(frame)),
        "kind": rolling_kind,
        "latest_rolling_metrics": latest_metrics,
        "performance_degradation": degradation,
        "rolling": [
            {"index": int(index), **{key: float(value) for key, value in row.items() if pd.notna(value)}}
            for index, row in rolling.iterrows()
        ],
        "alerts": alerts,
    }
    if rolling_kind == "classification":
        calibration = calibration_degradation(actual, prediction)
        result["calibration_degradation"] = calibration
        if calibration.get("available"):
            change = calibration["change"]
            if change["brier_score"] > 0.05 and calibration["second_half"]["brier_score"] > 1.25 * calibration["first_half"]["brier_score"]:
                alerts.append({
                    "type": "calibration_degradation",
                    "severity": "warning",
                    "description": "probability calibration worsened in the later sample",
                    "brier_change": change["brier_score"],
                })
    midpoint = len(prediction) // 2
    if midpoint >= 10:
        prediction_shift = distribution_shift(
            prediction.to_numpy()[:midpoint], prediction.to_numpy()[midpoint:]
        )
        prediction_shift["comparison"] = "first half vs second half of prediction history"
        result["prediction_distribution"] = prediction_shift
        if prediction_shift.get("alert"):
            alerts.append({
                "type": "prediction_distribution_change",
                "severity": "info",
                "description": "prediction distribution shifted between earlier and later observations",
                "psi": prediction_shift["psi"],
                "ks_p_value": prediction_shift["ks_p_value"],
            })
    else:
        result["prediction_distribution"] = {
            "available": False, "reason": "need at least twenty predictions", "alert": False,
        }
    if feature_reference is not None and feature_current is not None:
        drift = feature_drift(feature_reference, feature_current, alpha=alpha)
        result["feature_drift"] = drift
        for column in drift["alerts"]:
            alerts.append({
                "type": "feature_drift",
                "severity": "warning",
                "description": f"feature distribution shifted for {column}",
                "feature": column,
                "psi": drift["features"][column]["psi"],
                "ks_p_value": drift["features"][column]["ks_p_value"],
            })
    result["note"] = "Alerts require statistical significance and an effect-size threshold; they are descriptive."
    return result
