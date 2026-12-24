import numpy as np
import pandas as pd
import pytest

from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    chronological_split,
    classification_metrics,
    fit_logistic,
    fit_ridge,
    make_features,
    make_targets,
    predict_logistic,
    predict_ridge,
    regression_metrics,
    walk_forward_evaluate,
)


def synthetic_prices(n=300, seed=5):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    index = pd.bdate_range("2020-01-01", periods=n)
    high = close * (1 + rng.uniform(0.001, 0.02, n))
    low = close * (1 - rng.uniform(0.001, 0.02, n))
    volume = rng.integers(1000, 5000, n)
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": volume},
                        index=index)


def test_feature_and_target_construction_is_historical_only():
    prices = synthetic_prices()
    features = make_features(prices)
    target = make_targets(prices, horizon=1, kind="return")
    assert "return_lag_1" in features
    assert "atr_14" in features
    assert features.index.equals(prices.index)
    assert pd.isna(target.iloc[-1])
    assert target.iloc[-2] == pytest.approx(prices["close"].iloc[-1] / prices["close"].iloc[-2] - 1)
    for horizon in (1, 5, 10, 20):
        future_return = make_targets(prices, horizon=horizon, kind="return")
        assert future_return.iloc[0] == pytest.approx(
            prices["close"].iloc[horizon] / prices["close"].iloc[0] - 1
        )
        assert future_return.iloc[-horizon:].isna().all()


def test_features_at_t_ignore_future_bars_and_volatility_target_uses_next_horizon():
    prices = synthetic_prices(40)
    features = make_features(prices)
    altered = prices.copy()
    altered.iloc[30:, altered.columns.get_loc("close")] *= 2
    altered.iloc[30:, altered.columns.get_loc("high")] *= 2
    altered_features = make_features(altered)
    pd.testing.assert_series_equal(features.iloc[29], altered_features.iloc[29])

    prices = pd.DataFrame(
        {"close": [100.0, 110.0, 99.0, 108.0]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    one_period = make_targets(prices, horizon=1, kind="volatility")
    two_period = make_targets(prices, horizon=2, kind="volatility")
    assert one_period.iloc[0] == pytest.approx(0.10)
    assert two_period.iloc[0] == pytest.approx(np.std([0.10, -0.10], ddof=1))
    assert pd.isna(two_period.iloc[-2])


def test_target_and_feature_validation_reject_bad_inputs():
    prices = synthetic_prices().iloc[:10]
    with pytest.raises(ValueError, match="horizon"):
        make_targets(prices, horizon=0)
    with pytest.raises(ValueError, match="rolling_windows"):
        make_features(prices, FeatureConfig(rolling_windows=(1,)))
    bad = prices.copy()
    bad.iloc[3, bad.columns.get_loc("close")] = np.inf
    with pytest.raises(ValueError, match="finite"):
        make_features(bad)


def test_chronological_split_and_walk_forward_have_no_overlap_between_train_test():
    index = pd.date_range("2024-01-01", periods=100)
    train, validation, test = chronological_split(index, 40, 10, 5)
    assert len(train) == 40 and len(validation) == 5 and len(test) == 10
    assert train[-1] < validation[0] and validation[-1] < test[0]
    with pytest.raises(ValueError, match="insufficient"):
        chronological_split(index[:20], 15, 10, 5)


def test_ridge_fit_is_reproducible_and_produces_finite_predictions():
    prices = synthetic_prices()
    features = make_features(prices).iloc[30:-1]
    target = make_targets(prices).loc[features.index]
    a = fit_ridge(features, target, alpha=2.0)
    b = fit_ridge(features, target, alpha=2.0)
    np.testing.assert_allclose(a["coef"], b["coef"])
    complete_features = features.dropna()
    predictions = predict_ridge(a, complete_features)
    metrics = regression_metrics(target.reindex(complete_features.index).to_numpy(), predictions)
    assert np.isfinite(predictions).all()
    assert {
        "mae", "rmse", "r2", "forecast_bias", "directional_accuracy",
        "prediction_actual_correlation", "sample_count",
    } <= set(metrics)


def test_logistic_fit_and_classification_metrics():
    rng = np.random.default_rng(3)
    features = pd.DataFrame({"x": rng.normal(size=200)})
    target = pd.Series((features["x"].to_numpy() + rng.normal(0, 0.5, 200) > 0).astype(float),
                       index=features.index)
    model = fit_logistic(features, target)
    probabilities = predict_logistic(model, features)
    metrics = classification_metrics(target.to_numpy(), probabilities)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert metrics["brier_score"] >= 0
    assert metrics["roc_auc"] is not None
    assert 0 <= metrics["calibration_ece"] <= 1
    assert metrics["sample_count"] == len(target)
    one_class_metrics = classification_metrics(np.zeros(4), np.full(4, 0.1))
    assert one_class_metrics["balanced_accuracy"] is None
    assert one_class_metrics["roc_auc"] is None
    assert one_class_metrics["confusion_matrix"] == [[4, 0], [0, 0]]
    tied_auc = classification_metrics(
        np.array([0, 1, 1, 0]),
        np.array([0.1, 0.4, 0.4, 0.9]),
    )
    assert tied_auc["roc_auc"] == pytest.approx(0.5)
    perfect = classification_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
    )
    assert perfect["precision"] == pytest.approx(1.0)
    assert perfect["recall"] == pytest.approx(1.0)
    assert perfect["specificity"] == pytest.approx(1.0)
    assert perfect["f1"] == pytest.approx(1.0)
    assert perfect["confusion_matrix"] == [[2, 0], [0, 2]]
    with pytest.raises(ValueError, match="binary labels"):
        classification_metrics(np.full(4, 2), np.full(4, 0.1))


def test_undefined_regression_metrics_remain_none_for_constant_samples():
    metrics = regression_metrics([1.0, 1.0], [1.0, 1.0])
    assert metrics["r2"] is None
    assert metrics["prediction_actual_correlation"] is None
    assert metrics["forecast_bias"] == 0.0
    assert metrics["directional_accuracy"] == 1.0


def test_walk_forward_evaluation_is_chronological_and_reports_baseline_shape():
    prices = synthetic_prices(260)
    features = make_features(prices)
    target = make_targets(prices)
    config = WalkForwardConfig(train_size=120, test_size=20, expanding=True, embargo=1)
    result = walk_forward_evaluate(features, target, config, kind="return")
    assert result["folds"]
    assert {
        "mae", "rmse", "baseline_zero_mae", "baseline_zero_rmse",
        "baseline_train_mean_mae", "baseline_train_mean_rmse",
    } <= set(result["aggregate"])
    for fold in result["folds"]:
        assert fold["test_start"] <= fold["test_end"]
        assert (fold["test_start"] - fold["train_end"]).days > 0


def test_walk_forward_purges_horizon_labels_and_enforces_model_target_pairing():
    prices = synthetic_prices(260)
    features = make_features(prices)
    target = make_targets(prices, horizon=5, kind="return")
    config = WalkForwardConfig(train_size=100, test_size=20, embargo=5)
    result = walk_forward_evaluate(features, target, config, kind="return", horizon=5)
    assert (result["folds"][0]["test_start"] - result["folds"][0]["train_end"]).days >= 5
    with pytest.raises(ValueError, match="embargo"):
        walk_forward_evaluate(
            features, target,
            WalkForwardConfig(train_size=100, test_size=20, embargo=1),
            kind="return", horizon=5,
        )
    with pytest.raises(ValueError, match="Logistic requires"):
        walk_forward_evaluate(
            features, target,
            WalkForwardConfig(train_size=100, test_size=20, embargo=5),
            kind="direction", model="ridge", horizon=5,
        )


def test_missing_and_insufficient_data_fail_clearly():
    prices = synthetic_prices(20)
    features = make_features(prices)
    target = make_targets(prices)
    with pytest.raises(ValueError, match="insufficient"):
        walk_forward_evaluate(
            features, target,
            WalkForwardConfig(train_size=100, test_size=20, embargo=1),
        )
