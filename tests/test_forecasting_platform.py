import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from backtesting.engine import run_backtest
from portfolio.intelligence import (
    risk_decomposition,
    scenario_analysis,
    stress_test,
    suggest_rebalance,
    worst_historical_window,
)
from research.explainability import (
    explain_prediction,
    feature_importance,
    linear_coefficient_importance,
    permutation_importance,
)
from research.forecast_store import ForecastStore
from research.forecasting import (
    TARGET_KINDS,
    generate_forecast,
    walk_forward_compare_models,
    walk_forward_ensemble_evaluate,
    walk_forward_evaluate_extended,
)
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
    interval_coverage,
    metric_for_kind,
    predict_model,
    prediction_interval,
    residual_quantiles,
    validation_weights,
)
from research.market_intelligence import (
    align_returns,
    beta_to_benchmark,
    classify_market_regimes,
    correlation_matrix,
    forecast_volatility_ewma,
    market_condition_summary,
    realized_volatility,
    regime_summary,
    relative_performance,
    rolling_correlation,
    rolling_volatility,
    volatility_clustering,
    volatility_regime,
)
from research.model_monitoring import (
    calibration_degradation,
    distribution_shift,
    feature_drift,
    monitor_model,
    performance_degradation_test,
    rolling_performance,
)
from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    make_features,
    make_targets,
    walk_forward_splits,
)
from research.reporting import (
    export_research_report,
    generate_research_report,
    render_markdown_report,
)


def synthetic_prices(n=360, seed=7, start="2021-01-01", drift=0.0004, vol=0.012):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, n))
    high = np.maximum.reduce([close, open_]) * (1 + rng.uniform(0.001, 0.01, n))
    low = np.minimum.reduce([close, open_]) * (1 - rng.uniform(0.001, 0.01, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1000, 5000, n),
        },
        index=index,
    ).rename_axis("date")


def append_future(prices, periods=8, seed=99):
    rng = np.random.default_rng(seed)
    future_index = pd.bdate_range(prices.index[-1] + pd.Timedelta(days=1), periods=periods)
    future_close = prices["close"].iloc[-1] * np.exp(
        np.cumsum(rng.normal(0.001, 0.008, periods))
    )
    future = pd.DataFrame(
        {
            "open": future_close,
            "high": future_close * 1.01,
            "low": future_close * 0.99,
            "close": future_close,
            "volume": 1000,
        },
        index=future_index,
    ).rename_axis("date")
    return pd.concat([prices, future])


def _run_module_cli(module, argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = module.main(argv)
    return code, buffer.getvalue()


def _write_csv(path: Path, prices: pd.DataFrame):
    frame = prices.reset_index()
    if "index" in frame.columns and "date" not in frame.columns:
        frame = frame.rename(columns={"index": "date"})
    frame.to_csv(path, index=False)


# ---------------------------------------------------------------- forecasting models


def test_all_forecast_models_fit_predict_and_are_deterministic():
    rng = np.random.default_rng(3)
    x = pd.DataFrame({
        "a": rng.normal(size=80),
        "b": rng.normal(size=80),
    })
    y = 2.0 * x["a"].to_numpy() - x["b"].to_numpy()
    labels = pd.Series((x["a"].to_numpy() > 0).astype(float), name="target")
    for name in REGRESSION_MODELS:
        first = fit_model(name, x, pd.Series(y), seed=11, n_estimators=5)
        second = fit_model(name, x, pd.Series(y), seed=11, n_estimators=5)
        assert first["model_name"] == name
        assert first["classification"] is False
        p1 = np.asarray(predict_model(first, x), dtype=float)
        p2 = np.asarray(predict_model(second, x), dtype=float)
        assert p1.shape == (80,)
        assert np.isfinite(p1).all()
        assert np.array_equal(p1, p2)
    exact = fit_model("linear", x, pd.Series(y))
    exact_ridge = fit_model("ridge", x, pd.Series(y), alpha=0.0)
    probe = pd.DataFrame({"a": [5.0], "b": [1.0]})
    assert float(predict_model(exact, probe)[0]) == pytest.approx(9.0, abs=1e-9)
    assert float(predict_model(exact_ridge, probe)[0]) == pytest.approx(9.0, abs=1e-9)
    for name in CLASSIFICATION_MODELS:
        first = fit_model(name, x, labels, classification=True, seed=5, n_estimators=5)
        second = fit_model(name, x, labels, classification=True, seed=5, n_estimators=5)
        prob = np.asarray(predict_model(first, x), dtype=float)
        assert np.array_equal(prob, np.asarray(predict_model(second, x), dtype=float))
        assert ((prob > 0) & (prob < 1)).all()
        assert float(np.mean((prob >= 0.5) == (labels.to_numpy() == 1))) >= 0.9
    assert float(predict_model(fit_model("logistic", x, labels, classification=True), probe)[0]) > 0.5
    with pytest.raises(ValueError, match="cannot fit a classification"):
        fit_model("ridge", x, labels, classification=True)
    with pytest.raises(ValueError, match="cannot fit a regression"):
        fit_model("magic", x, pd.Series(y))
    with pytest.raises(ValueError, match="binary"):
        fit_model("random_forest", x, pd.Series(y), classification=True)


def test_horizon_targets_and_price_return_conversions():
    index = pd.bdate_range("2024-01-01", periods=80)
    close = pd.Series(100 + np.arange(80, dtype=float), index=index)
    prices = pd.DataFrame({"close": close}, index=index)
    returns = make_targets(prices, horizon=5, kind="return")
    assert returns.iloc[0] == pytest.approx(105 / 100 - 1)
    assert returns.iloc[-5:].isna().all()
    price_target = make_targets(prices, horizon=5, kind="price")
    assert price_target.iloc[0] == pytest.approx(105.0)
    assert price_target.iloc[-5:].isna().all()
    direction = make_targets(prices, horizon=20, kind="direction")
    assert direction.iloc[0] == 1.0 and direction.iloc[-20:].isna().all()
    # constant percentage returns for volatility check
    geometric = pd.Series(100 * (1.01 ** np.arange(80)), index=index)
    vol_prices = pd.DataFrame({"close": geometric}, index=index)
    expected_forward = geometric.pct_change().iloc[1:6].std(ddof=1)
    vol_target = make_targets(vol_prices, horizon=5, kind="volatility")
    assert vol_target.iloc[0] == pytest.approx(expected_forward, rel=1e-10)
    assert vol_target.iloc[-5:].isna().all()
    single = make_targets(vol_prices, horizon=1, kind="volatility")
    assert single.iloc[0] == pytest.approx(abs(geometric.iloc[1] / geometric.iloc[0] - 1))
    with pytest.raises(ValueError, match="unknown target kind"):
        make_targets(prices, horizon=1, kind="banana")

    prices = synthetic_prices(n=330, seed=21)
    last_close = float(prices["close"].iloc[-1])
    for horizon in (1, 5, 20):
        details = generate_forecast(
            prices, "SYN", "ridge", "return", horizon=horizon,
            train_size=120, test_size=25,
        )
        record = details["prediction"]
        assert record["horizon"] == horizon
        assert record["information_cutoff"] == prices.index[-1].isoformat()
        assert record["prediction_timestamp"] == prices.index[-1].isoformat()
        assert record["status"] == "pending"
        assert record["predicted_price"] == pytest.approx(
            last_close * (1 + record["predicted_value"])
        )
        assert details["price_conversion"]["formula"] == "predicted_price = last_close * (1 + predicted_return)"
        assert details["price_conversion"]["lower_price"] == pytest.approx(
            last_close * (1 + details["interval"]["lower"])
        )
        assert details["interval"]["lower"] <= details["interval"]["upper"]
        fold_metrics = [fold["metrics"]["rmse"] for fold in details["folds"]]
        assert details["aggregate"]["rmse"] == pytest.approx(float(np.mean(fold_metrics)))

    price_details = generate_forecast(
        prices, "SYN", "linear", "price", horizon=5, train_size=120, test_size=25,
    )
    price_record = price_details["prediction"]
    assert price_record["predicted_price"] == pytest.approx(price_record["predicted_value"])
    last_close = float(prices["close"].iloc[-1])
    assert price_details["return_conversion"]["predicted_return"] == pytest.approx(
        price_record["predicted_value"] / last_close - 1
    )
    volatility_details = generate_forecast(
        prices, "SYN", "ridge", "volatility", horizon=5, train_size=120, test_size=25,
    )
    assert volatility_details["interval"]["annualized_prediction"] == pytest.approx(
        volatility_details["prediction"]["predicted_value"] * math.sqrt(252)
    )
    assert volatility_details["volatility_note"]
    direction_details = generate_forecast(
        prices, "SYN", "logistic", "direction", horizon=5, train_size=120, test_size=25,
    )
    direction_record = direction_details["prediction"]
    assert 0 < direction_record["predicted_probability"] < 1
    assert direction_record["predicted_direction"] == (
        "up" if direction_record["predicted_probability"] >= 0.5 else "down"
    )
    assert direction_details["calibration"]["validation_curve"]["expected_calibration_error"] >= 0
    assert direction_details["calibration"]["platt"] is not None
    assert direction_details["out_of_sample"]["actual"].nunique() <= 2
    with pytest.raises(ValueError, match="horizon"):
        generate_forecast(prices, "SYN", "ridge", "return", horizon=0)
    with pytest.raises(ValueError, match="cannot predict direction"):
        generate_forecast(prices, "SYN", "ridge", "direction", horizon=5, train_size=120, test_size=25)


def test_calibration_curve_metrics_platt_and_intervals_independently():
    actual = np.array([0, 1, 1, 0, 1], dtype=float)
    probabilities = np.array([0.1, 0.9, 0.8, 0.3, 0.6])
    curve = calibration_curve(actual, probabilities, bins=2)
    rows = curve["bins"]
    assert len(rows) == 2
    assert rows[0]["count"] == 2 and rows[0]["mean_predicted"] == pytest.approx(0.2)
    assert rows[0]["observed_frequency"] == pytest.approx(0.0)
    assert rows[1]["count"] == 3
    expected_ece = (2 / 5) * abs(0.0 - 0.2) + (3 / 5) * abs(1.0 - np.mean([0.9, 0.8, 0.6]))
    assert curve["expected_calibration_error"] == pytest.approx(expected_ece)
    assert curve["brier_score"] == pytest.approx(float(np.mean((probabilities - actual) ** 2)))
    expected_log_loss = -np.mean(actual * np.log(probabilities) + (1 - actual) * np.log(1 - probabilities))
    assert curve["log_loss"] == pytest.approx(expected_log_loss)
    with pytest.raises(ValueError, match="binary"):
        calibration_curve([0, 2], [0.2, 0.8])
    with pytest.raises(ValueError, match="between zero and one"):
        calibration_curve([0, 1], [0.2, 1.2])

    rng = np.random.default_rng(2)
    latent = rng.normal(0, 1.2, size=500)
    probs = 1 / (1 + np.exp(-latent))
    outcomes = (rng.uniform(size=500) < probs).astype(float)
    calibration = fit_platt_calibration(outcomes, probs)
    calibrated = apply_platt_calibration(calibration, probs)
    manual = 1 / (1 + np.exp(-(calibration["slope"] * np.log(probs / (1 - probs)) + calibration["intercept"])))
    assert np.allclose(calibrated, manual)
    assert ((calibrated > 0) & (calibrated < 1)).all()
    assert np.all(np.diff(calibrated[np.argsort(probs)]) >= -1e-12)
    with pytest.raises(ValueError, match="both classes"):
        fit_platt_calibration([0, 0, 0], [0.2, 0.3, 0.4])

    residuals_actual = np.array([1.0, 2.0, 4.0, 7.0, 10.0])
    residuals_pred = np.array([0.0, 3.0, 2.0, 8.0, 9.0])
    interval = residual_quantiles(residuals_actual, residuals_pred, coverage=0.6)
    expected_lower, expected_upper = np.quantile(
        residuals_actual - residuals_pred, [0.2, 0.8]
    )
    assert interval["lower"] == pytest.approx(expected_lower)
    assert interval["upper"] == pytest.approx(expected_upper)
    bounds = prediction_interval([5.0, 6.0], residuals_actual - residuals_pred, coverage=0.6)
    assert np.allclose(bounds["lower"], [5 + expected_lower, 6 + expected_lower])
    assert np.allclose(bounds["upper"], [5 + expected_upper, 6 + expected_upper])
    assert interval_coverage([1, 5, 9], [0, 4, 7], [2, 6, 8]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="lower"):
        interval_coverage([1], [2], [1])


def test_validation_weights_combine_and_disagreement_numerically():
    errors = {"a": 0.1, "b": 0.2, "c": 0.4}
    weights = validation_weights(errors)
    raw = np.array([10.0, 5.0, 2.5])
    expected = raw / raw.sum()
    assert [weights[key] for key in ("a", "b", "c")] == pytest.approx(expected)
    squared = validation_weights(errors, power=2.0)
    raw2 = np.array([100.0, 25.0, 6.25])
    assert [squared[key] for key in ("a", "b", "c")] == pytest.approx(raw2 / raw2.sum())
    capped = validation_weights({"a": 0.01, "b": 1.0, "c": 1.0}, max_weight=0.5)
    assert max(capped.values()) <= 0.5 + 1e-12
    assert sum(capped.values()) == pytest.approx(1.0)
    assert validation_weights({"a": 0.0, "b": 0.0}) == {"a": 0.5, "b": 0.5}
    with pytest.raises(ValueError, match="nonnegative"):
        validation_weights({"a": -1})
    with pytest.raises(ValueError, match="max_weight"):
        validation_weights({"a": 0.1, "b": 0.2}, max_weight=0.3)

    predictions = {"a": pd.Series([1.0, 2.0, 3.0]), "b": pd.Series([3.0, 2.0, 1.0])}
    combined = combine_predictions(predictions, {"a": 0.75, "b": 0.25}, "weighted_mean")
    assert np.allclose(combined.to_numpy(), [1.5, 2.0, 2.5])
    assert np.allclose(combine_predictions(predictions, method="mean").to_numpy(), [2.0, 2.0, 2.0])
    assert np.allclose(combine_predictions(predictions, method="median").to_numpy(), [2.0, 2.0, 2.0])
    disagreement = disagreement_summary(predictions)
    expected_std = np.mean([np.std([1.0, 3.0], ddof=0), np.std([2.0, 2.0], ddof=0), np.std([3.0, 1.0], ddof=0)])
    assert disagreement["mean_std"] == pytest.approx(expected_std)
    assert disagreement["mean_range"] == pytest.approx(4 / 3)
    with pytest.raises(ValueError, match="every model"):
        combine_predictions(predictions, {"a": 1.0})
    with pytest.raises(ValueError, match="at least two models"):
        disagreement_summary({"a": [1, 2]})


def test_walk_forward_chronology_embargo_and_ensemble_weights_do_not_use_test_data():
    prices = synthetic_prices(n=360, seed=5)
    features = make_features(prices, FeatureConfig())
    target = make_targets(prices, horizon=5, kind="return")
    config = WalkForwardConfig(train_size=120, test_size=25, expanding=True, embargo=5)
    splits = list(walk_forward_splits(features.join(target.rename("t"), how="inner").dropna().index, config))
    assert splits
    for train, test in splits:
        assert train.max() < test.min()
        positions = features.index.get_indexer([train.max(), test.min()])
        assert positions[1] - positions[0] >= 5
    result = walk_forward_evaluate_extended(
        features, target, config, kind="return", model="ridge", horizon=5,
    )
    assert len(result["folds"]) == len(splits)
    for fold in result["folds"]:
        assert fold["train_end"] < fold["test_start"]
        assert len(fold["actual"]) == 25
        assert fold["actual"].index.equals(fold["prediction"].index)
        assert fold["actual"].index.min() == fold["test_start"]
    expected_rmse = float(np.mean([fold["metrics"]["rmse"] for fold in result["folds"]]))
    assert result["aggregate"]["rmse"] == pytest.approx(expected_rmse)
    with pytest.raises(ValueError, match="embargo"):
        walk_forward_evaluate_extended(
            features, target,
            WalkForwardConfig(train_size=120, test_size=25, expanding=True, embargo=1),
            kind="return", model="ridge", horizon=5,
        )

    models = ["ridge", "random_forest"]
    params = {"random_forest": {"n_estimators": 5, "max_depth": 3}}
    base = walk_forward_ensemble_evaluate(
        features, target, config, models, kind="return", horizon=5,
        model_params=params, include_individual=True,
    )
    assert base["ensemble_method"] == "weighted_mean"
    assert all(set(entry["weights"]) == set(models) for entry in base["fold_weights"])
    for entry in base["fold_weights"]:
        assert sum(entry["weights"].values()) == pytest.approx(1.0)
        assert all(value >= 0 for value in entry["weights"].values())
    # perturb labels that are only ever in the final test fold
    last_test_start = base["folds"][-1]["test_start"]
    perturbed_target = target.copy()
    perturbed_target.loc[last_test_start:] = perturbed_target.loc[last_test_start:] + 5.0
    changed = walk_forward_ensemble_evaluate(
        features, perturbed_target, config, models, kind="return", horizon=5,
        model_params=params, include_individual=True,
    )
    assert changed["fold_weights"] == base["fold_weights"]
    assert changed["folds"][-1]["weights"] == base["folds"][-1]["weights"]
    assert "individual" in base
    assert base["individual"]["ridge"]["aggregate"]["rmse"] >= 0

    comparison = walk_forward_compare_models(
        features, make_targets(prices, horizon=1, kind="direction"),
        WalkForwardConfig(train_size=120, test_size=25, expanding=True, embargo=1),
        ["logistic", "random_forest"], kind="direction", horizon=1,
        model_params={"random_forest": {"n_estimators": 5, "max_depth": 3}},
    )
    assert comparison["ranking_metric"] == "brier_score"
    values = [row["value"] for row in comparison["ranking"]]
    assert values == sorted(values)
    assert {row["model"] for row in comparison["ranking"]} == {"logistic", "random_forest"}
    assert metric_for_kind("direction", [0, 1], [0.1, 0.9])["brier_score"] == pytest.approx(0.01)


def test_forecast_store_persistence_chronological_evaluation_and_summary(tmp_path):
    prices = synthetic_prices(n=320, seed=13)
    extended = append_future(prices, periods=8)
    db_path = tmp_path / "forecast.db"
    store = ForecastStore(db_path)
    details = generate_forecast(
        prices, "SYN", "ridge", "return", horizon=5, train_size=120, test_size=25,
        store=store, config_metadata={"test": True},
    )
    record = details["prediction"]
    stored = store.get(record["prediction_id"])
    assert stored is not None
    for field in (
        "prediction_id", "asset", "model", "model_version", "target", "horizon",
        "prediction_timestamp", "information_cutoff", "predicted_value",
        "predicted_price", "status", "created_at",
    ):
        assert stored[field] == record[field]
    assert stored["config"]["metadata"] == {"test": True}
    assert stored["config"]["walk_forward_aggregate"]["rmse"] == pytest.approx(
        details["aggregate"]["rmse"]
    )
    assert len(stored["features"]) == len(details["features_used"]) > 0
    assert store.list_predictions(asset="SYN", status="pending")[0]["prediction_id"] == record["prediction_id"]
    assert store.list_predictions(asset="OTHER") == []
    assert store.evaluate_pending("SYN", prices)["still_pending"] == 1
    assert store.get(record["prediction_id"])["status"] == "pending"
    result = store.evaluate_pending("SYN", extended)
    assert result["evaluated"] == 1 and result["still_pending"] == 0
    evaluated = store.get(record["prediction_id"])
    expected_actual = float(
        extended["close"].iloc[len(prices) + 4] / prices["close"].iloc[-1] - 1
    )
    assert evaluated["status"] == "evaluated"
    assert evaluated["actual_value"] == pytest.approx(expected_actual)
    assert evaluated["actual_timestamp"] == extended.index[len(prices) + 4].isoformat()
    assert evaluated["metrics"]["absolute_error"] == pytest.approx(
        abs(expected_actual - record["predicted_value"])
    )
    summary = store.evaluation_summary(asset="SYN", target="return")
    assert summary["available"] and summary["evaluated_predictions"] == 1
    entry = summary["by_target"]["return"]
    assert entry["mae"] == pytest.approx(abs(expected_actual - record["predicted_value"]))
    assert entry["directional_accuracy"] in (0.0, 1.0)
    assert entry["interval_coverage"] in (0.0, 1.0)
    assert entry["interval_observations"] == 1
    assert store.evaluation_summary(asset="MISSING")["available"] is False
    store.record(record)  # idempotent replace by prediction id
    assert len(store.list_predictions(asset="SYN")) == 1
    with pytest.raises(ValueError, match="required"):
        store.record({"prediction_id": "bad"})
    with pytest.raises(ValueError, match="target"):
        store.record({**record, "prediction_id": "x2", "target": "unknown"})

    # direct evaluation semantics for direction, price and volatility targets
    cutoff = prices.index[-31]
    position = prices.index.get_loc(cutoff)
    horizon = 5
    start_price = float(prices["close"].iloc[position])
    target_price = float(prices["close"].iloc[position + horizon])
    forward_returns = prices["close"].iloc[position: position + horizon + 1].pct_change().dropna()

    def make_record(identifier, target):
        return {
            "prediction_id": identifier,
            "asset": "SEM",
            "model": "ridge",
            "model_version": "v1",
            "target": target,
            "horizon": horizon,
            "prediction_timestamp": cutoff.isoformat(),
            "information_cutoff": cutoff.isoformat(),
            "predicted_value": 0.4 if target == "direction" else 1.0,
            "predicted_probability": 0.4 if target == "direction" else None,
            "created_at": "2024-01-01T00:00:00+00:00",
            "status": "pending",
        }

    for identifier, target in (("d1", "direction"), ("p1", "price"), ("v1", "volatility")):
        store.record(make_record(identifier, target))
    store.evaluate_pending("SEM", prices)
    direction_actual = store.get("d1")["actual_value"]
    assert direction_actual == (1.0 if target_price > start_price else 0.0)
    assert store.get("d1")["metrics"]["brier_score"] == pytest.approx((0.4 - direction_actual) ** 2)
    assert store.get("p1")["actual_value"] == pytest.approx(target_price)
    assert store.get("v1")["actual_value"] == pytest.approx(float(forward_returns.std(ddof=1)))


def test_forecast_cli_generate_history_evaluate_compare_and_errors(tmp_path):
    from research import forecasting_cli

    prices = synthetic_prices(n=340, seed=31)
    extended = append_future(prices, periods=8)
    csv_path = tmp_path / "prices.csv"
    extended_csv = tmp_path / "prices_extended.csv"
    _write_csv(csv_path, prices)
    _write_csv(extended_csv, extended)
    db_path = str(tmp_path / "cli_forecast.db")
    code, out = _run_module_cli(forecasting_cli, [
        "--db", db_path, "generate", "SYN", "--csv", str(csv_path), "--asset", "SYN",
        "--model", "ridge", "--target", "return", "--horizon", "5",
        "--train", "120", "--test", "25", "--json",
    ])
    assert code == 0, out
    payload = json.loads(out)
    assert payload["prediction"]["asset"] == "SYN"
    assert payload["prediction"]["horizon"] == 5
    assert payload["prediction"]["status"] == "pending"
    assert "price_conversion" in payload
    prediction_id = payload["prediction"]["prediction_id"]

    code, out = _run_module_cli(forecasting_cli, ["--db", db_path, "history", "--json"])
    assert code == 0
    history = json.loads(out)
    assert [row["prediction_id"] for row in history] == [prediction_id]
    code, out = _run_module_cli(forecasting_cli, ["--db", db_path, "history", "--status", "evaluated"])
    assert code == 0 and "No recorded predictions" in out

    code, out = _run_module_cli(forecasting_cli, [
        "--db", db_path, "evaluate", "--asset", "SYN", "--csv", str(csv_path), "--json",
    ])
    assert code == 0
    pending_payload = json.loads(out)
    assert pending_payload["available"] is False
    assert pending_payload["evaluation"]["still_pending"] == 1
    code, out = _run_module_cli(forecasting_cli, [
        "--db", db_path, "evaluate", "--asset", "SYN", "--csv", str(extended_csv), "--json",
    ])
    assert code == 0
    summary = json.loads(out)
    assert summary["available"] is True
    assert summary["evaluation"]["evaluated"] == 1
    assert summary["by_target"]["return"]["observations"] == 1

    code, out = _run_module_cli(forecasting_cli, [
        "compare", "SYN", "--csv", str(csv_path), "--asset", "SYN",
        "--models", "ridge,linear", "--target", "return", "--horizon", "1",
        "--train", "120", "--test", "25",
    ])
    assert code == 0, out
    assert "Model ranking by rmse" in out and "Ensemble (weighted_mean)" in out
    assert "Fold weights" in out and "Mean model disagreement" in out

    code, out = _run_module_cli(forecasting_cli, [
        "generate", "SYN", "--csv", str(csv_path), "--model", "ridge",
        "--target", "return", "--horizon", "0",
    ])
    assert code == 1 and "failed" in out.lower()
    code, out = _run_module_cli(forecasting_cli, [
        "generate", "SYN", "--csv", str(csv_path), "--model", "logistic",
        "--target", "return", "--horizon", "1",
    ])
    assert code == 1 and "failed" in out.lower()
    code, out = _run_module_cli(forecasting_cli, [
        "compare", "SYN", "--csv", str(csv_path), "--asset", "SYN",
        "--models", "ridge,ridge", "--target", "return",
    ])
    assert code == 1 and "unique" in out
    code, out = _run_module_cli(forecasting_cli, [
        "generate", "SYN", "--csv", str(tmp_path / "missing.csv"),
    ])
    assert code == 1 and "failed" in out.lower()


# ---------------------------------------------------------------- market intelligence


def test_regime_classification_rules_summary_and_validation():
    from strategies.indicators import adx, vol_rank

    prices = synthetic_prices(n=320, seed=4, drift=0.001, vol=0.008)
    regimes = classify_market_regimes(prices)
    assert len(regimes) == len(prices)
    for column in (
        "adx", "vol_rank", "regime", "rolling_volatility", "volatility_percentile",
        "volatility_regime", "trend_direction", "trend_condition", "regime_changed",
        "potential_transition",
    ):
        assert column in regimes.columns
    expected_adx = adx(prices)
    expected_rank = vol_rank(prices["close"])
    assert np.allclose(regimes["adx"].dropna(), expected_adx.dropna())
    assert np.allclose(regimes["vol_rank"].dropna(), expected_rank.dropna())
    warmup = expected_adx.isna() | expected_rank.isna()
    assert (regimes.loc[warmup, "regime"] == "WARMUP").all()
    valid = ~warmup
    expected = pd.Series("NEUTRAL", index=prices.index)
    expected[expected_adx >= 25.0] = "TREND"
    expected[expected_adx <= 20.0] = "RANGE"
    expected[expected_rank >= 0.8] = "CRISIS"
    expected[warmup] = "WARMUP"
    assert regimes["regime"].astype(str).tolist() == expected.astype(str).tolist()
    transition_expected = (regimes["regime"] != regimes["regime"].shift(1)).fillna(False) | (
        regimes["volatility_regime"] != regimes["volatility_regime"].shift(1)
    ).fillna(False)
    assert regimes["potential_transition"].astype(bool).tolist() == transition_expected.astype(bool).tolist()
    summary = regime_summary(regimes)
    assert summary["observations"] == len(prices)
    assert sum(summary["regime_counts"].values()) == len(prices)
    assert summary["regime_transitions"] == int(regimes["regime_changed"].sum())
    assert summary["current_regime"] == regimes["regime"].iloc[-1]
    assert "do not forecast" in summary["note"]
    with pytest.raises(ValueError, match="adx_range"):
        classify_market_regimes(prices, adx_trend=20, adx_range=25)
    with pytest.raises(ValueError, match="vol_cap"):
        classify_market_regimes(prices, vol_cap=1.5)
    with pytest.raises(ValueError, match="regime"):
        regime_summary(pd.DataFrame({"x": [1, 2]}))


def test_volatility_calculations_independent():
    returns = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01, 0.02, 0.012, -0.008, 0.004, 0.018])
    assert realized_volatility(returns) == pytest.approx(
        float(np.std(returns, ddof=1) * np.sqrt(252))
    )
    rolling = rolling_volatility(returns, window=3)
    manual = returns.rolling(3).std(ddof=1) * np.sqrt(252)
    assert np.allclose(rolling.dropna(), manual.dropna())
    regime_frame = volatility_regime(returns, window=3, lookback=4, high=0.8, low=0.2)
    assert set(regime_frame["volatility_regime"]) <= {"unknown", "high", "normal", "low"}
    valid = regime_frame["volatility_percentile"].dropna()
    assert ((regime_frame.loc[valid.index, "volatility_regime"] == "high") == (valid >= 0.8)).all()
    clustering = volatility_clustering(returns, lags=(1, 2))
    assert clustering["lags"]["1"]["return_autocorrelation"] == pytest.approx(
        returns.autocorr(lag=1)
    )
    assert clustering["lags"]["2"]["squared_return_autocorrelation"] == pytest.approx(
        (returns ** 2).autocorr(lag=2)
    )
    # EWMA recursive expectation starting from the first squared return
    decay = 0.9
    variance = returns.iloc[0] ** 2
    for value in returns.iloc[1:]:
        variance = decay * variance + (1 - decay) * value ** 2
    expected_daily = math.sqrt(variance)
    ewma = forecast_volatility_ewma(returns, decay=decay)
    assert ewma["daily_volatility"] == pytest.approx(expected_daily)
    assert ewma["annualized_volatility"] == pytest.approx(expected_daily * math.sqrt(252))
    assert ewma["observations"] == len(returns)
    with pytest.raises(ValueError, match="at least two"):
        realized_volatility([0.01])
    with pytest.raises(ValueError, match="window"):
        rolling_volatility(returns, window=1)
    with pytest.raises(ValueError, match="decay"):
        forecast_volatility_ewma(returns, decay=1.0)
    with pytest.raises(ValueError, match="at least ten"):
        volatility_clustering([0.01, 0.02])


def test_cross_asset_alignment_missing_data_correlation_rolling_beta_and_relative():
    dates = pd.bdate_range("2023-01-02", periods=30)
    returns_a = pd.Series(np.linspace(-0.02, 0.03, len(dates)), index=dates)
    returns_b = pd.Series(np.sin(np.arange(len(dates))) / 50, index=dates)
    prices_a = pd.DataFrame({"close": 100 * (1 + returns_a).cumprod()}, index=dates)
    missing_date = dates[10]
    prices_b = pd.DataFrame(
        {"close": 50 * (1 + returns_b).cumprod()}, index=dates.delete(10)
    )
    aligned = align_returns({"a": prices_a, "B": prices_b})
    assert list(aligned.columns) == ["A", "B"]
    assert missing_date not in aligned.index
    assert len(aligned) == len(dates) - 2  # first row is NaN returns for both assets
    expected_a = prices_a["close"].pct_change().loc[aligned.index]
    expected_b = prices_b["close"].pct_change().loc[aligned.index]
    assert np.allclose(aligned["A"], expected_a)
    assert np.allclose(aligned["B"], expected_b)
    matrix = correlation_matrix({"A": prices_a, "B": prices_b})
    assert matrix.loc["A", "B"] == pytest.approx(float(np.corrcoef(expected_a, expected_b)[0, 1]))
    rolling = rolling_correlation({"A": prices_a, "B": prices_b}, window=5)
    assert list(rolling.columns) == ["A-B"]
    manual_corr = expected_a.rolling(5).corr(expected_b)
    assert np.allclose(rolling["A-B"].dropna(), manual_corr.dropna())
    beta = beta_to_benchmark(expected_a, expected_b)
    assert beta == pytest.approx(float(np.cov(expected_a, expected_b, ddof=1)[0, 1] / np.var(expected_b, ddof=1)))
    relative = relative_performance({"A": prices_a, "B": prices_b}, "B", window=100)
    assert relative["benchmark"] == "B"
    entry = relative["assets"]["A"]
    assert entry["asset_return"] == pytest.approx(float((1 + expected_a).prod() - 1))
    assert entry["benchmark_return"] == pytest.approx(float((1 + expected_b).prod() - 1))
    assert entry["relative_return"] == pytest.approx(entry["asset_return"] - entry["benchmark_return"])
    assert entry["correlation"] == pytest.approx(float(expected_a.corr(expected_b)))
    assert entry["beta"] == pytest.approx(beta)
    with pytest.raises(ValueError, match="benchmark"):
        relative_performance({"A": prices_a}, "B")
    with pytest.raises(ValueError, match="at least two assets"):
        rolling_correlation({"A": prices_a}, window=5)
    with pytest.raises(ValueError, match="duplicate"):
        align_returns({"a": prices_a, "A": prices_a})
    bad = prices_a.copy()
    bad.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        align_returns({"A": bad})
    no_overlap = prices_a.copy()
    no_overlap.index = pd.bdate_range("2025-01-01", periods=len(no_overlap))
    with pytest.raises(ValueError, match="common"):
        align_returns({"A": prices_a, "B": no_overlap})


def test_market_condition_summary_reuses_data_quality_and_reports_disclaimer():
    prices_a = synthetic_prices(n=260, seed=8)
    prices_b = synthetic_prices(n=260, seed=9)
    prices_b.index = prices_b.index + pd.Timedelta(days=0)
    prices_by_asset = {"SYN": prices_a, "SPY": prices_b}
    forecast_summary = {"available": True, "evaluated_predictions": 2}
    summary = market_condition_summary(
        prices_by_asset, "SYN", benchmark="SPY", forecast_summary=forecast_summary,
    )
    assert summary["asset"] == "SYN"
    assert summary["as_of"] == prices_a.index[-1].isoformat()
    assert summary["data_status"]["observations"] == 260
    assert summary["recent_returns"]["5d"] == pytest.approx(
        prices_a["close"].iloc[-1] / prices_a["close"].iloc[-6] - 1
    )
    returns = prices_a["close"].pct_change().dropna()
    assert summary["volatility"]["annualized_realized"] == pytest.approx(
        realized_volatility(returns)
    )
    assert summary["volatility"]["regime"] in {"high", "normal", "low", "unknown"}
    assert summary["trend"]["regime"] == classify_market_regimes(prices_a)["regime"].iloc[-1]
    assert summary["regime"]["observations"] == 260
    assert summary["forecast_summary"] == forecast_summary
    assert summary["benchmark_comparison"]["observations"] == min(
        252, summary["correlation_context"]["aligned_observations"]
    )
    assert summary["correlation_context"]["aligned_observations"] > 0
    assert "not a guarantee" in summary["disclaimer"]
    assert isinstance(summary["warnings"], list)
    assert "correlation_context" in summary
    placeholder = market_condition_summary({"ONLY": prices_a}, "ONLY")
    assert placeholder["benchmark_comparison"] is None
    with pytest.raises(ValueError, match="not found"):
        market_condition_summary({"ONLY": prices_a}, "OTHER")


# ---------------------------------------------------------------- portfolio intelligence


def test_scenario_analysis_exact_contributions_and_validation():
    weights = {"A": 0.5, "B": 0.3}
    shocks = {"A": -0.2, "B": 0.1}
    result = scenario_analysis(weights, shocks, portfolio_value=100000.0)
    expected_return = 0.5 * -0.2 + 0.3 * 0.1
    assert result["portfolio_return"] == pytest.approx(expected_return)
    assert result["estimated_value_change"] == pytest.approx(100000 * expected_return)
    assert result["portfolio_value_after"] == pytest.approx(100000 * (1 + expected_return))
    assert result["potential_drawdown"] == pytest.approx(expected_return)
    contributions = result["asset_contributions"]
    assert contributions["A"]["return_contribution"] == pytest.approx(-0.1)
    assert contributions["A"]["value_change"] == pytest.approx(-10000.0)
    assert contributions["B"]["return_contribution"] == pytest.approx(0.03)
    assert result["exposure_before"]["gross_exposure"] == pytest.approx(0.8)
    assert result["exposure_before"]["cash_weight"] == pytest.approx(0.2)
    denominator = 1 + expected_return
    assert result["exposure_after"]["risky_weight_after"] == pytest.approx((0.5 * 0.8 + 0.3 * 1.1) / denominator)
    assert result["exposure_after"]["cash_weight_after"] == pytest.approx(0.2 / denominator)
    assert result["exposure_after"]["concentration_hhi_after"] == pytest.approx(
        (0.5 * 0.8 / denominator) ** 2 + (0.3 * 1.1 / denominator) ** 2
    )
    with pytest.raises(ValueError, match="non-empty mapping"):
        scenario_analysis(weights, {})
    with pytest.raises(ValueError, match="greater than -100%"):
        scenario_analysis(weights, {"A": -1.0})
    unheld_shock = scenario_analysis(weights, {"A": -0.1, "Z": -0.1})
    assert unheld_shock["asset_contributions"]["Z"]["weight"] == 0.0
    assert unheld_shock["asset_contributions"]["Z"]["value_change"] == 0.0
    with pytest.raises(ValueError, match="cannot sum"):
        scenario_analysis({"A": 0.7, "B": 0.5}, shocks)
    with pytest.raises(ValueError, match="nonnegative"):
        scenario_analysis({"A": -0.1}, shocks)
    with pytest.raises(ValueError, match="portfolio_value"):
        scenario_analysis(weights, shocks, portfolio_value=0)


def test_risk_decomposition_euler_contributions_correlations_and_independent_values():
    index = pd.bdate_range("2023-01-02", periods=80)
    t = np.arange(80)
    returns = pd.DataFrame({
        "A": 0.001 + 0.01 * np.sin(t / 3.0),
        "B": 0.0005 + 0.008 * np.cos(t / 5.0),
        "C": 0.0002 + 0.006 * np.sin(t / 7.0 + 0.5),
    }, index=index)
    weights = {"A": 0.5, "B": 0.3, "C": 0.1}
    result = risk_decomposition(returns, weights)
    assets = ["A", "B", "C"]
    w = np.array([0.5, 0.3, 0.1])
    covariance = returns[assets].cov().to_numpy() * 252
    sigma = math.sqrt(float(w @ covariance @ w))
    marginal = covariance @ w / sigma
    component = w * marginal
    pct = component / sigma
    rows = {row["asset"]: row for row in result["risk_contributions"]}
    assert result["portfolio"]["annualized_volatility"] == pytest.approx(sigma)
    assert result["portfolio"]["variance"] == pytest.approx(sigma ** 2)
    assert sum(row["component_risk_contribution"] for row in rows.values()) == pytest.approx(sigma)
    assert sum(row["component_risk_pct"] for row in rows.values()) == pytest.approx(1.0)
    for i, asset in enumerate(assets):
        assert rows[asset]["weight"] == pytest.approx(w[i])
        assert rows[asset]["annualized_volatility"] == pytest.approx(math.sqrt(covariance[i, i]))
        assert rows[asset]["marginal_risk_contribution"] == pytest.approx(marginal[i])
        assert rows[asset]["component_risk_contribution"] == pytest.approx(component[i])
        assert rows[asset]["component_risk_pct"] == pytest.approx(pct[i])
        assert rows[asset]["correlation_with_portfolio"] == pytest.approx(
            marginal[i] / math.sqrt(covariance[i, i])
        )
        assert rows[asset]["standalone_volatility_contribution"] == pytest.approx(
            w[i] * math.sqrt(covariance[i, i])
        )
        assert rows[asset]["correlation_adjustment"] == pytest.approx(
            component[i] - w[i] * math.sqrt(covariance[i, i])
        )
        assert np.isfinite(rows[asset]["risk_contribution_252d"])
    assert result["portfolio"]["concentration"]["concentration_hhi"] == pytest.approx(
        float((w ** 2).sum())
    )
    assert result["portfolio"]["concentration"]["cash_weight"] == pytest.approx(0.1)
    assert result["portfolio"]["concentration"]["effective_number_of_assets"] == pytest.approx(
        1 / float((w ** 2).sum())
    )
    assert "euler" in result["assumptions"]
    with pytest.raises(ValueError, match="missing for held assets"):
        risk_decomposition(returns, {"A": 0.5, "NOPE": 0.2})
    with pytest.raises(ValueError, match="unknown assets"):
        stress_test({"A": 0.5, "ZZZ": 0.2}, returns)
    with pytest.raises(ValueError, match="finite"):
        bad = returns.copy()
        bad.iloc[0, 0] = np.nan
        risk_decomposition(bad, weights)
    with pytest.raises(ValueError, match="sorted unique"):
        risk_decomposition(returns.iloc[::-1], weights)


def test_stress_testing_default_scenarios_custom_and_failures():
    index = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(12)
    returns = pd.DataFrame({
        "A": rng.normal(0.0, 0.01, 60),
        "B": rng.normal(0.0, 0.02, 60),
    }, index=index)
    weights = {"A": 0.4, "B": 0.4}
    result = stress_test(weights, returns, portfolio_value=50000.0)
    scenarios = {entry["name"]: entry for entry in result["scenarios"]}
    assert all(entry["status"] == "completed" for entry in result["scenarios"])
    assert {"broad_market_decline", "severe_market_decline", "volatility_doubles",
            "correlation_spike", "largest_holding_shock", "simultaneous_worst_history"} <= set(scenarios)
    assert scenarios["broad_market_decline"]["portfolio_return"] == pytest.approx(-0.10 * 0.8)
    assert scenarios["broad_market_decline"]["estimated_value_change"] == pytest.approx(-4000.0)
    assert scenarios["severe_market_decline"]["portfolio_return"] == pytest.approx(-0.20 * 0.8)
    assert scenarios["largest_holding_shock"]["portfolio_return"] == pytest.approx(-0.20 * 0.4)
    assert scenarios["volatility_doubles"]["portfolio_volatility_after"] == pytest.approx(
        2 * scenarios["volatility_doubles"]["portfolio_volatility_before"]
    )

    custom = stress_test(weights, returns, scenarios={
        "perfection": {"type": "correlation_spike", "shock": 1.0},
        "window": {"type": "historical_window", "start": index[10].isoformat(), "end": index[15].isoformat()},
        "bad": {"type": "unknown_kind"},
        "bad_vol": {"type": "volatility_shock", "multiplier": -1},
        "bad_window": {"type": "historical_window", "start": "2030-01-01", "end": "2030-02-01"},
    })
    custom_map = {entry["name"]: entry for entry in custom["scenarios"]}
    assert custom_map["perfection"]["portfolio_volatility_after"] == pytest.approx(
        0.4 * float(returns["A"].std(ddof=1) * math.sqrt(252))
        + 0.4 * float(returns["B"].std(ddof=1) * math.sqrt(252))
    )
    window_slice = returns.iloc[10:16]
    cumulative = (1 + window_slice).prod() - 1
    assert custom_map["window"]["status"] == "completed"
    assert custom_map["window"]["portfolio_return"] == pytest.approx(
        0.4 * cumulative["A"] + 0.4 * cumulative["B"]
    )
    assert custom_map["bad"]["status"] == "failed" and "unknown scenario type" in custom_map["bad"]["error"]
    assert custom_map["bad_vol"]["status"] == "failed"
    assert custom_map["bad_window"]["status"] == "failed"
    assert custom["portfolio"]["concentration"]["cash_weight"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="non-empty mapping"):
        stress_test(weights, returns, scenarios={})
    with pytest.raises(ValueError, match="unknown assets"):
        stress_test({"A": 0.5, "X": 0.1}, returns)


def test_worst_historical_window_matches_independent_bruteforce():
    index = pd.bdate_range("2024-01-01", periods=40)
    rng = np.random.default_rng(44)
    returns = pd.DataFrame({
        "A": rng.normal(0.0, 0.012, 40),
        "B": rng.normal(0.0, 0.01, 40),
    }, index=index)
    weights = {"A": 0.6, "B": 0.4}
    window = 7
    best = None
    for start in range(0, len(returns) - window + 1):
        period = returns.iloc[start:start + window]
        totals = (1 + period).prod() - 1
        total = 0.6 * totals["A"] + 0.4 * totals["B"]
        if best is None or total < best[0]:
            best = (total, start)
    expected_total, expected_start = best
    result = worst_historical_window(weights, returns, window=window, portfolio_value=200000.0)
    assert result["portfolio_return"] == pytest.approx(expected_total)
    assert result["start"] == index[expected_start].isoformat()
    assert result["end"] == index[expected_start + window - 1].isoformat()
    assert result["estimated_value_change"] == pytest.approx(200000.0 * expected_total)
    assert result["portfolio_value_after"] == pytest.approx(200000.0 * (1 + expected_total))
    assert result["window"] == window
    assert result["asset_contributions"]["A"]["shock"] == pytest.approx(
        float(((1 + returns["A"].iloc[expected_start:expected_start + window]).prod() - 1))
    )
    with pytest.raises(ValueError, match="not enough complete"):
        worst_historical_window(weights, returns, window=100)


def test_rebalancing_constraints_costs_thresholds_and_risk_comparison():
    current = {"A": 0.5, "B": 0.5}
    target = {"A": 0.7, "B": 0.3}
    result = suggest_rebalance(
        current, target, fee_rate=0.001, min_trade_fraction=0.01, portfolio_value=100000.0,
    )
    assert result["proposed_weights"] == pytest.approx({"A": 0.7, "B": 0.3})
    assert result["turnover"] == pytest.approx(0.4)
    assert result["estimated_cost"] == pytest.approx(40.0)
    assert result["estimated_cost_fraction"] == pytest.approx(0.0004)
    trades = {trade["asset"]: trade for trade in result["trades"]}
    assert trades["A"]["action"] == "buy" and trades["A"]["trade_weight"] == pytest.approx(0.2)
    assert trades["A"]["estimated_cost"] == pytest.approx(20.0)
    assert trades["B"]["action"] == "sell" and trades["B"]["trade_value"] == pytest.approx(-20000.0)
    assert result["executed"] is False
    assert result["cash_weight_proposed"] == pytest.approx(0.0)
    assert any("no trades are executed" in note for note in result["notes"])

    tiny = suggest_rebalance(
        {"A": 0.50, "B": 0.50}, {"A": 0.505, "B": 0.495},
        min_trade_fraction=0.01, portfolio_value=100000.0,
    )
    assert tiny["proposed_weights"] == pytest.approx({"A": 0.50, "B": 0.50})
    assert tiny["turnover"] == pytest.approx(0.0)
    assert tiny["estimated_cost"] == pytest.approx(0.0)
    assert {trade["action"] for trade in tiny["trades"]} == {"skipped_below_min_trade"}
    assert any("Skipped small trades" in note for note in tiny["notes"])

    capped = suggest_rebalance(
        {"A": 0.2, "B": 0.2, "C": 0.6}, {"A": 0.8, "B": 0.1, "C": 0.1},
        max_weight=0.6, min_trade_fraction=0.0,
    )
    assert capped["capped_target_weights"] == pytest.approx({"A": 0.6, "B": 0.2, "C": 0.2})
    assert capped["proposed_weights"] == pytest.approx({"A": 0.6, "B": 0.2, "C": 0.2})

    fully_capped = suggest_rebalance(
        {"A": 0.5, "B": 0.5}, {"A": 0.7, "B": 0.3},
        max_weight=0.4, min_trade_fraction=0.0,
    )
    assert fully_capped["capped_target_weights"] == pytest.approx({"A": 0.4, "B": 0.4})
    assert fully_capped["cash_weight_target"] == pytest.approx(0.0)
    assert fully_capped["cash_weight_proposed"] == pytest.approx(0.2)
    assert any("remainder is cash" in note for note in fully_capped["notes"])

    index = pd.bdate_range("2024-01-01", periods=50)
    rng = np.random.default_rng(5)
    asset_returns = pd.DataFrame({
        "A": rng.normal(0.0, 0.02, 50),
        "B": rng.normal(0.0, 0.005, 50),
    }, index=index)
    risk_compared = suggest_rebalance(
        {"A": 0.5, "B": 0.5}, {"A": 0.2, "B": 0.8}, asset_returns=asset_returns,
    )
    assert risk_compared["risk_comparison"]["volatility_after"] < risk_compared["risk_comparison"]["volatility_before"]
    assert risk_compared["risk_comparison"]["volatility_change"] == pytest.approx(
        risk_compared["risk_comparison"]["volatility_after"]
        - risk_compared["risk_comparison"]["volatility_before"]
    )
    with pytest.raises(ValueError, match="fee_rate"):
        suggest_rebalance(current, target, fee_rate=-0.1)
    with pytest.raises(ValueError, match="min_trade_fraction"):
        suggest_rebalance(current, target, min_trade_fraction=-1)
    with pytest.raises(ValueError, match="cannot sum"):
        suggest_rebalance(current, {"A": 0.7, "B": 0.5})
    with pytest.raises(ValueError, match="max_weight"):
        suggest_rebalance(current, target, max_weight=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        suggest_rebalance(current, {"A": -0.1, "B": 1.0})


# ---------------------------------------------------------------- explainability / monitoring / reports


def test_feature_importance_coefficients_permutation_and_tree():
    rng = np.random.default_rng(17)
    x = pd.DataFrame({
        "driver": rng.normal(size=60),
        "noise": rng.normal(size=60),
    })
    y = pd.Series(3.0 * x["driver"].to_numpy() + 1.0)
    model = fit_model("linear", x, y)
    coefficient = linear_coefficient_importance(model)
    manual = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), (x - x.mean()) / x.std(ddof=0)]), y.to_numpy(), rcond=None,
    )[0]
    rows = {row["feature"]: row for row in coefficient["features"]}
    assert rows["driver"]["coefficient"] == pytest.approx(manual[1], rel=1e-8)
    assert rows["noise"]["coefficient"] == pytest.approx(manual[2], abs=1e-8)
    assert coefficient["features"][0]["feature"] == "driver"
    assert coefficient["intercept"] == pytest.approx(manual[0])
    assert any("not evidence of causation" in caveat for caveat in coefficient["caveats"])

    validation_x = x.iloc[40:].reset_index(drop=True)
    validation_y = y.iloc[40:].reset_index(drop=True)
    permutation = permutation_importance(model, validation_x, validation_y, n_repeats=4, seed=3)
    importance = {row["feature"]: row["mean_importance"] for row in permutation["features"]}
    assert permutation["method"] == "permutation_importance"
    assert permutation["metric"] == "rmse"
    assert importance["driver"] > 0
    assert importance["driver"] > importance["noise"]
    assert permutation["features"][0]["feature"] == "driver"
    assert any("not causality" in caveat for caveat in permutation["caveats"])
    dispatch = feature_importance(model, validation_x, validation_y)
    assert dispatch["method"] == "standardized_coefficient"

    labels = pd.Series((y > 1.0).astype(float))
    classifier = fit_model("logistic", x, labels, classification=True)
    classification_perm = permutation_importance(
        classifier, validation_x, labels.iloc[40:].reset_index(drop=True),
        kind="direction", n_repeats=2, seed=1,
    )
    assert classification_perm["metric"] == "log_loss"

    tree = fit_model("random_forest", x, y, n_estimators=8, max_depth=3, seed=2)
    tree_importance = feature_importance(tree, x.iloc[40:], y.iloc[40:], method="tree")
    assert tree_importance["method"] == "tree_impurity"
    assert sum(row["importance"] for row in tree_importance["features"]) == pytest.approx(1.0)
    assert tree_importance["features"][0]["feature"] == "driver"
    with pytest.raises(ValueError, match="tree importance"):
        feature_importance(model, validation_x, validation_y, method="tree")
    with pytest.raises(ValueError, match="method"):
        feature_importance(model, validation_x, validation_y, method="magic")
    with pytest.raises(ValueError, match="n_repeats"):
        permutation_importance(model, validation_x, validation_y, n_repeats=0)


def test_prediction_explanations_are_additive_and_report_uncertainty_and_limits():
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 2.0, 0.0, 1.0]})
    y = pd.Series(2.0 * x["a"].to_numpy() - x["b"].to_numpy())
    model = fit_model("linear", x, y)
    sample = {"a": 3.0, "b": 1.0}
    explanation = explain_prediction(
        model, sample, baseline={"a": 0.0, "b": 0.0}, top_n=5,
        historical_performance={"rmse": 0.2}, uncertainty={"interval": [-1, 1]},
        model_version="v-test",
    )
    assert explanation["prediction"] == pytest.approx(5.0)
    assert explanation["baseline_prediction"] == pytest.approx(0.0)
    contributions = {row["feature"]: row for row in explanation["contributing_features"]}
    assert contributions["a"]["contribution"] == pytest.approx(6.0)
    assert contributions["b"]["contribution"] == pytest.approx(-1.0)
    assert contributions["a"]["direction"] == "positive"
    assert contributions["b"]["direction"] == "negative"
    assert sum(row["contribution"] for row in contributions.values()) == pytest.approx(5.0)
    assert explanation["model"]["name"] == "linear"
    assert explanation["model"]["version"] == "v-test"
    assert explanation["uncertainty"] == {"interval": [-1, 1]}
    assert explanation["historical_performance"] == {"rmse": 0.2}
    assert any("not causation" in item for item in explanation["known_limitations"])
    truncated = explain_prediction(model, sample, baseline={"a": 0.0, "b": 0.0}, top_n=1)
    assert len(truncated["contributing_features"]) == 1
    assert truncated["contributing_features"][0]["feature"] == "a"
    default_baseline = explain_prediction(model, sample)
    assert default_baseline["method"] == "local_feature_ablation"
    with pytest.raises(ValueError, match="missing features"):
        explain_prediction(model, {"a": 1.0})
    with pytest.raises(ValueError, match="top_n"):
        explain_prediction(model, sample, top_n=0)
    with pytest.raises(ValueError, match="ridge, linear or logistic"):
        linear_coefficient_importance({"model_name": "random_forest", "features": ["a"], "coef": [0, 1]})


def test_rolling_performance_and_degradation_test_independently():
    actual = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    prediction = pd.Series([1.0, 2.0, 4.0, 4.0, 2.0, 6.0])
    rolling = rolling_performance(actual, prediction, window=3)
    errors = prediction - actual
    expected_mae = errors.abs().rolling(3).mean()
    expected_rmse = np.sqrt((errors ** 2).rolling(3).mean())
    expected_bias = errors.rolling(3).mean()
    assert np.allclose(rolling["mae"].dropna(), expected_mae.dropna())
    assert np.allclose(rolling["rmse"].dropna(), expected_rmse.dropna())
    assert np.allclose(rolling["bias"].dropna(), expected_bias.dropna())
    assert rolling["mae"].iloc[2] == pytest.approx(1 / 3)
    assert rolling["mae"].iloc[5] == pytest.approx(1.0)

    labels = pd.Series([0.0, 1.0, 1.0, 0.0])
    probs = pd.Series([0.2, 0.8, 0.6, 0.4])
    classification_rolling = rolling_performance(labels, probs, kind="direction", window=2)
    brier = (probs - labels) ** 2
    assert classification_rolling["brier_score"].iloc[1] == pytest.approx(0.04)
    assert classification_rolling["brier_score"].iloc[2] == pytest.approx(0.10)
    assert classification_rolling["brier_score"].iloc[3] == pytest.approx(0.16)
    manual_accuracy = pd.Series(((probs >= 0.5) == (labels == 1.0)).astype(float)).rolling(2).mean()
    assert np.allclose(classification_rolling["accuracy"].dropna(), manual_accuracy.dropna())
    with pytest.raises(ValueError, match="window"):
        rolling_performance(actual, prediction, window=1)
    with pytest.raises(ValueError, match="probabilities"):
        rolling_performance(labels, pd.Series([0.2, 1.8, 0.6, 0.4]), kind="direction", window=2)

    rng = np.random.default_rng(23)
    baseline_actual = pd.Series(np.zeros(70))
    baseline_prediction = pd.Series(rng.normal(0.0, 0.1, 70))
    stable = performance_degradation_test(
        baseline_actual, baseline_prediction, window=20, alpha=0.05, relative_increase=0.25,
    )
    assert stable["available"] is True and stable["degraded"] is False
    degraded_actual = pd.Series(np.zeros(80))
    degraded_prediction = pd.Series(np.r_[rng.normal(0.0, 0.05, 60), np.full(20, 1.0)])
    degraded = performance_degradation_test(
        degraded_actual, degraded_prediction, window=20, alpha=0.05, relative_increase=0.25,
    )
    assert degraded["available"] is True and degraded["degraded"] is True
    assert degraded["p_value"] < 0.05
    assert degraded["recent_mean_error"] == pytest.approx(1.0)
    assert degraded["baseline_mean_error"] < 0.1
    assert degraded["relative_change"] == pytest.approx((1.0 - degraded["baseline_mean_error"]) / degraded["baseline_mean_error"])
    insufficient = performance_degradation_test([0.0] * 10, [0.1] * 10, window=5, min_observations=20)
    assert insufficient["available"] is False and insufficient["degraded"] is False
    with pytest.raises(ValueError, match="alpha"):
        performance_degradation_test([0.0] * 50, [0.1] * 50, window=10, alpha=1.5)
    with pytest.raises(ValueError, match="binary"):
        performance_degradation_test([0, 2] * 25, [0.5] * 50, kind="direction", window=10)


def test_performance_degradation_test_handles_one_constant_sample_without_warning():
    baseline = np.linspace(0.01, 0.20, 40)
    recent = np.ones(20)
    result = performance_degradation_test(
        np.zeros(60),
        np.r_[baseline, recent],
        window=20,
        min_observations=20,
    )
    assert result["degraded"] is True
    assert result["p_value"] < 0.05
    baseline_variance = np.var(baseline, ddof=1)
    expected_statistic = (np.mean(recent) - np.mean(baseline)) / np.sqrt(
        baseline_variance / len(baseline)
    )
    expected_p = t.sf(expected_statistic, len(baseline) - 1)
    assert result["p_value"] == pytest.approx(expected_p)


def test_calibration_degradation_shift_drift_and_monitor_alerts():
    first_probs = np.tile([0.1, 0.9], 10)
    first_actual = np.tile([0.0, 1.0], 10)
    second_probs = np.tile([0.9, 0.1], 10)
    second_actual = np.tile([0.0, 1.0], 10)
    calibration = calibration_degradation(
        np.r_[first_actual, second_actual], np.r_[first_probs, second_probs],
    )
    assert calibration["available"] is True
    assert calibration["change"]["brier_score"] > 0.2
    assert calibration_degradation([0, 1], [0.2, 0.8])["available"] is False

    reference = np.linspace(0, 1, 100)
    same = distribution_shift(reference, reference)
    assert same["available"] is True and same["alert"] is False
    assert same["psi"] == pytest.approx(0.0, abs=1e-12)
    shifted = distribution_shift(reference, reference + 5.0)
    assert shifted["available"] is True and shifted["alert"] is True
    assert shifted["psi"] > 0.2 and shifted["ks_p_value"] < 0.05
    tiny = distribution_shift([1, 2, 3], [1, 2, 3])
    assert tiny["available"] is False and tiny["alert"] is False
    with pytest.raises(ValueError, match="bins"):
        distribution_shift(reference, reference, bins=1)
    frame_reference = pd.DataFrame({"steady": reference, "moving": reference})
    frame_current = pd.DataFrame({"steady": reference.copy(), "moving": reference + 5.0})
    drift = feature_drift(frame_reference, frame_current)
    assert drift["alerts"] == ["moving"]
    assert drift["features"]["steady"]["alert"] is False
    with pytest.raises(ValueError, match="share no columns"):
        feature_drift(pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"b": [1, 2]}))

    timestamps = pd.date_range("2024-01-01", periods=80, freq="B")
    records = []
    for index, timestamp in enumerate(timestamps):
        actual = float(index % 2)
        if index < 65:
            probability = 0.05 if actual == 0 else 0.90
        else:
            probability = 0.25 if actual == 0 else 0.15
        records.append({
            "prediction_timestamp": timestamp.isoformat(),
            "actual_value": actual,
            "predicted_probability": probability,
            "predicted_value": probability,
            "target": "direction",
            "features": {"f1": float(index), "f2": float(index % 5)},
        })
    monitoring = monitor_model(
        records, kind="direction", window=20, alpha=0.05, relative_increase=0.25,
        feature_reference=frame_reference, feature_current=frame_current,
    )
    assert monitoring["available"] is True
    assert monitoring["observations"] == 80
    assert monitoring["rolling"][0]["index"] == 0
    assert monitoring["latest_rolling_metrics"]
    assert monitoring["prediction_distribution"]["available"] is True
    assert "feature_drift" in monitoring
    assert any(alert["type"] == "performance_degradation" for alert in monitoring["alerts"])
    assert any(alert["type"] == "feature_drift" for alert in monitoring["alerts"])
    empty = monitor_model([])
    assert empty["available"] is False and empty["alerts"] == []
    skipped = monitor_model([{"actual_value": None, "predicted_value": 1.0}], kind="regression")
    assert skipped["available"] is False

    # regression monitor with a sustained deterioration
    regression_records = []
    rng = np.random.default_rng(8)
    for index, timestamp in enumerate(timestamps):
        actual = float(rng.normal(0.0, 0.1))
        prediction = actual + float(rng.normal(0.0, 0.05)) if index < 60 else 5.0
        regression_records.append({
            "prediction_timestamp": timestamp.isoformat(),
            "actual_value": actual,
            "predicted_value": prediction,
            "target": "return",
        })
    regression_monitor = monitor_model(
        regression_records, kind="regression", window=20, alpha=0.05, relative_increase=0.25,
    )
    assert regression_monitor["available"] is True
    assert any(alert["type"] == "performance_degradation" for alert in regression_monitor["alerts"])
    assert regression_monitor["performance_degradation"]["degraded"] is True


def test_research_report_generation_export_and_markdown(tmp_path):
    prices = synthetic_prices(n=120, seed=5)
    summary = market_condition_summary({"SYN": prices}, "SYN")
    report = generate_research_report(
        asset="SYN",
        data_status={"quality_warnings": ["duplicate warning"]},
        market_summary=summary,
        forecasts={"evaluation_summary": {"available": True}, "recorded_predictions": 1},
        prediction_vs_actual=[{"prediction_id": "p1", "actual_value": 0.01, "status": "evaluated"}],
        model_comparison={"ranking_metric": "rmse", "ranking": [{"model": "ridge", "value": 0.1}]},
        feature_importance={"method": "standardized_coefficient", "features": []},
        portfolio_risk={"annualized_volatility": 0.15},
        stress_results={"scenarios": []},
        warnings=["custom warning", "duplicate warning"],
        limitations=["custom limitation"],
        generated_at="2024-01-01T00:00:00+00:00",
    )
    assert report["report_type"] == "StockForge Research Report"
    assert report["asset"] == "SYN"
    assert report["generated_at"] == "2024-01-01T00:00:00+00:00"
    assert list(report["sections"]) == [
        "data_status", "market_summary", "market_regime", "forecast_summaries",
        "prediction_vs_actual", "model_comparison", "feature_importance",
        "portfolio_risk", "stress_results",
    ]
    assert report["sections"]["market_regime"] == summary["regime"]
    assert report["data_quality_warnings"].count("duplicate warning") == 1
    assert "custom warning" in report["data_quality_warnings"]
    assert "custom limitation" in report["limitations"]
    assert any("do not guarantee" in item for item in report["limitations"])
    assert "not financial advice" in report["disclaimer"].lower()

    json_path = tmp_path / "report.json"
    exported = export_research_report(report, json_path)
    assert exported == json_path.resolve()
    loaded = json.loads(json_path.read_text())
    assert loaded["sections"]["model_comparison"]["ranking_metric"] == "rmse"
    markdown_path = tmp_path / "report.md"
    export_research_report(report, markdown_path)
    markdown = markdown_path.read_text()
    assert markdown.startswith("# StockForge Research Report")
    assert "## Data quality warnings" in markdown and "custom warning" in markdown
    assert "### Feature importance" in markdown
    assert "## Limitations" in markdown and "custom limitation" in markdown
    assert "disclaimer" not in markdown.lower() or "Research output only" in markdown
    assert render_markdown_report(report).startswith("# StockForge Research Report")
    with pytest.raises(ValueError, match="format"):
        export_research_report(report, tmp_path / "report.txt", fmt="xml")
    with pytest.raises(ValueError, match="mapping"):
        render_markdown_report(["not", "a", "report"])
    minimal = generate_research_report()
    assert minimal["asset"] is None and minimal["sections"]["market_summary"] is None
    assert any("do not guarantee" in item for item in minimal["limitations"])


# ---------------------------------------------------------------- integration


def test_integration_with_feature_pipeline_backtester_and_paper_safety(tmp_path):
    prices = synthetic_prices(n=340, seed=6)
    store = ForecastStore(tmp_path / "integration.db")
    details = generate_forecast(
        prices, "SYN", "ridge", "return", horizon=1, train_size=120, test_size=25, store=store,
    )
    features = make_features(prices, FeatureConfig())
    latest = features.iloc[-1]
    for name, value in details["features_used"].items():
        assert value == pytest.approx(float(latest[name]))
    # existing backtester is untouched and still accepts simple signal data
    frame = prices.copy()
    frame["signal"] = 1.0
    backtest = run_backtest(frame, 10000, 0.001, fill="close")
    assert "equity" in backtest.columns and len(backtest) == len(frame)
    # pandera-free prediction store is separate from paper-trading accounts and never places orders
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'", sqlite3_connect(tmp_path / "integration.db"),
    )["name"].tolist()
    assert "forecast_predictions" in tables
    assert not any("order" in name.lower() or "account" in name.lower() for name in tables)
    stored = store.get(details["prediction"]["prediction_id"])
    assert stored["status"] == "pending"
    # evaluating with new data updates the record only, not any trading state
    store.evaluate_pending("SYN", append_future(prices))
    assert store.get(details["prediction"]["prediction_id"])["status"] == "evaluated"


def sqlite3_connect(path):
    import sqlite3

    return sqlite3.connect(path)


def test_assignment_one_optimisation_remains_importable_and_intact():
    from optimisation.engine import run_experiment
    from optimisation.experiment import ExperimentConfig
    from optimisation.store import ExperimentStore
    from stockforge import MODULES

    assert "optimise" in MODULES and "forecast" in MODULES and "intelligence" in MODULES
    assert callable(run_experiment)
    assert callable(ExperimentStore)
    assert ExperimentConfig is not None


# ---------------------------------------------------------------- CLI: intelligence


def test_intelligence_cli_analysis_commands_with_cached_prices(tmp_path, monkeypatch):
    from research import intelligence_cli
    import database.db as database

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "cache.db")
    database.create_tables()
    prices = synthetic_prices(n=300, seed=3)
    other = synthetic_prices(n=300, seed=11)
    database.save_prices("SYN", prices, provenance={"provider": "test", "adjustment": "synthetic"})
    database.save_prices("SYN2", other, provenance={"provider": "test", "adjustment": "synthetic"})
    base = ["--start", "2021-01-01"]

    code, out = _run_module_cli(intelligence_cli, ["regimes", "SYN", "--json", *base])
    assert code == 0, out
    summary = json.loads(out)
    assert summary["observations"] == len(prices)
    assert summary["current_regime"] in {"TREND", "RANGE", "CRISIS", "NEUTRAL", "WARMUP"}
    code, out = _run_module_cli(intelligence_cli, ["regimes", "SYN", "--last", "3", *base])
    assert code == 0 and "volatility_regime" in out

    code, out = _run_module_cli(intelligence_cli, ["volatility", "SYN", "--json", *base])
    assert code == 0, out
    vol = json.loads(out)
    assert vol["annualized_realized_volatility"] > 0
    assert "lags" in vol["clustering"] and "daily_volatility" in vol["ewma"]

    code, out = _run_module_cli(intelligence_cli, [
        "correlation", "--assets", "SYN,SYN2", "--window", "20", "--benchmark", "SYN", "--json", *base,
    ])
    assert code == 0, out
    corr = json.loads(out)
    assert corr["correlation_matrix"]["SYN"]["SYN"] == pytest.approx(1.0)
    assert abs(corr["correlation_matrix"]["SYN"]["SYN2"]) <= 1.0
    assert corr["rolling_latest"]["window"] == 20
    assert "SYN2" in corr["relative_performance"]["assets"]

    code, out = _run_module_cli(intelligence_cli, [
        "summary", "--assets", "SYN,SYN2", "--asset", "SYN", "--benchmark", "SYN2", "--json", *base,
    ])
    assert code == 0, out
    market = json.loads(out)
    assert market["asset"] == "SYN"
    assert market["benchmark_comparison"] is not None
    assert "disclaimer" in market

    code, out = _run_module_cli(intelligence_cli, ["stress", "--assets", "SYN,SYN2", "--weights", "SYN=0.6,SYN2=0.4", "--json", *base])
    assert code == 0, out
    stress = json.loads(out)
    assert all(entry["status"] == "completed" for entry in stress["scenarios"])
    code, out = _run_module_cli(intelligence_cli, [
        "stress", "--assets", "SYN,SYN2", "--weights", "SYN=0.5,SYN2=0.5", "--historical-window", "10", *base,
    ])
    assert code == 0 and "Worst historical 10-day window" in out

    code, out = _run_module_cli(intelligence_cli, [
        "risk", "--assets", "SYN,SYN2", "--weights", '{"SYN": 0.5, "SYN2": 0.5}', "--json", *base,
    ])
    assert code == 0, out
    risk = json.loads(out)
    assert sum(row["component_risk_contribution"] for row in risk["risk_contributions"]) == pytest.approx(
        risk["portfolio"]["annualized_volatility"]
    )

    code, out = _run_module_cli(intelligence_cli, [
        "scenario", "--weights", '{"SYN": 0.5, "SYN2": 0.5}', "--shocks", '{"SYN": -0.2, "SYN2": -0.1}', "--json",
    ])
    assert code == 0, out
    scenario = json.loads(out)
    assert scenario["portfolio_return"] == pytest.approx(-0.15)

    code, out = _run_module_cli(intelligence_cli, [
        "rebalance", "--current", '{"SYN": 0.5, "SYN2": 0.5}', "--target", '{"SYN": 0.7, "SYN2": 0.3}',
        "--fee", "0.002", "--json",
    ])
    assert code == 0, out
    rebalance = json.loads(out)
    assert rebalance["executed"] is False
    assert rebalance["turnover"] == pytest.approx(0.4)
    assert rebalance["estimated_cost"] == pytest.approx(80.0)

    code, out = _run_module_cli(intelligence_cli, [
        "correlation", "--assets", "SYN", "--json", *base,
    ])
    assert code == 1 and "at least two assets" in out
    code, out = _run_module_cli(intelligence_cli, [
        "scenario", "--weights", "SYN=0.5", "--shocks", "not-json",
    ])
    assert code == 1 and "failed" in out.lower()
    code, out = _run_module_cli(intelligence_cli, [
        "rebalance", "--current", "SYN=0.5,SYN2=0.5", "--target", "not-json",
    ])
    assert code == 1 and "failed" in out.lower()


def test_intelligence_cli_monitor_and_report_with_forecast_history(tmp_path, monkeypatch):
    from research import intelligence_cli
    import database.db as database

    monkeypatch.setattr(database, "DB_PATH", tmp_path / "cache.db")
    database.create_tables()
    prices = synthetic_prices(n=300, seed=3)
    database.save_prices("SYN", prices, provenance={"provider": "test"})
    store = ForecastStore(tmp_path / "monitor.db")
    rng = np.random.default_rng(4)
    timestamps = pd.date_range("2024-01-01", periods=50, freq="B")
    for index, timestamp in enumerate(timestamps):
        actual = float(rng.normal(0.0, 0.01))
        prediction = actual + float(rng.normal(0.0, 0.002)) if index < 40 else 0.5
        store.record({
            "prediction_id": f"m-{index:03d}",
            "asset": "SYN",
            "model": "ridge",
            "model_version": "v1",
            "target": "return",
            "horizon": 1,
            "prediction_timestamp": timestamp.isoformat(),
            "information_cutoff": timestamp.isoformat(),
            "predicted_value": prediction,
            "actual_value": actual,
            "actual_timestamp": timestamp.isoformat(),
            "status": "evaluated",
            "features": {"f1": float(index % 3)},
            "created_at": timestamp.isoformat(),
        })
    db = str(tmp_path / "monitor.db")
    code, out = _run_module_cli(intelligence_cli, [
        "monitor", "--db", db, "--asset", "SYN", "--window", "20", "--json",
    ])
    assert code == 0, out
    monitoring = json.loads(out)
    assert monitoring["available"] is True
    assert monitoring["observations"] == 50
    assert any(alert["type"] == "performance_degradation" for alert in monitoring["alerts"])
    code, out = _run_module_cli(intelligence_cli, ["monitor", "--db", db, "--asset", "MISSING"])
    assert code == 0 and "Monitoring unavailable" in out
    empty_db = str(tmp_path / "empty.db")
    code, out = _run_module_cli(intelligence_cli, ["monitor", "--db", empty_db, "--asset", "SYN"])
    assert code == 0 and "Monitoring unavailable" in out

    json_output = tmp_path / "research.json"
    code, out = _run_module_cli(intelligence_cli, [
        "report", "SYN", "--start", "2021-01-01", "--db", db,
        "--models", "ridge,linear", "--model", "linear",
        "--target", "return", "--horizon", "1", "--train", "120", "--test", "25",
        "--risk-assets", "SYN", "--weights", "SYN=0.5",
        "--output", str(json_output), "--format", "json",
    ])
    assert code == 0, out
    assert json_output.exists()
    report = json.loads(json_output.read_text())
    assert report["asset"] == "SYN"
    assert report["sections"]["model_comparison"]["ranking_metric"] == "rmse"
    assert report["sections"]["feature_importance"]["method"] == "standardized_coefficient"
    assert report["sections"]["portfolio_risk"] is not None
    assert report["sections"]["stress_results"] is not None
    assert report["sections"]["prediction_vs_actual"]
    markdown_output = tmp_path / "research.md"
    code, out = _run_module_cli(intelligence_cli, [
        "report", "SYN", "--start", "2021-01-01", "--db", db, "--output", str(markdown_output),
    ])
    assert code == 0 and "Wrote research report" in out
    text = markdown_output.read_text()
    assert "# StockForge Research Report" in text
    assert "## Limitations" in text
    code, out = _run_module_cli(intelligence_cli, [
        "report", "SYN", "--start", "2021-01-01", "--db", db,
        "--models", "ridge", "--model", "linear", "--output", str(tmp_path / "bad.json"),
    ])
    assert code == 1 and "failed" in out.lower()
    code, out = _run_module_cli(intelligence_cli, [
        "report", "SYN", "--start", "2021-01-01", "--output", str(tmp_path / "bad.txt"), "--format", "json",
    ])
    assert code == 0  # format is taken from explicit --format, so json content written
    assert json.loads((tmp_path / "bad.txt").read_text())["report_type"] == "StockForge Research Report"


# ---------------------------------------------------------------- dashboard integration


def test_dashboard_includes_research_workspace_tabs_without_breaking_existing_tabs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py")
    app.run(timeout=30)
    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    for label in [
        "Market intelligence", "Forecasting lab", "Portfolio intelligence", "Research reports",
        "Strategy research & optimisation", "Today's signals", "Paper tracking",
    ]:
        assert label in labels
    assert len(labels) == len(set(labels))
