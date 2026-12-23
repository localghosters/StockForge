import contextlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from data.universe import ConstituentRecord, PointInTimeUniverse
from research.forecasting_cli import main as forecast_cli_main
from research.forecasting_evaluation import (
    FORECASTING_HORIZONS,
    ForecastEvaluationConfig,
    evaluate_asset_forecasts,
    evaluate_multi_market_forecasts,
    evaluate_named_universe,
    export_forecasting_report,
)
from research.forecasting_models import CLASSIFICATION_MODELS, REGRESSION_MODELS
from research.predictive import FeatureConfig, make_features


def _prices(n=240, seed=2026):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-02", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n)))
    open_price = close * np.exp(rng.normal(0, 0.001, n))
    high = np.maximum(close, open_price) * 1.01
    low = np.minimum(close, open_price) * 0.99
    return pd.DataFrame(
        {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(10_000, 50_000, n),
        },
        index=index,
    )


def _config(**kwargs):
    values = {
        "train_size": 40,
        "test_size": 10,
        "final_test_size": 10,
        "horizons": FORECASTING_HORIZONS,
        "include_ensembles": False,
        "model_params": {
            "random_forest": {"n_estimators": 2, "max_depth": 2, "min_samples_leaf": 3},
            "gradient_boosting": {"n_estimators": 2, "max_depth": 2, "min_samples_leaf": 3},
        },
    }
    values.update(kwargs)
    return ForecastEvaluationConfig(**values)


def test_comprehensive_evaluation_covers_models_horizons_and_holdout_boundaries():
    prices = _prices()
    report = evaluate_asset_forecasts(
        prices,
        "SYN",
        "United States",
        config=_config(),
        provenance={"provider": "deterministic test fixture",
                    "data_classification": "synthetic fixture; not market data"},
    )
    assert tuple(report["results"]) == ("return", "direction")
    assert report["configuration"]["target_models"] == {
        "return": list(REGRESSION_MODELS),
        "direction": list(CLASSIFICATION_MODELS),
    }
    assert report["dataset"]["classification"] == "synthetic fixture; not market data"
    assert report["reproducibility"]["evaluation_id"]

    for horizon in FORECASTING_HORIZONS:
        for model in REGRESSION_MODELS:
            result = report["results"]["return"][str(horizon)][model]
            assert result["status"] == "evaluated", result
            assert result["final_test"]["sample_count"] == 10
            test_start = pd.Timestamp(result["final_test"]["period"]["start"])
            training_end = pd.Timestamp(result["final_test"]["period"]["training_end"])
            assert (prices.index.get_loc(test_start) - prices.index.get_loc(training_end)) > horizon
            assert result["final_test"]["baselines"].keys() == {
                "zero_return", "historical_mean_return", "last_observed_horizon_return",
            }
            test_start = pd.Timestamp(result["final_test"]["period"]["start"])
            test_index = prices.index[prices.index >= test_start][:10]
            actual = (
                prices["close"].shift(-horizon) / prices["close"] - 1
            ).reindex(test_index).to_numpy()
            np.testing.assert_allclose(
                result["final_test"]["baselines"]["zero_return"]["mae"],
                np.mean(np.abs(actual)),
            )
            expected_naive = prices["close"].pct_change(
                periods=horizon, fill_method=None
            ).reindex(test_index).to_numpy()
            np.testing.assert_allclose(
                result["final_test"]["baselines"]["last_observed_horizon_return"]["mae"],
                np.mean(np.abs(actual - expected_naive)),
            )
            assert result["uncertainty"]["validation_residual_count"] >= 10
            assert result["walk_forward"]["folds"]
            assert (
                result["walk_forward"]["aggregate"]["sample_count"]
                == result["walk_forward"]["out_of_sample_sample_count"]
            )
            assert "by_asset_regime" in result["final_test"]
            for fold in result["walk_forward"]["folds"]:
                assert fold["train_end"] < fold["test_start"]
                assert fold["training_sample_count"] >= 40
                assert fold["test_sample_count"] == 10
        for model in CLASSIFICATION_MODELS:
            result = report["results"]["direction"][str(horizon)][model]
            assert result["status"] == "evaluated", result
            assert "roc_auc" in result["final_test"]["metrics"]
            assert "calibration_ece" in result["final_test"]["metrics"]
            assert "neutral_probability" in result["final_test"]["baselines"]
            assert result["calibration"]["validation"]["observations"] > 0


def test_reports_are_reproducible_exportable_and_provenance_is_explicit(tmp_path):
    prices = _prices(200, seed=77)
    config = _config(horizons=(1,), targets=("return",), models=("ridge",))
    first = evaluate_asset_forecasts(prices, "SYN", "US", config=config)
    second = evaluate_asset_forecasts(prices, "SYN", "US", config=config)
    assert first == second
    assert first["dataset"]["classification"] == "user-supplied dataset; not independently verified"
    assert first["reproducibility"]["evaluation_id"] == second["reproducibility"]["evaluation_id"]

    output = tmp_path / "study.json"
    export_forecasting_report(first, output)
    assert json.loads(output.read_text()) == first
    markdown = tmp_path / "study.md"
    export_forecasting_report(first, markdown)
    assert "last_observed_horizon_return" in markdown.read_text()
    assert "fold" in markdown.read_text()


def test_existing_ensemble_methods_are_evaluated_for_regression_and_classification():
    report = evaluate_asset_forecasts(
        _prices(),
        "SYN",
        "US",
        config=_config(
            horizons=(1,),
            models=("ridge", "linear", "logistic", "random_forest"),
            include_ensembles=True,
        ),
    )
    expected = {"ensemble_weighted_mean", "ensemble_mean", "ensemble_median"}
    for target in ("return", "direction"):
        results = report["results"][target]["1"]
        assert expected <= set(results)
        for name in expected:
            result = results[name]
            assert result["status"] == "evaluated", result
            assert result["final_test"]["weights_selected_on_validation"] is True
            assert len(result["final_test"]["ensemble_weights"]) >= 2
            assert result["final_test"]["sample_count"] == 10
            assert result["walk_forward"]["folds"]


def test_final_test_outcomes_do_not_change_development_or_fold_results():
    prices = _prices(200, seed=222)
    config = _config(horizons=(5,), targets=("return",), models=("ridge",))
    first = evaluate_asset_forecasts(prices, "SYN", "US", config=config)
    result = first["results"]["return"]["5"]["ridge"]
    test_start = pd.Timestamp(result["final_test"]["period"]["start"])
    changed = prices.copy()
    changed.loc[test_start:, ["open", "high", "low", "close"]] *= 1.5
    second = evaluate_asset_forecasts(changed, "SYN", "US", config=config)
    changed_result = second["results"]["return"]["5"]["ridge"]
    assert changed_result["training_period"] == result["training_period"]
    assert changed_result["model_params"] == result["model_params"]
    assert changed_result["walk_forward"]["folds"] == result["walk_forward"]["folds"]
    assert (
        changed_result["final_test"]["metrics"]["mae"]
        != result["final_test"]["metrics"]["mae"]
    )


def test_missing_observations_and_feature_availability_are_reported_not_filled():
    prices = _prices(200, seed=333)
    with_missing_volume = prices.copy()
    with_missing_volume.loc[with_missing_volume.index[100], "volume"] = np.nan
    config = _config(horizons=(1,), targets=("return",), models=("ridge",))
    result_with_volume = evaluate_asset_forecasts(
        with_missing_volume, "SYN", "US", config=config
    )["results"]["return"]["1"]["ridge"]
    result_without_volume = evaluate_asset_forecasts(
        prices.drop(columns="volume"), "SYN", "US", config=config
    )["results"]["return"]["1"]["ridge"]
    assert result_with_volume["data_availability"]["excluded_for_features_or_targets"] > 0
    assert "volume_lag" in result_with_volume["feature_columns"]
    assert "volume_lag" not in result_without_volume["feature_columns"]
    assert (
        result_without_volume["data_availability"]["feature_complete_count"]
        > result_with_volume["data_availability"]["feature_complete_count"]
    )
    invalid_close = prices.copy()
    invalid_close.loc[invalid_close.index[100], "close"] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        evaluate_asset_forecasts(invalid_close, "SYN", "US", config=config)


def test_market_profiles_and_point_in_time_membership_filtering():
    india = _prices(200, seed=10)
    us = _prices(200, seed=11)
    config = _config(
        horizons=(1,),
        targets=("return",),
        models=("ridge",),
    )
    multi = evaluate_multi_market_forecasts(
        {"India": {"ABC.NS": india}, "US": {"XYZ": us}},
        config=config,
    )
    assert set(multi["markets"]) == {"India", "United States"}
    assert multi["reproducibility"]["evaluation_id"]
    assert multi["markets"]["India"]["ABC.NS"]["currency"] == "INR"
    assert multi["markets"]["India"]["ABC.NS"]["exchange"] == "NSE"
    assert multi["markets"]["United States"]["XYZ"]["currency"] == "USD"

    member = PointInTimeUniverse(
        "fixture universe",
        (ConstituentRecord(
            ticker="ABC.NS",
            exchange="NSE",
            start=india.index[100].date().isoformat(),
            end=india.index[-1].date().isoformat(),
        ),),
        source="synthetic test membership fixture",
    )
    pit_report = evaluate_asset_forecasts(
        india, "ABC.NS", "India", config=config, universe=member,
    )
    result = pit_report["results"]["return"]["1"]["ridge"]
    assert result["status"] == "evaluated"
    assert pit_report["dataset"]["constituent_universe"]["source"] == member.source

    with pytest.raises(ValueError, match="no verified historical constituent records"):
        evaluate_named_universe({"ABC.NS": india}, "nifty50", "India", config=config)


def test_feature_set_has_causal_indicators_and_respects_disable_switch():
    prices = _prices(120, seed=5)
    with_indicators = FeatureConfig(include_technical_indicators=True)
    features = make_features(prices, with_indicators)
    assert {
        "rsi_14", "macd_relative", "adx_14", "atr_14_relative",
        "regime_high_volatility", "volume_to_mean_20",
    } <= set(features.columns)
    changed = prices.copy()
    changed.iloc[80:, changed.columns.get_loc("close")] *= 2
    changed.iloc[80:, changed.columns.get_loc("high")] *= 2
    changed.iloc[80:, changed.columns.get_loc("low")] *= 2
    changed_features = make_features(changed, with_indicators)
    pd.testing.assert_series_equal(features.iloc[79], changed_features.iloc[79])
    without_indicators = make_features(
        prices, FeatureConfig(include_technical_indicators=False)
    )
    assert "rsi_14" not in without_indicators


def test_study_cli_writes_reproducible_report_from_offline_csv(tmp_path):
    prices = _prices(200, seed=91)
    csv_path = tmp_path / "offline.csv"
    prices.to_csv(csv_path, index_label="date")
    report_path = tmp_path / "report.json"
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = forecast_cli_main([
            "study",
            "--market", "United States",
            "--asset", "SYN",
            "--csv", str(csv_path),
            "--horizons", "1",
            "--targets", "return",
            "--models", "ridge",
            "--train", "40",
            "--test", "10",
            "--final-test", "10",
            "--report", str(report_path),
            "--json",
        ])
    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["dataset"]["classification"] == (
        "user-supplied CSV; provenance not independently verified"
    )
    assert report["results"]["return"]["1"]["ridge"]["status"] == "evaluated"
    assert json.loads(stdout.getvalue())["reproducibility"]["evaluation_id"]
    assert "written to" in stderr.getvalue()
