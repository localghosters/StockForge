"""Forecasting lab: generate forecasts, compare models, evaluate and monitor predictions."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.markets import infer_market
from data.universe import ConstituentRecord, PointInTimeUniverse
from portfolio.metric_formatting import format_metric
from research.baseline_comparison import (
    baseline_comparison_text,
    baselines_from_flat_metrics,
    compare_regression_baselines,
)
from research.forecast_store import ForecastStore
from research.forecasting import (
    TARGET_KINDS,
    generate_forecast,
    walk_forward_compare_models,
    walk_forward_ensemble_evaluate,
)
from research.forecasting_evaluation import (
    FORECASTING_HORIZONS,
    ForecastEvaluationConfig,
    evaluate_asset_forecasts,
)
from research.forecasting_models import ALL_MODELS, CLASSIFICATION_MODELS, REGRESSION_MODELS
from research.model_monitoring import monitor_model
from research.predictive import FeatureConfig, WalkForwardConfig, make_features, make_targets


def render_forecasting_tab(load_ticker, default_asset, start_date) -> None:
    st.subheader("Forecasting lab")
    st.caption(
        "Transparent forecasting with chronological evaluation. Targets and models are kept separate: "
        "a predicted return is not a predicted price. Prediction intervals and calibrated probabilities "
        "come from chronological validation evidence. Forecasts are research outputs, not guarantees, "
        "and they are never promoted to orders automatically."
    )
    store = ForecastStore()
    asset = st.text_input("Asset", value=default_asset or "SPY", key="forecast_asset").strip().upper()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target = st.selectbox("Target", TARGET_KINDS, key="forecast_target")
    with c2:
        default_models = list(CLASSIFICATION_MODELS if target == "direction" else REGRESSION_MODELS)
        model = st.selectbox("Model", default_models, key="forecast_model")
    with c3:
        horizon = st.selectbox("Horizon (trading days)", [1, 5, 20], key="forecast_horizon")
    with c4:
        train_size = st.number_input("Training rows", 60, 5000, 252, step=20, key="forecast_train")
    c5, c6, c7 = st.columns(3)
    with c5:
        test_size = st.number_input("Walk-forward test rows", 10, 1000, 63, step=5, key="forecast_test")
    with c6:
        coverage = st.number_input("Interval coverage", 0.5, 0.99, 0.80, 0.01, key="forecast_coverage")
    with c7:
        calibrate = st.checkbox("Calibrate probabilities (validation only)", value=True, key="forecast_calibrate")
    c8, c9 = st.columns([1, 1])
    with c8:
        generate = st.button("Generate forecast", type="primary", key="forecast_generate")
    with c9:
        compare = st.button("Compare models", key="forecast_compare")
    if generate or compare:
        try:
            prices = load_ticker(asset, start_date, None)
            if prices is None or prices.empty:
                raise ValueError(f"no price history for {asset}")
        except Exception as exc:
            st.error(f"Data unavailable: {exc}")
            prices = None
        if prices is not None and generate:
            try:
                details = generate_forecast(
                    prices, asset, model, target, horizon=int(horizon),
                    train_size=int(train_size), test_size=int(test_size),
                    feature_config=FeatureConfig(), coverage=float(coverage),
                    calibrate=bool(calibrate), store=store,
                    config_metadata={"source": "dashboard"},
                )
                st.session_state["forecast_result"] = details
            except ValueError as exc:
                st.error(f"Forecast failed: {exc}")
        if prices is not None and compare:
            try:
                models = list(CLASSIFICATION_MODELS if target == "direction" else REGRESSION_MODELS)
                features = make_features(prices, FeatureConfig())
                target_series = make_targets(prices, horizon=int(horizon), kind=target)
                config_wf = WalkForwardConfig(
                    train_size=int(train_size), test_size=int(test_size),
                    expanding=True, embargo=int(horizon),
                )
                kind = "direction" if target == "direction" else target
                with st.spinner("Running chronological model comparison..."):
                    comparison = walk_forward_compare_models(
                        features, target_series, config_wf, models, kind=kind, horizon=int(horizon),
                    )
                    ensemble = walk_forward_ensemble_evaluate(
                        features, target_series, config_wf, models, kind=kind, horizon=int(horizon),
                    )
                st.session_state["forecast_comparison_result"] = (comparison, ensemble)
            except ValueError as exc:
                st.error(f"Model comparison failed: {exc}")

    details = st.session_state.get("forecast_result")
    if details is not None:
        record = details["prediction"]
        st.markdown("**Latest forecast**")
        cols = st.columns(4)
        cols[0].metric("Asset / model", f"{record['asset']} / {record['model']}")
        cols[1].metric("Target / horizon", f"{record['target']} / {record['horizon']}d")
        if record["target"] == "direction":
            cols[2].metric("Upward probability", f"{record['predicted_probability']:.2%}")
            cols[3].metric("Call", str(record.get("predicted_direction")))
        else:
            cols[2].metric("Predicted value", f"{record['predicted_value']:.6g}")
            cols[3].metric("Interval", f"[{record.get('lower_bound', 0):.4g}, {record.get('upper_bound', 0):.4g}]")
        if record.get("predicted_price") is not None:
            st.caption(f"Predicted price: {record['predicted_price']:.4f} "
                       f"(information cutoff {record['information_cutoff']})")
        conversion = details.get("price_conversion") or details.get("return_conversion")
        if conversion:
            st.caption(f"Conversion: {conversion['formula']}")
        st.caption("Out-of-sample validation metrics (not a guarantee):")
        metric_currency = (
            infer_market(record["asset"]).currency if record["target"] == "price" else None
        )
        st.json({
            name: format_metric(
                name,
                value,
                currency=metric_currency,
                percentage=record["target"] in {"return", "volatility"},
            )
            for name, value in details["aggregate"].items()
        })
        if record["target"] != "direction":
            aggregate = details["aggregate"]
            comparison = compare_regression_baselines(
                aggregate, baselines_from_flat_metrics(aggregate)
            )
            assessment = baseline_comparison_text(comparison)
            if "underperforms" in assessment:
                st.warning(f"Baseline assessment: {assessment}")
            elif "outperforms" in assessment:
                st.success(f"Baseline assessment: {assessment}")
            else:
                st.info(f"Baseline assessment: {assessment}")
        oos = details["out_of_sample"]
        frame = pd.DataFrame({
            "actual": oos["actual"].to_numpy(),
            "predicted": oos["prediction"].to_numpy(),
        }, index=oos["actual"].index)
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=frame.index, y=frame["actual"], mode="lines", name="Actual"))
        figure.add_trace(go.Scatter(x=frame.index, y=frame["predicted"], mode="lines", name="Predicted"))
        figure.update_layout(height=350, title="Prediction versus actual (out-of-sample folds)")
        st.plotly_chart(figure, use_container_width=True, key="forecast_oos_plot")
        if details.get("calibration"):
            curve = details["calibration"]["validation_curve"]
            calibration_fig = go.Figure()
            calibration_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                line=dict(dash="dash"),
            ))
            calibration_fig.add_trace(go.Scatter(
                x=[row["mean_predicted"] for row in curve["bins"]],
                y=[row["observed_frequency"] for row in curve["bins"]],
                mode="lines+markers", name="Validation bins",
            ))
            calibration_fig.update_layout(height=320, title="Validation calibration curve",
                                          xaxis_title="Mean predicted probability",
                                          yaxis_title="Observed frequency")
            st.plotly_chart(calibration_fig, use_container_width=True, key="forecast_calibration_plot")
        for item in details.get("limitations", []):
            st.caption(f"- {item}")

    comparison_data = st.session_state.get("forecast_comparison_result")
    if comparison_data is not None:
        comparison, ensemble = comparison_data
        comparison_currency = infer_market(asset).currency if target == "price" else None
        st.markdown("**Model comparison (identical chronological folds)**")
        rows = []
        for name, result in comparison["models"].items():
            model_metrics = result["aggregate"]
            row = {
                "model": name,
                **{
                    key: format_metric(
                        key,
                        model_metrics.get(key),
                        currency=comparison_currency,
                        percentage=target in {"return", "volatility"},
                    )
                    for key in ("mae", "rmse", "accuracy", "brier_score", "log_loss")
                },
            }
            if target != "direction":
                row["baseline_assessment"] = baseline_comparison_text(
                    compare_regression_baselines(
                        model_metrics, baselines_from_flat_metrics(model_metrics)
                    )
                )
            rows.append(row)
        ensemble_metrics = ensemble["aggregate"]
        ensemble_row = {
            "model": "ensemble",
            **{
                key: format_metric(
                    key, ensemble_metrics.get(key), currency=comparison_currency,
                    percentage=target in {"return", "volatility"},
                )
                for key in ("mae", "rmse", "accuracy", "brier_score", "log_loss")
            },
        }
        if target != "direction":
            ensemble_row["baseline_assessment"] = baseline_comparison_text(
                compare_regression_baselines(
                    ensemble_metrics, baselines_from_flat_metrics(ensemble_metrics)
                )
            )
        rows.append(ensemble_row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Ranking metric: {comparison['ranking_metric']} (lower is better). "
                   f"Ensemble method: {ensemble['ensemble_method']}; weights use inner validation only. "
                   f"Mean disagreement std: {ensemble['disagreement']['mean_fold_std']:.6f}.")

    st.markdown("**Comprehensive walk-forward evaluation**")
    st.caption(
        "Runs each selected model independently at each selected horizon, compares against "
        "simple baselines and keeps the final test period outside walk-forward selection. "
        "Point-in-time index constituents are not currently populated; this view evaluates one asset."
    )
    study_market = st.selectbox(
        "Market profile",
        ("India", "United States"),
        index=0 if asset.endswith((".NS", ".BO")) else 1,
        key="forecast_study_market",
    )
    study_target = st.selectbox(
        "Evaluation target",
        ("return", "direction"),
        index=1 if target == "direction" else 0,
        key="forecast_study_target",
    )
    compatible_models = list(
        CLASSIFICATION_MODELS if study_target == "direction" else REGRESSION_MODELS
    )
    study_models = st.multiselect(
        "Models for selected target",
        compatible_models,
        default=compatible_models,
        key="forecast_study_models",
    )
    study_horizons = st.multiselect(
        "Forecast horizons (trading days)",
        FORECASTING_HORIZONS,
        default=list(FORECASTING_HORIZONS),
        key="forecast_study_horizons",
    )
    study_scope = st.selectbox(
        "Universe scope",
        ("Single selected asset", "Selected asset with verified point-in-time membership"),
        key="forecast_study_scope",
    )
    universe_upload = None
    if study_scope != "Single selected asset":
        universe_upload = st.file_uploader(
            "Verified point-in-time constituent JSON",
            type=("json",),
            key="forecast_study_universe",
        )
    study_final_size = st.number_input(
        "Untouched final-test rows", min_value=10, max_value=1000, value=63,
        step=5, key="forecast_study_final_size",
    )
    include_ensembles = st.checkbox(
        "Include validation-weighted mean, mean and median ensembles",
        value=True,
        key="forecast_study_ensembles",
    )
    if st.button("Run comprehensive evaluation", key="forecast_study_run"):
        try:
            prices = load_ticker(asset, start_date, None)
            if prices is None or prices.empty:
                raise ValueError(f"no price history for {asset}")
            if not study_models or not study_horizons:
                raise ValueError("select at least one compatible model and forecasting horizon")
            universe = None
            if study_scope != "Single selected asset":
                if universe_upload is None:
                    raise ValueError("upload a verified point-in-time universe JSON file")
                payload = json.loads(universe_upload.getvalue().decode("utf-8"))
                universe = PointInTimeUniverse(
                    name=str(payload["name"]),
                    records=tuple(
                        ConstituentRecord(
                            ticker=str(record["ticker"]),
                            exchange=str(record["exchange"]),
                            start=str(record["start"]),
                            end=record.get("end"),
                            status=str(record.get("status", "active")),
                        )
                        for record in payload.get("records", [])
                    ),
                    source=str(payload.get("source", "not supplied")),
                    coverage=dict(payload.get("coverage", {})),
                )
            config = ForecastEvaluationConfig(
                train_size=int(train_size),
                test_size=int(test_size),
                final_test_size=int(study_final_size),
                horizons=tuple(int(value) for value in study_horizons),
                targets=(study_target,),
                models=tuple(study_models),
                include_ensembles=bool(include_ensembles),
            )
            st.session_state["forecast_study_result"] = evaluate_asset_forecasts(
                prices,
                asset,
                study_market,
                config=config,
                universe=universe,
                provenance={
                    "provider": "dashboard data loader",
                    "data_classification": "source provenance not independently verified",
                },
            )
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Comprehensive evaluation failed: {exc}")

    study_report = st.session_state.get("forecast_study_result")
    if study_report is not None:
        rows = []
        fold_rows = []
        for target_name, horizon_results in study_report["results"].items():
            for horizon_name, model_results in horizon_results.items():
                for model_name, result in model_results.items():
                    if result["status"] != "evaluated":
                        rows.append({
                            "target": target_name,
                            "horizon": int(horizon_name),
                            "model": model_name,
                            "status": result["status"],
                            "reason": result["reason"],
                        })
                        continue
                    metrics = result["final_test"]["metrics"]
                    baseline = result["final_test"]["baselines"]
                    score_keys = (
                        ("mae", "rmse", "r2", "directional_accuracy")
                        if target_name == "return"
                        else ("accuracy", "precision", "recall", "f1", "roc_auc", "brier_score")
                    )
                    row = {
                        "target": target_name,
                        "horizon": int(horizon_name),
                        "model": model_name,
                        "status": result["status"],
                        "final_test_n": result["final_test"]["sample_count"],
                        "walk_forward_n": result["walk_forward"]["out_of_sample_sample_count"],
                        "folds": len(result["walk_forward"]["folds"]),
                    }
                    row.update({
                        name: format_metric(
                            name, metrics.get(name), percentage=target_name == "return"
                        )
                        for name in score_keys
                    })
                    baseline_metrics = (
                        {
                            "zero_return": ("mae", "rmse"),
                            "historical_mean_return": ("mae", "rmse"),
                            "last_observed_horizon_return": ("mae", "rmse"),
                        }
                        if target_name == "return"
                        else {
                            "training_prevalence": ("accuracy", "brier_score"),
                            "neutral_probability": ("accuracy", "brier_score"),
                            "last_observed_direction": ("accuracy", "brier_score"),
                        }
                    )
                    for baseline_name, metric_names in baseline_metrics.items():
                        for metric_name in metric_names:
                            row[f"baseline_{baseline_name}_{metric_name}"] = format_metric(
                                metric_name,
                                baseline[baseline_name].get(metric_name),
                                percentage=target_name == "return",
                            )
                    if target_name == "return":
                        comparison = compare_regression_baselines(metrics, baseline)
                        row["baseline_assessment"] = baseline_comparison_text(comparison)
                    rows.append(row)
                    for fold in result["walk_forward"]["folds"]:
                        fold_rows.append({
                            "target": target_name,
                            "horizon": int(horizon_name),
                            "model": model_name,
                            **fold,
                        })
        st.caption(
            f"{study_report['market']} | {study_report['asset']} | "
            f"dataset SHA-256 {study_report['dataset']['fingerprint_sha256']}"
        )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        with st.expander("Walk-forward fold boundaries and sample counts"):
            st.dataframe(pd.DataFrame(fold_rows), hide_index=True, use_container_width=True)
        st.download_button(
            "Export reproducible JSON report",
            data=json.dumps(study_report, indent=2, sort_keys=True, default=str),
            file_name=f"{study_report['market'].lower().replace(' ', '_')}_{asset.lower()}_forecast.json",
            mime="application/json",
            key="forecast_study_export",
        )
        for limitation in study_report["limitations"]:
            st.caption(f"- {limitation}")

    st.markdown("**Forecast history and evaluation**")
    history = store.list_predictions(limit=30)
    if not history:
        st.caption("No recorded forecasts yet.")
    else:
        st.dataframe(pd.DataFrame([
            {
                "prediction_id": record["prediction_id"],
                "asset": record["asset"],
                "model": record["model"],
                "target": record["target"],
                "horizon": record["horizon"],
                "cutoff": record["information_cutoff"],
                "predicted": record.get("predicted_value"),
                "probability": record.get("predicted_probability"),
                "actual": record.get("actual_value"),
                "status": record["status"],
            }
            for record in history
        ]), hide_index=True, use_container_width=True)
        if st.button("Evaluate pending predictions for the selected asset", key="forecast_evaluate"):
            try:
                prices = load_ticker(asset, start_date, None)
                if prices is None or prices.empty:
                    raise ValueError(f"no price history for {asset}")
                result = store.evaluate_pending(asset, prices)
                st.success(f"Evaluated {result['evaluated']}; still pending {result['still_pending']}.")
                summary = store.evaluation_summary(asset=asset)
                st.json(summary)
                evaluated_records = [record for record in store.list_predictions(
                    asset=asset, limit=1000,
                ) if record["status"] == "evaluated"]
                if evaluated_records:
                    kind = "classification" if any(r["target"] == "direction" for r in evaluated_records) else "regression"
                    monitoring = monitor_model(evaluated_records, kind=kind, window=10)
                    if monitoring.get("available"):
                        st.markdown("**Model monitoring**")
                        st.json(monitoring)
                        for alert in monitoring["alerts"]:
                            st.warning(f"{alert['type']}: {alert['description']}")
                        if not monitoring["alerts"]:
                            st.caption("No statistically and materially significant degradation alerts.")
            except ValueError as exc:
                st.error(f"Evaluation failed: {exc}")
