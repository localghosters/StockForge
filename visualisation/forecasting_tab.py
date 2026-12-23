"""Forecasting lab: generate forecasts, compare models, evaluate and monitor predictions."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from research.forecast_store import ForecastStore
from research.forecasting import (
    TARGET_KINDS,
    generate_forecast,
    walk_forward_compare_models,
    walk_forward_ensemble_evaluate,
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
        st.json(details["aggregate"])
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
        st.markdown("**Model comparison (identical chronological folds)**")
        rows = []
        for name, result in comparison["models"].items():
            rows.append({
                "model": name,
                **{key: result["aggregate"].get(key) for key in
                   ("mae", "rmse", "accuracy", "brier_score", "log_loss")},
            })
        rows.append({
            "model": "ensemble",
            **{key: ensemble["aggregate"].get(key) for key in
               ("mae", "rmse", "accuracy", "brier_score", "log_loss")},
        })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Ranking metric: {comparison['ranking_metric']} (lower is better). "
                   f"Ensemble method: {ensemble['ensemble_method']}; weights use inner validation only. "
                   f"Mean disagreement std: {ensemble['disagreement']['mean_fold_std']:.6f}.")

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
