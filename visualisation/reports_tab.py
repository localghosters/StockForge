"""Research reports workspace: assemble, read and download a structured report."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from reporting.models import validate_report
from research.forecast_store import ForecastStore
from research.market_intelligence import market_condition_summary
from research.reporting import export_research_report, generate_research_report, render_markdown_report


def render_reports_tab(load_ticker, default_asset, start_date, fee, cash_rate) -> None:
    st.subheader("Research reports")
    st.caption(
        "Generate a readable and machine-readable snapshot of market conditions, recorded forecasts, "
        "prediction-versus-actual history, model limitations and data-quality warnings. Reports are "
        "research records and never trigger orders."
    )
    asset = st.text_input("Asset", value=default_asset or "SPY", key="report_asset").strip().upper()
    benchmark = st.text_input("Benchmark (optional)", value="", key="report_benchmark").strip().upper()
    include_forecasts = st.checkbox("Include recorded forecast evaluation", value=True,
                                    key="report_forecasts")
    if st.button("Build research report", type="primary", key="report_build"):
        try:
            prices = load_ticker(asset, start_date, None)
            if prices is None or prices.empty:
                raise ValueError(f"no price history for {asset}")
            prices_map = {asset: prices}
            benchmark_name = benchmark or None
            if benchmark_name and benchmark_name != asset:
                frame = load_ticker(benchmark_name, start_date, None)
                if frame is not None and not frame.empty:
                    prices_map[benchmark_name] = frame
            store = ForecastStore()
            records = store.list_predictions(asset=asset, limit=200)
            evaluation = store.evaluation_summary(asset=asset) if include_forecasts else None
            prediction_rows = [
                {
                    "prediction_id": record["prediction_id"],
                    "model": record["model"],
                    "target": record["target"],
                    "horizon": record["horizon"],
                    "timestamp": record["prediction_timestamp"],
                    "predicted_value": record.get("predicted_value"),
                    "predicted_probability": record.get("predicted_probability"),
                    "actual_value": record.get("actual_value"),
                    "status": record["status"],
                }
                for record in records if record["status"] == "evaluated"
            ]
            summary = market_condition_summary(
                prices_map, asset, benchmark=benchmark_name, forecast_summary=evaluation,
            )
            report = generate_research_report(
                asset=asset,
                data_status=summary.get("data_status"),
                market_summary=summary,
                forecasts={
                    "evaluation_summary": evaluation,
                    "recorded_predictions": len(records),
                },
                prediction_vs_actual=prediction_rows,
                warnings=summary.get("warnings"),
            )
            report["sections"]["execution_assumptions"] = {
                "fee_rate": float(fee), "cash_rate": float(cash_rate),
            }
            st.session_state["report_result"] = report
        except ValueError as exc:
            st.error(f"Report generation failed: {exc}")
    report = st.session_state.get("report_result")
    if report is None:
        return
    validated_report = validate_report(report)
    st.caption(
        f"Validated report schema: {validated_report['report_schema']} "
        f"version {validated_report['schema_version']} · "
        f"ID {validated_report['report_id']}"
    )
    markdown = render_markdown_report(report)
    st.markdown(markdown)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download report (Markdown)", data=markdown,
            file_name=f"stockforge_report_{report.get('asset')}.md", mime="text/markdown",
            key="report_download_md",
        )
    with c2:
        st.download_button(
            "Download report (JSON)",
            data=json.dumps(
                validated_report,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            file_name=f"stockforge_report_{report.get('asset')}.json", mime="application/json",
            key="report_download_json",
        )
