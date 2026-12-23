"""Market intelligence workspace: regimes, volatility and aligned cross-asset analysis."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from research.market_intelligence import (
    classify_market_regimes,
    correlation_matrix,
    market_condition_summary,
)


def render_market_intelligence_tab(load_ticker, default_tickers, start_date) -> None:
    st.subheader("Market intelligence")
    st.caption(
        "Descriptive historical market conditions: trend/range/volatility regimes, volatility clustering, "
        "and aligned cross-asset relationships. Regime labels describe the past and do not predict the future."
    )
    asset = st.text_input("Asset", value=(default_tickers[0] if default_tickers else "SPY"),
                          key="intel_asset").strip().upper()
    choices = sorted(set((default_tickers or ["SPY"]) + ["SPY", "QQQ", "TLT", "GLD"]))
    basket = st.multiselect("Cross-asset basket", choices,
                            default=[item for item in (default_tickers or [])[:3] if item] or ["SPY"],
                            key="intel_basket")
    benchmark = st.selectbox("Benchmark (optional)", ["None"] + choices, key="intel_benchmark")
    if st.button("Analyse market conditions", type="primary", key="intel_run"):
        try:
            prices = load_ticker(asset, start_date, None)
            if prices is None or prices.empty:
                raise ValueError(f"no price history for {asset}")
            regimes = classify_market_regimes(prices)
            prices_map = {asset: prices}
            for name in basket:
                if name != asset:
                    frame = load_ticker(name, start_date, None)
                    if frame is not None and not frame.empty:
                        prices_map[name] = frame
            benchmark_name = None if benchmark == "None" else benchmark
            if benchmark_name and benchmark_name not in prices_map:
                frame = load_ticker(benchmark_name, start_date, None)
                if frame is not None and not frame.empty:
                    prices_map[benchmark_name] = frame
            st.session_state["intel_result"] = {
                "asset": asset,
                "regimes": regimes,
                "summary": market_condition_summary(
                    prices_map, asset, benchmark=benchmark_name,
                ),
                "prices_map": prices_map,
            }
        except ValueError as exc:
            st.error(f"Market analysis failed: {exc}")

    result = st.session_state.get("intel_result")
    if result is None:
        return
    asset = result["asset"]
    regimes = result["regimes"]
    summary = result["summary"]
    st.markdown(f"**{asset} as of {summary['as_of']}**")
    cols = st.columns(4)
    cols[0].metric("Regime", summary["trend"]["regime"])
    cols[1].metric("Trend direction", summary["trend"]["trend_direction"])
    cols[2].metric("Volatility regime", str(summary["volatility"].get("regime", "unknown")))
    cols[3].metric("Volatility percentile", f"{summary['volatility'].get('percentile_latest') or 0:.2%}")
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=regimes.index, y=regimes["close"], mode="lines", name="Close"))
    for regime, colour in (("TREND", "rgba(46,160,67,0.12)"), ("RANGE", "rgba(56,139,253,0.12)"),
                           ("CRISIS", "rgba(248,81,73,0.15)")):
        runs = (regimes["regime"] != regimes["regime"].shift()).cumsum()
        for _, chunk in regimes[regimes["regime"] == regime].groupby(runs):
            figure.add_vrect(x0=chunk.index[0], x1=chunk.index[-1], fillcolor=colour, line_width=0)
    figure.update_layout(height=360, title=f"{asset}: price with historical regime shading")
    st.plotly_chart(figure, use_container_width=True, key="intel_regime_chart")
    vol_figure = go.Figure()
    vol_figure.add_trace(go.Scatter(
        x=regimes.index, y=regimes["rolling_volatility"], mode="lines", name="Rolling annualized volatility",
    ))
    vol_figure.update_layout(height=280, title="Rolling volatility")
    st.plotly_chart(vol_figure, use_container_width=True, key="intel_vol_chart")
    st.markdown("**Regime summary**")
    st.json(summary["regime"])
    st.markdown("**Recent returns, trend and volatility**")
    st.json({
        "recent_returns": summary["recent_returns"],
        "trend": summary["trend"],
        "volatility": {key: value for key, value in summary["volatility"].items()
                       if key not in {"clustering", "ewma"}},
        "clustering": summary["volatility"].get("clustering"),
        "ewma": summary["volatility"].get("ewma"),
    })
    if summary.get("benchmark_comparison"):
        st.markdown("**Benchmark comparison**")
        st.json(summary["benchmark_comparison"])
    prices_map = result["prices_map"]
    if len(prices_map) >= 2:
        try:
            matrix = correlation_matrix(prices_map)
            st.markdown("**Aligned correlation matrix**")
            heat = px.imshow(matrix.round(3), text_auto=True, zmin=-1, zmax=1,
                             color_continuous_scale="RdBu_r", title="Return correlation")
            st.plotly_chart(heat, use_container_width=True, key="intel_corr_chart")
            if summary.get("benchmark_comparison") is not None:
                st.caption(f"Aligned observations: {summary['correlation_context'].get('aligned_observations')}")
        except ValueError as exc:
            st.info(f"Correlation unavailable: {exc}")
    for warning in summary.get("warnings", []):
        st.warning(warning)
    st.caption(summary["disclaimer"])
