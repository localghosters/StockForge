"""Portfolio intelligence workspace: risk decomposition, stress, scenarios and rebalancing."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio.intelligence import (
    risk_decomposition,
    scenario_analysis,
    stress_test,
    suggest_rebalance,
    worst_historical_window,
)
from research.market_intelligence import align_returns


def render_portfolio_intelligence_tab(load_ticker, default_tickers, start_date) -> None:
    st.subheader("Portfolio intelligence")
    st.caption(
        "Risk decomposition, hypothetical stress scenarios and research rebalancing suggestions built on "
        "the existing portfolio analytics. Outputs are estimates under documented assumptions and no "
        "orders are placed or executed."
    )
    choices = sorted(set((default_tickers or ["SPY"]) + ["SPY", "QQQ", "TLT", "GLD"]))
    assets = st.multiselect("Portfolio assets", choices,
                            default=[item for item in (default_tickers or [])[:3] if item] or ["SPY"],
                            key="pintel_assets")
    default_weights = (json.dumps({asset: round(1 / max(1, len(assets)), 4) for asset in assets})
                       if assets else "{}")
    c1, c2 = st.columns(2)
    with c1:
        weights_text = st.text_area("Current / target weights (JSON)", value=default_weights,
                                    height=90, key="pintel_weights")
    with c2:
        shocks_text = st.text_area(
            "Scenario shocks (JSON, fractional price moves)",
            value=json.dumps({asset: -0.10 for asset in assets}) if assets else "{}",
            height=90, key="pintel_shocks",
        )
    c3, c4, c5 = st.columns(3)
    with c3:
        portfolio_value = st.number_input("Portfolio value", 1000.0, value=100000.0, step=1000.0,
                                          key="pintel_value")
    with c4:
        fee = st.number_input("Fee rate", 0.0, 0.05, 0.001, step=0.0005, format="%.4f", key="pintel_fee")
    with c5:
        max_weight = st.number_input("Maximum weight", 0.05, 1.0, 0.50, step=0.05, key="pintel_max_weight")
    run = st.button("Run portfolio intelligence", type="primary", key="pintel_run")
    if run:
        try:
            if not assets:
                raise ValueError("select at least one asset")
            weights = json.loads(weights_text)
            if not isinstance(weights, dict) or not weights:
                raise ValueError("weights must be a non-empty JSON mapping")
            shocks = json.loads(shocks_text)
            if not isinstance(shocks, dict) or not shocks:
                raise ValueError("shocks must be a non-empty JSON mapping")
            prices_map = {}
            for asset in assets:
                frame = load_ticker(asset, start_date, None)
                if frame is None or frame.empty:
                    raise ValueError(f"no price history for {asset}")
                prices_map[asset] = frame
            returns = align_returns(prices_map)
            decomposition = risk_decomposition(returns, weights)
            stress = stress_test(weights, returns, portfolio_value=float(portfolio_value))
            stress["worst_historical_window"] = worst_historical_window(
                weights, returns, window=20, portfolio_value=float(portfolio_value),
            )
            scenario = scenario_analysis(weights, shocks, portfolio_value=float(portfolio_value))
            rebalance = suggest_rebalance(
                weights, weights, fee_rate=float(fee), max_weight=float(max_weight),
                asset_returns=returns, portfolio_value=float(portfolio_value),
            )
            st.session_state["pintel_result"] = {
                "decomposition": decomposition,
                "stress": stress,
                "scenario": scenario,
                "rebalance": rebalance,
            }
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            st.error(f"Portfolio intelligence failed: {exc}")
    result = st.session_state.get("pintel_result")
    if result is None:
        return
    decomposition = result["decomposition"]
    st.markdown("**Risk decomposition**")
    cols = st.columns(3)
    cols[0].metric("Annualized volatility",
                   f"{decomposition['portfolio']['annualized_volatility']:.2%}")
    cols[1].metric("Concentration HHI",
                   f"{decomposition['portfolio']['concentration']['concentration_hhi']:.3f}")
    cols[2].metric("Effective assets",
                   f"{decomposition['portfolio']['concentration']['effective_number_of_assets']:.2f}")
    table = pd.DataFrame(decomposition["risk_contributions"])
    st.dataframe(table, hide_index=True, use_container_width=True)
    figure = go.Figure(go.Bar(
        x=table["asset"], y=table["component_risk_pct"], name="Component risk share",
    ))
    figure.update_layout(height=300, title="Risk contributions share", yaxis_tickformat=".1%")
    st.plotly_chart(figure, use_container_width=True, key="pintel_risk_plot")
    st.markdown("**Stress scenarios**")
    stress_rows = []
    for scenario in result["stress"]["scenarios"]:
        if scenario["status"] == "completed" and scenario["type"] == "shock":
            stress_rows.append({
                "scenario": scenario["name"],
                "portfolio_return": scenario["portfolio_return"],
                "estimated_value_change": scenario["estimated_value_change"],
                "potential_drawdown": scenario["potential_drawdown"],
            })
        elif scenario["status"] == "completed":
            stress_rows.append({
                "scenario": scenario["name"],
                "portfolio_volatility_before": scenario["portfolio_volatility_before"],
                "portfolio_volatility_after": scenario["portfolio_volatility_after"],
            })
        else:
            stress_rows.append({"scenario": scenario["name"], "error": scenario.get("error")})
    st.dataframe(pd.DataFrame(stress_rows), hide_index=True, use_container_width=True)
    worst = result["stress"]["worst_historical_window"]
    st.caption(f"Worst historical {worst['window']}-day window: {worst['start'][:10]} to "
               f"{worst['end'][:10]}, return {worst['portfolio_return']:.2%}")
    st.markdown("**User scenario**")
    scenario = result["scenario"]
    st.metric("Estimated value change", f"{scenario['estimated_value_change']:.2f}",
              f"{scenario['portfolio_return']:.2%}")
    st.json(scenario)
    st.markdown("**Rebalancing research suggestion**")
    st.json(result["rebalance"])
    st.caption("No trades were executed. Rebalancing results are suggestions with explicit trade-offs.")
