import secretshield

import pandas as pd
import streamlit as st

from data.universe import UNIVERSES
from database.db import create_tables, load_scorecard_runs, save_scorecard_run
from research.scorecard import run_scorecard
from strategies.registry import DESCRIPTIONS, STRATEGIES
from visualisation.help_ui import field, heading, inline


@st.cache_data(show_spinner=False)
def _grade(strategy, universe, start, fee, borrow, cash_rate=0.0, extra_tickers=()):
    return run_scorecard(strategy, universe, start, fee=fee, borrow=borrow,
                         cash_rate=cash_rate, extra_tickers=extra_tickers)


def _summary_row(name, r):
    v = r["values"]
    return {
        "strategy": name,
        "assets": r["stocks"],
        "sharpe": round(v["sharpe"], 2),
        "sharpe low": round(v["sharpe_low"], 2),
        "trades": v["trades"],
        "random p": round(v["random_p"], 3),
        "luck goal met": "yes" if v.get("random_p_goal") else "no",
        "winning years": f"{v['years_good']} of {v['years_total']}",
        "sharpe, costs x2": round(v["stressed_sharpe"], 2),
        "checks passed": f"{r['passed']} of {r['total']}",
        "verdict": "QUALIFIES" if r["passed"] == r["total"] else "NOT YET",
    }


def _checks_frame(r):
    return pd.DataFrame([
        {"Check": name, "Result": value, "Needed": need, "Grade": "PASS" if ok else "FAIL"}
        for name, value, need, ok in r["checks"]
    ])


def _per_asset_frame(r):
    rows = []
    for ticker, values in r["per_asset"].items():
        rows.append({
            "Ticker": ticker,
            "Sharpe": round(values["sharpe"], 2),
            "CAGR": f"{values['cagr']:.1%}",
            "Max drawdown": f"{values['max_drawdown']:.1%}",
            "Exposure": f"{values['exposure']:.1%}",
            "Turnover": round(values["turnover"], 2),
            "Buy & hold Sharpe": round(values["buy_hold_sharpe"], 2),
            "Stress Sharpe": round(values["stressed_sharpe"], 2),
        })
    return pd.DataFrame(rows)


def render_scorecard_tab(start, fee, borrow, cash_rate=0.0, extra_tickers=()):
    create_tables()
    heading("Scorecard", "card_tab")
    st.caption(
        "Grades each strategy with six pass or fail checks on the default nine ETFs plus any tickers entered "
        "in the sidebar's Extra tickers field. Each ticker starts with equal capital and its weight then drifts; "
        "trades happen at the next open and incur the configured costs. "
        "The buy-and-hold comparison uses the same fill and fee assumptions. "
        "The period starts at the 'Scored from' date in the sidebar. "
        "Out of sample only counts if you chose the strategy settings before looking at this period."
    )

    left = st.container()
    names = list(STRATEGIES)
    chosen = field(
        "Strategies to grade", "card_strategies", st.multiselect, names, default=[names[0]], key="card_strategies",
        format_func=lambda n: f"{n}: {DESCRIPTIONS[n]}", container=left)
    universe = "etf_assets"
    extra_tickers = tuple(extra_tickers)
    st.caption(f"Assets: {', '.join([*UNIVERSES[universe], *extra_tickers])}")
    save_it = inline("card_save", st.checkbox, "Save these runs to the history table", value=True, key="card_save")
    st.caption(f"Starts {start}, fee {fee:.4f}, cash yield {cash_rate:.2%} (Sharpe is in excess of it). "
               "The first run downloads prices, so it can take a few minutes; later runs are fast.")

    if inline("run_scorecard", st.button, "Run scorecard", type="primary", key="btn_card"):
        if not chosen:
            st.info("Pick at least one strategy.")
        else:
            results = {}
            for name in chosen:
                try:
                    with st.spinner(f"Grading {name}..."):
                        r = _grade(name, universe, start, fee, borrow, cash_rate, extra_tickers)
                except Exception as e:
                    st.error(f"{name}: {e}")
                    continue
                if r is None:
                    st.warning(f"{name}: no stocks could be tested.")
                    continue
                results[name] = r
                if save_it:
                    save_scorecard_run(r)
            st.session_state["card_results"] = results

    results = st.session_state.get("card_results", {})
    if results:
        heading("Comparison", "card_comparison", level="bold")
        st.dataframe(pd.DataFrame([_summary_row(n, r) for n, r in results.items()]),
                     width="stretch", hide_index=True)
        for name, r in results.items():
            ok = r["passed"] == r["total"]
            title = f"{name}: {'QUALIFIES' if ok else 'NOT YET'} ({r['passed']} of {r['total']} checks)"
            with st.expander(title, expanded=len(results) == 1):
                if ok:
                    st.success("All checks passed. The next step is paper trading.")
                else:
                    st.warning(f"Passed {r['passed']} of {r['total']} checks.")
                heading("The six checks", "card_checks", level="bold", suffix=f"_{name}")
                st.dataframe(_checks_frame(r), width="stretch", hide_index=True)
                heading("Compared with buy and hold (information only, not graded)", "card_info",
                        level="bold", suffix=f"_{name}")
                st.dataframe(pd.DataFrame(r["info"], columns=["Measure", "Value"]),
                             width="stretch", hide_index=True)
                heading("Per-asset results", "card_asset_results", level="bold", suffix=f"_{name}")
                st.dataframe(_per_asset_frame(r), width="stretch", hide_index=True)

    with st.expander("How to read this"):
        st.markdown(
            "- **Random timing p** is the most important row. It is the share of random timings that did as well "
            "as the real strategy, with the same exposure, holding periods, fees, and borrow costs. It must stay below 0.15 "
            "while strategies are still in development; below 0.05 is the final goal.\n"
            "- **Sharpe low estimate** is the bottom of a 95% range for the Sharpe ratio. It must be above 0.\n"
            "- The controls `buy_and_hold` and `sma200` show what the market alone delivers. A real strategy "
            "should beat them.\n"
            "- The fixed nine-ETF basket covers diversified asset classes; dashboard extra tickers are appended "
            "to that base list. Each asset receives equal starting capital, then its weight drifts; there is no "
            "periodic basket rebalance.\n"
            "- The scorecard grades an absolute edge. A trend filter's value is mostly smaller drawdowns, which show as "
            "'worst fall' in the information table but are not graded.\n"
            "- Passing means worth paper trading, not will make money.\n"
            "- Each run is saved below, so you can compare ideas over time."
        )

    heading("Past scorecard runs", "card_history", level="bold")
    history = load_scorecard_runs()
    if history.empty:
        st.info("No saved runs yet.")
    else:
        st.dataframe(history.rename(columns={"stocks": "assets"}).round(3),
                     width="stretch", hide_index=True)