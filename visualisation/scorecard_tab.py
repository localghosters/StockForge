import secretshield

import pandas as pd
import streamlit as st

import config
from data.universe import UNIVERSES
from database.db import create_tables, load_scorecard_runs, save_scorecard_run
from research.scorecard import run_scorecard
from strategies.registry import DESCRIPTIONS, STRATEGIES
from visualisation.help_ui import field, heading, inline


@st.cache_data(show_spinner=False)
def _grade(strategy, universe, start, fee, borrow, adx_trend, adx_range, vol_cap, cash_rate=0.0):
    # regime.py reads config values at call time, so these overrides take effect.
    config.ADX_TREND, config.ADX_RANGE, config.VOL_CAP = adx_trend, adx_range, vol_cap
    return run_scorecard(strategy, universe, start, fee=fee, borrow=borrow, cash_rate=cash_rate)


def _summary_row(name, r):
    v = r["values"]
    return {
        "strategy": name,
        "stocks": r["stocks"],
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


def render_scorecard_tab(start, fee, borrow, adx_trend, adx_range, vol_cap, cash_rate=0.0):
    create_tables()
    heading("Scorecard", "card_tab")
    st.caption(
        "Grades each strategy with six pass or fail checks on a list of US stocks. Every stock gets an equal "
        "share, trades happen at the next open, and the period starts at the 'Scored from' date in the sidebar. "
        "Out of sample only counts if you chose the strategy settings before looking at this period."
    )

    left, right = st.columns([3, 2])
    names = list(STRATEGIES)
    chosen = field(
        "Strategies to grade", "card_strategies", st.multiselect, names, default=[names[0]], key="card_strategies",
        format_func=lambda n: f"{n}: {DESCRIPTIONS[n]}", container=left)
    universe = field(
        "Stock list", "card_universe", st.selectbox, list(UNIVERSES), key="card_universe",
        format_func=lambda u: f"{u} ({len(UNIVERSES[u])} stocks)", container=right)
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
                        r = _grade(name, universe, start, fee, borrow, adx_trend, adx_range, vol_cap, cash_rate)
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

    with st.expander("How to read this"):
        st.markdown(
            "- **Random timing p** is the most important row. It is the share of random timings that did as well "
            "as the real strategy, with the same exposure, holding periods and fees. It must stay below 0.15 "
            "while strategies are still in development; below 0.05 is the final goal.\n"
            "- **Sharpe low estimate** is the bottom of a 95% range for the Sharpe ratio. It must be above 0.\n"
            "- The controls `buy_and_hold` and `sma200` show what the market alone delivers. A real strategy "
            "should beat them.\n"
            "- **The stock lists `us_small` and `us_large` are today's large companies, picked with hindsight**, "
            "which flatters every strategy and buy and hold. `etf_assets` (diversified asset classes) is the honest list.\n"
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
        st.dataframe(history.round(3), width="stretch", hide_index=True)