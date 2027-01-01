"""StockForge web dashboard (Streamlit + Plotly).

    pip install -r requirements.txt
    python stockforge.py dashboard        # or: streamlit run dashboard.py

After a backtest the regular dashboard shows Backtest Overview, Paper tracking, and
Scorecard. Monitoring and the other research views are in Advanced Dashboard.

Live tabs (Today's signals, Paper tracking) use the basket in config.py; the research tabs
use the sidebar settings and the same pipeline as main.py, so numbers match the CLI.
"""

import secretshield

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
from strategies import trend_filter, trend_breakout, mean_reversion, momentum
from backtesting.pipeline import SWEEP_METRICS, SWEEP_PARAMS, run_pipeline, sweep_grid
from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel
from portfolio.stops import ProfitActivatedStopConfig
from portfolio.metric_formatting import format_metric, format_metric_frame
from portfolio.risk_controls import (
    DrawdownControl,
    HoldingPeriodControl,
    LossLimitControl,
    PositionLimits,
    VolatilityTargetControl,
)
from data.fetch import download_prices
from database.db import create_tables, save_prices, load_prices, load_current
from live.rebalance import parse_holdings, plan_rebalance
from live.signals_today import (
    LOG as SIGNAL_LOG,
    apply_live_band,
    apply_live_drawdown_guard,
    build_signals,
    log_signals,
)
from live.track import run_tracker
from research.portfolio import (
    METHODS,
    evaluate_portfolio_prices,
    parse_mapping_assignments,
)
from data.evaluation import evaluation_profile
from data.markets import infer_market
from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    make_features,
    make_targets,
    walk_forward_evaluate,
)
from visualisation.alpaca_section import render_alpaca
from visualisation.data_quality import render_data_quality
from visualisation.help_ui import field, heading, inject_css, inline, metric, note
from visualisation.overview import capital_allocation, per_asset_table
from visualisation.scorecard_tab import render_scorecard_tab
from visualisation.optimisation_tab import render_optimisation_tab
from visualisation.intelligence_tab import render_market_intelligence_tab
from visualisation.forecasting_tab import render_forecasting_tab
from visualisation.portfolio_intelligence_tab import render_portfolio_intelligence_tab
from visualisation.reports_tab import render_reports_tab
from stockforge import __version__
from data.validate import data_quality_report
from data.universe import ETF_ASSETS
from portfolio.monitoring import monitoring_history
from papertrading.store import PaperTradingStore
from research.validation import make_research_report, export_research_report, render_research_report_markdown

st.set_page_config(page_title="StockForge", page_icon="📈", layout="wide")
inject_css()

BUY_ACTIONS = {"BUY", "COVER and BUY", "COVER"}
SELL_ACTIONS = {"SELL", "SHORT", "SELL and SHORT"}
REGIME_COLORS = {"TREND": "rgba(46,160,67,0.10)", "RANGE": "rgba(56,139,253,0.10)",
                 "CRISIS": "rgba(248,81,73,0.15)"}
ADVANCED_RATIO_KEYS = [
    "omega_ratio",
    "probabilistic_sharpe_ratio",
    "deflated_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "sharpe_t_statistic",
    "alpha_t_statistic",
]
STRATEGY_CHOICES = {  # label -> (strategy modules, parameter override)
    "Trend filter (50/100/200 baseline)": ([trend_filter], {"trend_filter": {
        "lookbacks": config.LIVE_LOOKBACKS,
        "target_vol": config.LIVE_VOL_TARGET,
        "band": config.LIVE_BAND,
    }},),
    "Trend filter 50/100/200": ([trend_filter], {}),
    "Trend filter + 10% vol target": ([trend_filter], {"trend_filter": {"target_vol": 0.10}}),
    "Donchian breakout (20/10)": ([trend_breakout], None),
    "RSI(2) mean reversion": ([mean_reversion], None),
    "12-1 month momentum": ([momentum], {}),
}


def collect_backtest_results(tickers, runner):
    """Run independent assets, retaining only verified successes and explicit failures."""
    out = {}
    failed = {}
    for ticker in tickers:
        try:
            result = runner(ticker)
            if result is None:
                failed[ticker] = "no data found"
            elif not isinstance(result, dict) or "result" not in result:
                failed[ticker] = "backtest returned no result frame"
            else:
                frame = result["result"]
                integrity = frame.attrs.get("integrity")
                summary = result.get("summary")
                has_canonical_report = (
                    isinstance(summary, dict) and "canonical_report" in summary
                )
                canonical_report = (
                    summary.get("canonical_report")
                    if has_canonical_report else None
                )
                report_integrity = (
                    canonical_report.get("integrity")
                    if isinstance(canonical_report, dict) else None
                )
                if (
                    not isinstance(integrity, dict)
                    or integrity.get("status") != "verified"
                    or (
                        has_canonical_report
                        and (
                            not isinstance(canonical_report, dict)
                            or not isinstance(report_integrity, dict)
                            or report_integrity.get("status") != "verified"
                        )
                    )
                ):
                    failed[ticker] = "backtest failed independent integrity verification"
                else:
                    out[ticker] = result
        except Exception as exc:
            failed[ticker] = str(exc)
    return out, failed


# ---------------------------------------------------------------- data/run
@st.cache_data(show_spinner=False, ttl=3600)
def load_ticker(ticker, start, end):
    create_tables()
    raw = download_prices(ticker, start, end)
    if raw.empty:
        return None
    save_prices(ticker, raw)
    return load_current(ticker, raw)


@st.cache_data(show_spinner=False)
def run_one(ticker, eval_start, capital, fee, borrow, short,
            adx_trend, adx_range, vol_cap, strategy_params, fill="next_open",
            strategy_name=None, cash_rate=0.0, spread_bps=0.0, slippage_bps=0.0):
    # regime.py reads config.X at call time, so these affect descriptive labels.
    config.ADX_TREND, config.ADX_RANGE, config.VOL_CAP = adx_trend, adx_range, vol_cap
    prices = load_ticker(ticker, config.START_DATE, config.END_DATE)
    if prices is None:
        return None
    modules, override = STRATEGY_CHOICES.get(
        strategy_name, STRATEGY_CHOICES["Trend filter (50/100/200 baseline)"]
    )
    params = strategy_params if override is None else override
    return run_pipeline(prices, eval_start, capital, fee, borrow, short, params, fill, modules,
                        cash_rate=cash_rate, asset=ticker,
                        execution_cost=ExecutionCostModel(
                            commission_percent=fee,
                            spread_bps=spread_bps,
                            slippage_bps=slippage_bps,
                        ))


# ----------------------------------------------------------------- figures
def regime_spans(regime):
    runs = (regime != regime.shift()).cumsum()
    for _, chunk in regime.groupby(runs):
        if chunk.iloc[0] in REGIME_COLORS:
            yield chunk.index[0], chunk.index[-1], chunk.iloc[0]


def detail_figure(res, actions, show_regimes):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.55, 0.28, 0.17],
                        subplot_titles=("Price & actions", "Equity vs buy & hold", "Drawdown"))
    fig.add_trace(go.Candlestick(x=res.index, open=res["open"], high=res["high"],
                                 low=res["low"], close=res["close"], name="Price",
                                 showlegend=False), row=1, col=1)
    if len(actions):
        for names, symbol, color, label in (
                (BUY_ACTIONS, "triangle-up", "#2ea043", "Buy / cover"),
                (SELL_ACTIONS, "triangle-down", "#f85149", "Sell / short")):
            a = actions[actions["action"].isin(names)]
            fig.add_trace(go.Scatter(
                x=a["date"], y=a["price"], mode="markers", name=label,
                marker=dict(symbol=symbol, size=11, color=color, line=dict(width=1, color="white")),
                text=a["action"] + " (" + a["regime"].astype(str) + ")",
                hovertemplate="%{x|%Y-%m-%d}<br>%{text}<br>%{y:.2f}<extra></extra>"),
                row=1, col=1)
    fig.add_trace(go.Scatter(x=res.index, y=res["equity"], name="Strategy"), row=2, col=1)
    fig.add_trace(go.Scatter(x=res.index, y=res["buy_hold"], name="Buy & hold",
                             line=dict(dash="dot")), row=2, col=1)
    for col, name in (("equity", "Strategy"), ("buy_hold", "Buy & hold")):
        dd = res[col] / res[col].cummax() - 1
        fig.add_trace(go.Scatter(x=res.index, y=dd, name=f"{name} DD", fill="tozeroy",
                                 showlegend=False, opacity=0.5), row=3, col=1)
    if show_regimes:
        for x0, x1, reg in regime_spans(res["regime"]):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=REGIME_COLORS[reg], line_width=0,
                          layer="below", row=1, col=1)
    fig.update_layout(height=820, hovermode="x unified", xaxis_rangeslider_visible=False,
                      margin=dict(t=40, b=10), legend=dict(orientation="h", y=1.04))
    fig.update_yaxes(tickformat=".0%", row=3, col=1)
    return fig


def overview_figure(out):
    fig = go.Figure()
    for t, o in out.items():
        s = o["result"]["equity"]
        fig.add_trace(go.Scatter(x=s.index, y=100 * s / s.iloc[0], name=t))
    fig.update_layout(height=430, hovermode="x unified", yaxis_title="Strategy equity, rebased to 100")
    return fig


def compare_figure(out):
    tickers = list(out)
    fig = go.Figure([
        go.Bar(name="Strategy", x=tickers, y=[out[t]["summary"]["total_return"] for t in tickers]),
        go.Bar(name="Buy & hold", x=tickers, y=[out[t]["summary"]["buy_hold_return"] for t in tickers]),
    ])
    fig.update_layout(barmode="group", height=340, yaxis_tickformat=".0%")
    return fig


@st.cache_data(show_spinner=False, ttl=900)
def live_loader(ticker, start, end=None):
    return download_prices(ticker, start, end)


# ----------------------------------------------------------------- sidebar
st.sidebar.title("📈 StockForge")
st.sidebar.caption("These settings drive the backtest views. Today's signals and Paper tracking use config.py.")
with st.sidebar:
    picked = field("Tickers", "tickers", st.multiselect, config.TICKERS, default=config.TICKERS)
    extra = field("Extra tickers (comma separated)", "extra_tickers", st.text_input, placeholder="TCS.NS, NVDA")
    tickers = picked + [t.strip().upper() for t in extra.split(",")
                        if t.strip() and t.strip().upper() not in picked]

    eval_start = field("Scored from", "scored_from", st.date_input,
                       pd.to_datetime(config.EVAL_START).date()).isoformat()
    capital = field("Starting capital", "capital", st.number_input, 1000.0,
                    value=float(config.INITIAL_CAPITAL), step=1000.0)
    fee = field("Fee rate", "fee", st.number_input, 0.0, 0.05, float(config.FEE_RATE),
                step=0.0005, format="%.4f")
    spread_bps = field("Spread (basis points)", "spread_bps", st.number_input,
                       0.0, 500.0, 0.0, step=1.0)
    slippage_bps = field("Slippage (basis points)", "slippage_bps", st.number_input,
                         0.0, 500.0, 0.0, step=1.0)
    short = inline("shorting", st.toggle, "Allow shorting", bool(config.ALLOW_SHORT))
    strategy_name = field("Strategy", "strategy", st.selectbox, list(STRATEGY_CHOICES))
    strategy_notes = {
        "Donchian breakout (20/10)": (
            "Standalone breakout using the windows below. Shorting follows the Allow shorting toggle. "
            "Experimental; not robustness-validated."
        ),
        "RSI(2) mean reversion": (
            "Standalone mean reversion using the RSI and exit settings below. Shorting follows the Allow shorting toggle. "
            "Experimental; not robustness-validated."
        ),
        "12-1 month momentum": (
            "Long-only 12-month momentum with the most recent month skipped. "
            "Experimental; not robustness-validated."
        ),
    }
    if strategy_name in strategy_notes:
        st.caption(strategy_notes[strategy_name])
    fill_label = field("Fill model", "fill", st.selectbox, ["Next open", "Next close"])
    fill = "next_open" if fill_label == "Next open" else "close"
    cash_rate = field("Cash yield (annual)", "cash_yield", st.number_input, 0.0, 0.25,
                      float(config.CASH_RATE), step=0.005, format="%.3f")
    borrow = field("Short borrow rate", "borrow", st.number_input, 0.0, 1.0,
                   float(config.SHORT_BORROW_RATE), step=0.005, format="%.3f", disabled=not short)

    with st.expander("Regime thresholds"):
        note("How days are labelled TREND, RANGE or CRISIS.", "regime_thresholds")
        adx_trend = field("ADX trend", "adx_trend", st.slider, 10, 50, int(config.ADX_TREND))
        adx_range = field("ADX range", "adx_range", st.slider, 5, 40, int(config.ADX_RANGE))
        vol_cap = field("Volatility cap (percentile)", "vol_cap", st.slider, 0.5, 1.0,
                        float(config.VOL_CAP), 0.01)
    with st.expander("Strategy parameters"):
        entry_w = field("Breakout entry window", "entry_window", st.slider, 5, 100, 20)
        exit_w = field("Breakout exit window", "exit_window", st.slider, 3, 60, 10)
        rsi_entry = field("Mean-reversion RSI entry", "rsi_entry", st.slider, 1, 30, 10)
        mr_exit = field("Mean-reversion exit window", "mr_exit", st.slider, 2, 20, 5)
    strategy_params = {"trend_breakout": {"entry_window": entry_w, "exit_window": exit_w},
                       "mean_reversion": {"rsi_entry": rsi_entry, "exit_window": mr_exit}}
    run = inline("run_backtest", st.button, "Run backtest", type="primary", stretch=True)

# --------------------------------------------------------------------- run
heading("StockForge", "app_start", level="title")
st.caption(f"v{__version__}  |  portfolio research, trend-following signals, paper tracking and backtests  |  "
           "not financial advice")
if run:
    with st.spinner("Running backtests..."):
        out, failed = collect_backtest_results(
            tickers,
            lambda ticker: run_one(
                ticker, eval_start, capital, fee, borrow, short,
                adx_trend, adx_range, vol_cap, strategy_params, fill, strategy_name,
                cash_rate, spread_bps, slippage_bps,
            ),
        )
    for ticker, reason in failed.items():
        st.error(f"{ticker}: backtest not displayed; {reason}")
    st.session_state["out"] = out
    st.session_state["run_info"] = {"tickers": list(tickers), "failed": failed}
out = st.session_state.get("out", {})
NEED_RUN = "Pick tickers in the sidebar and press **Run backtest** to fill this tab."

tab_over, tab_paper, tab_card = st.tabs(
    ["Backtest Overview", "Paper tracking", "Scorecard"])
# An expander rather than a separate page: everything inside still runs, so widget values
# and results survive when the section is closed.
advanced = st.expander("Advanced Dashboard")
(tab_today, tab_portfolio, tab_predict, tab_market, tab_validation, tab_metrics, tab_detail,
 tab_trades, tab_sweep, tab_optimise, tab_intel, tab_forecast, tab_pintel,
 tab_reports, tab_monitoring) = advanced.tabs(
    ["Today's signals", "Portfolio research", "Predictive & risk", "Market data",
     "Validation & reports", "All metrics", "Ticker detail", "Trades & export",
     "Parameter sweep", "Strategy research & optimisation", "Market intelligence",
     "Forecasting lab", "Portfolio intelligence", "Research reports", "Monitoring"])

with tab_today:
    heading("Today's target weights", "today_tab")
    drawdown_reduction = abs(config.LIVE_DRAWDOWN_REDUCTION) * 100
    drawdown_reactivation = abs(config.LIVE_DRAWDOWN_REACTIVATION) * 100
    st.caption(
        "Long-only trend filter on a diversified basket. Each asset gets up to an equal share, scaled by how many "
        f"of its configured moving averages the price is above; a {drawdown_reduction:g}% simulated portfolio "
        f"drawdown halves targets after 60 paper-trading days, restoring above {drawdown_reactivation:g}%. "
        "The rest is cash. "
        "Run it after the market closes. No orders are placed."
    )
    c1, c2 = st.columns([3, 1])
    live_pick = field("Basket", "basket", st.multiselect, list(config.LIVE_TICKERS),
                      default=list(config.LIVE_TICKERS), key="live_pick", container=c1)
    live_extra = field("Extra tickers (comma separated)", "live_extra", st.text_input, key="live_extra", container=c1)
    live_vt = field("Vol target (0 = off)", "vol_target", st.number_input, 0.0, 0.5,
                    float(config.LIVE_VOL_TARGET or 0.0), step=0.01, format="%.2f", key="live_vt", container=c2)
    live_band = field("Rebalance band (0 = off)", "band", st.number_input, 0.0, 0.5, float(config.LIVE_BAND),
                      step=0.05, format="%.2f", key="live_band", container=c2)
    log_it = inline("log_it", st.checkbox, "Append to the signal log (needed for the Paper tracking tab)",
                    value=True, key="log_it")
    if inline("compute_signals", st.button, "Compute today's signals", type="primary", key="btn_signals"):
        live_tickers = live_pick + [t.strip().upper() for t in live_extra.split(",")
                                    if t.strip() and t.strip().upper() not in live_pick]
        try:
            with st.spinner("Downloading prices..."):
                res = apply_live_band(
                    build_signals(live_tickers, live_vt or None, loader=live_loader), live_band
                )
                if SIGNAL_LOG.exists():
                    tracker = run_tracker(
                        SIGNAL_LOG,
                        fee_rate=config.LIVE_FEE_RATE,
                        cash_rate=config.CASH_RATE,
                        loader=live_loader,
                    )
                    res = apply_live_drawdown_guard(res, tracker["sim"]["paper_equity"])
                else:
                    res = apply_live_drawdown_guard(res, pd.Series(dtype=float))
            st.session_state["live_out"] = (res, log_signals(res) if log_it else res)
        except Exception as e:
            st.error(str(e))
    if "live_out" in st.session_state:
        res, shown = st.session_state["live_out"]
        latest = max(res["last_date"])
        st.caption(f"Latest price date in the data: {latest}")
        if (date.today() - latest).days > 4:
            st.warning("The latest price is more than 4 days old: the data provider may be behind, or the market was closed.")
        m1, m2 = st.columns(2)
        metric("Invested", f"{res['weight'].sum():.1%}", "m_invested", container=m1)
        metric("Cash", f"{1 - res['weight'].sum():.1%}", "m_cash", container=m2)
        heading("Target weights", "signals_table", level="bold")
        st.dataframe(shown.round(4), width="stretch", hide_index=True)
        heading("Weight by asset", "weights_chart", level="bold")
        fig = go.Figure(go.Bar(x=res["ticker"], y=res["weight"]))
        fig.update_layout(height=300, yaxis_tickformat=".0%", yaxis_title="target weight", margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        heading("Position sizing (optional; no orders are placed)", "sizing", level="bold")
        z1, z2 = st.columns(2)
        sizing_capital = z1.number_input("Portfolio value", 0.0, value=0.0, step=10000.0, key="live_capital")
        holdings_text = z2.text_area("Current holdings (optional, one TICKER,shares per line)", key="live_holdings")
        holdings = parse_holdings(holdings_text)
        if sizing_capital > 0 or holdings:
            try:
                plan = plan_rebalance(res, sizing_capital or None, holdings, fee_rate=config.LIVE_FEE_RATE)
                st.dataframe(plan["table"].round(4), width="stretch", hide_index=True)
                ps = plan["summary"]
                st.caption(f"Portfolio value {ps['capital']:,.0f} | invested after plan {ps['invested_after']:,.0f} | "
                           f"cash after {ps['cash_after']:,.0f} | {ps['n_trades']} trade(s), estimated cost {ps['est_cost']:,.0f}. "
                           "Last-close prices, one currency assumed.")
                for w in plan["warnings"]:
                    st.warning(w)
            except ValueError as e:
                st.info(str(e))

with tab_paper:
    heading("Paper portfolio vs buy & hold", "paper_tab")
    st.caption("Before your first logged signal, reconstructs daily targets from the configured live trend rule; "
               "after that, follows your logged signals. The reconstructed history is hypothetical, not actual "
               "paper-trading performance. Weights decided at a close take effect at the next open, every change "
               "pays the fee, and results are compared with equal-weight buy & hold. Judge over months, not days.")
    st.caption("To log signals, open Advanced Dashboard below, then Today's signals.")
    p1, p2 = st.columns(2)
    p_fee = field("Fee rate", "p_fee", st.number_input, 0.0, 0.05, float(config.LIVE_FEE_RATE), step=0.0005,
                  format="%.4f", key="p_fee", container=p1)
    p_cash = field("Cash yield (annual)", "p_cash", st.number_input, 0.0, 0.25, float(config.CASH_RATE),
                   step=0.005, format="%.3f", key="p_cash", container=p2)
    if inline("update_tracker", st.button, "Update tracker", type="primary", key="btn_track"):
        try:
            with st.spinner("Simulating..."):
                st.session_state["track"] = run_tracker(
                    fee_rate=p_fee, cash_rate=p_cash, loader=live_loader, reconstruct_history=True
                )
        except (FileNotFoundError, ValueError) as e:
            st.session_state.pop("track", None)
            st.info(str(e))
    if "track" in st.session_state:
        tr = st.session_state["track"]
        s_, sim = tr["summary"], tr["sim"]
        for w in tr["warnings"]:
            st.warning(w)
        pct = lambda x: "n/a" if x != x else f"{x:.1%}"
        k = st.columns(4)
        metric("Paper total return", pct(s_["paper_total"]), "m_paper_total", container=k[0],
               delta=f"{s_['paper_total'] - s_['bh_total']:+.1%} vs buy & hold")
        metric("Buy & hold total", pct(s_["bh_total"]), "m_bh_total", container=k[1])
        metric("Paper max drawdown", pct(s_["paper_max_dd"]), "m_paper_dd", container=k[2])
        metric("Buy & hold max drawdown", pct(s_["bh_max_dd"]), "m_bh_dd", container=k[3])
        heading("Equity and drawdown", "paper_chart", level="bold")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05,
                            subplot_titles=("Equity (start = 1)", "Drawdown"))
        fig.add_trace(go.Scatter(x=sim.index, y=sim["paper_equity"], name="Paper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sim.index, y=sim["bh_equity"], name="Buy & hold", line=dict(dash="dot")), row=1, col=1)
        for col, name in (("paper_equity", "Paper"), ("bh_equity", "Buy & hold")):
            fig.add_trace(go.Scatter(x=sim.index, y=sim[col] / sim[col].cummax() - 1, name=f"{name} DD",
                                     fill="tozeroy", showlegend=False, opacity=0.5), row=2, col=1)
        fig.update_layout(height=520, hovermode="x unified", margin=dict(t=40))
        fig.update_yaxes(tickformat=".0%", row=2, col=1)
        st.plotly_chart(fig, width="stretch")
        note(f"{s_['days']} trading days ({s_['start']} to {s_['end']}), {tr['signal_dates']} logged signal dates, "
             f"average invested {s_['avg_invested']:.0%}, turnover {s_['turnover_per_year']:.1f} per year.",
             "paper_line")
        heading("Current target weights", "paper_weights", level="bold")
        st.dataframe(tr["weights"].round(4), width="stretch")

with tab_portfolio:
    heading("Portfolio construction and risk", "portfolio_research_tab")
    st.caption(
        "Historical, long-only research only; allocations are not recommendations or forecasts. "
        "Targets use complete returns strictly before the period they earn. Returns are adjusted "
        "close-to-close, so overnight and intraday fills cannot be separated."
    )
    available_assets = list(dict.fromkeys([*config.LIVE_TICKERS, *config.TICKERS]))
    p1, p2, p3 = st.columns([2, 1, 1])
    portfolio_pick = field("Assets", "portfolio_assets", st.multiselect, available_assets,
                           default=list(config.LIVE_TICKERS), container=p1)
    portfolio_extra = field("Extra tickers", "portfolio_extra", st.text_input,
                            placeholder="IEF, EEM", container=p1)
    method_label = field(
        "Allocation method", "portfolio_method", st.selectbox,
        [
            "Equal weight", "Inverse volatility", "Minimum variance",
            "Maximum Sharpe", "Risk parity", "Risk budget", "Momentum",
        ],
        container=p2,
    )
    method_for_label = {
        "Equal weight": "equal_weight",
        "Inverse volatility": "inverse_volatility",
        "Minimum variance": "minimum_variance",
        "Maximum Sharpe": "maximum_sharpe",
        "Risk parity": "risk_parity",
        "Risk budget": "risk_budget",
        "Momentum": "momentum",
    }
    portfolio_risk_budget_text = ""
    if method_label == "Risk budget":
        portfolio_risk_budget_text = field(
            "Target risk shares",
            "portfolio_risk_budgets",
            st.text_input,
            placeholder="SPY=0.60, IEF=0.40",
            container=p2,
        )
    portfolio_frequency = field(
        "Rebalance frequency", "portfolio_frequency", st.selectbox,
        ["monthly", "weekly", "daily", "quarterly", "yearly"], container=p3,
    )
    portfolio_benchmark_alignment = field(
        "Benchmark date alignment",
        "portfolio_benchmark_alignment",
        st.selectbox,
        ["strict", "intersection"],
        container=p3,
    )
    q1, q2, q3, q4 = st.columns(4)
    portfolio_lookback = field("Lookback (observations)", "portfolio_lookback", st.number_input,
                               2, 2520, 126, container=q1)
    portfolio_min_obs = field("Minimum history", "portfolio_min_obs", st.number_input,
                              2, 2520, 60, container=q2)
    portfolio_start = field("Scored from", "portfolio_start", st.date_input,
                            pd.to_datetime(config.EVAL_START).date(), container=q3)
    portfolio_fee = field("Fee per traded notional", "portfolio_fee", st.number_input,
                          0.0, 0.05, float(config.LIVE_FEE_RATE), step=0.0005,
                          format="%.4f", container=q4)
    q5, q6, q7, q8 = st.columns(4)
    portfolio_cash = field("Annual cash yield", "portfolio_cash", st.number_input,
                           0.0, 0.25, float(config.CASH_RATE), step=0.005,
                           format="%.3f", container=q5)
    portfolio_min_weight = field("Minimum asset weight", "portfolio_min_weight", st.number_input,
                                 0.0, 1.0, 0.0, step=0.01, format="%.2f", container=q6)
    portfolio_max_weight = field("Maximum asset weight", "portfolio_max_weight", st.number_input,
                                 0.0, 1.0, 1.0, step=0.05, format="%.2f", container=q7)
    portfolio_cash_reserve = field("Minimum cash reserve", "portfolio_cash_reserve", st.number_input,
                                   0.0, 1.0, 0.0, step=0.05, format="%.2f", container=q8)
    group_col1, group_col2 = st.columns(2)
    portfolio_asset_groups = field(
        "Asset groups (optional)",
        "portfolio_asset_groups",
        st.text_input,
        placeholder="SPY=Equities, IEF=Rates",
        container=group_col1,
    )
    portfolio_group_limits = field(
        "Maximum group weights (optional)",
        "portfolio_group_limits",
        st.text_input,
        placeholder="Equities=0.60, Rates=0.50",
        container=group_col2,
    )
    q9, q10 = st.columns(2)
    portfolio_spread = field("Portfolio spread (basis points)", "portfolio_spread",
                             st.number_input, 0.0, 500.0, 0.0, step=1.0, container=q9)
    portfolio_slippage = field("Portfolio slippage (basis points)", "portfolio_slippage",
                               st.number_input, 0.0, 500.0, 0.0, step=1.0, container=q10)
    drawdown_guard_enabled = inline(
        "portfolio_drawdown_guard_enabled", st.checkbox,
        "Enable portfolio drawdown guard", value=True
    )
    portfolio_risk_controls = {}
    if drawdown_guard_enabled:
        r1, r2 = st.columns(2)
        risk_drawdown = field(
            "Drawdown reduction threshold", "risk_drawdown", st.number_input,
            -0.95, -0.01, config.LIVE_DRAWDOWN_REDUCTION, step=0.025, container=r1
        )
        risk_reduced_exposure = field(
            "Reduced exposure", "risk_reduced_exposure", st.number_input,
            0.0, 1.0, config.LIVE_DRAWDOWN_REDUCED_EXPOSURE, step=0.05, container=r2
        )
        portfolio_risk_controls["drawdown"] = DrawdownControl(
            reduction_threshold=float(risk_drawdown),
            warning_threshold=float(risk_drawdown) / 2,
            reactivation_threshold=float(risk_drawdown) / 2,
            reduced_multiplier=float(risk_reduced_exposure),
        )

    advanced_risk_controls_enabled = inline(
        "advanced_risk_controls_enabled", st.checkbox,
        "Enable additional exposure, loss, volatility and holding-period controls",
        value=False
    )
    if advanced_risk_controls_enabled:
        r1, r2 = st.columns(2)
        risk_max_position = field("Risk max position", "risk_max_position", st.number_input,
                                  0.0, 1.0, 1.0, step=0.05, container=r1)
        risk_max_exposure = field("Risk max exposure", "risk_max_exposure", st.number_input,
                                  0.0, 1.0, 1.0, step=0.05, container=r2)
        r5, r6, r7, r8 = st.columns(4)
        risk_daily_loss = field("Daily loss threshold", "risk_daily_loss", st.number_input,
                                -0.5, 0.0, -0.02, step=0.01, container=r5)
        risk_weekly_loss = field("Weekly loss threshold", "risk_weekly_loss", st.number_input,
                                 -0.8, 0.0, -0.05, step=0.01, container=r6)
        risk_monthly_loss = field("Monthly loss threshold", "risk_monthly_loss", st.number_input,
                                  -0.9, 0.0, -0.08, step=0.01, container=r7)
        risk_vol_target = field("Portfolio volatility target", "risk_vol_target", st.number_input,
                                0.01, 1.0, 0.10, step=0.01, container=r8)
        r9, r10 = st.columns(2)
        risk_holding_period = field("Maximum holding periods", "risk_holding_period", st.number_input,
                                    1, 2520, 252, container=r9)
        risk_cooldown = field("Holding cooldown periods", "risk_cooldown", st.number_input,
                              0, 2520, 5, container=r10)
        portfolio_risk_controls.update({
            "position_limits": PositionLimits(
                max_weight=float(risk_max_position),
                min_weight=0.0,
                max_gross_exposure=float(risk_max_exposure),
                max_net_exposure=float(risk_max_exposure),
            ),
            "loss_limits": LossLimitControl(
                daily_limit=float(risk_daily_loss),
                weekly_limit=float(risk_weekly_loss),
                monthly_limit=float(risk_monthly_loss),
            ),
            "volatility_target": VolatilityTargetControl(
                target=float(risk_vol_target), lookback=int(portfolio_lookback)
            ),
            "holding_period": HoldingPeriodControl(
                max_periods=int(risk_holding_period),
                cooldown_periods=int(risk_cooldown),
            ),
        })
    if inline("run_portfolio", st.button, "Run portfolio research", type="primary"):
        portfolio_tickers = list(dict.fromkeys(
            portfolio_pick + [ticker.strip().upper() for ticker in portfolio_extra.split(",")
                              if ticker.strip()]
        ))
        if not portfolio_tickers:
            st.warning("Select at least one asset.")
        elif portfolio_min_obs > portfolio_lookback:
            st.warning("Minimum history cannot exceed the lookback window.")
        else:
            try:
                with st.spinner("Loading adjusted prices and simulating portfolio..."):
                    price_frames = {
                        ticker: load_ticker(ticker, config.START_DATE, config.END_DATE)
                        for ticker in portfolio_tickers
                    }
                    missing_prices = [ticker for ticker, frame in price_frames.items() if frame is None]
                    if missing_prices:
                        raise ValueError(f"No price history for: {', '.join(missing_prices)}")
                    portfolio_market = infer_market(portfolio_tickers[0]).market
                    profile = evaluation_profile(portfolio_market)
                    benchmark_prices = load_ticker(
                        profile.benchmark, config.START_DATE, config.END_DATE
                    )
                    asset_groups = parse_mapping_assignments(
                        portfolio_asset_groups, name="asset groups"
                    )
                    group_limits = parse_mapping_assignments(
                        portfolio_group_limits,
                        name="group limits",
                        value_parser=float,
                    )
                    risk_budgets = parse_mapping_assignments(
                        portfolio_risk_budget_text,
                        name="risk budgets",
                        value_parser=float,
                    )
                    result = evaluate_portfolio_prices(
                        price_frames,
                        method=method_for_label[method_label],
                        lookback=portfolio_lookback,
                        min_observations=portfolio_min_obs,
                        rebalance=portfolio_frequency,
                        fee_rate=portfolio_fee,
                        cash_rate=portfolio_cash,
                        costs=ExecutionCostModel(
                            commission_percent=portfolio_fee,
                            spread_bps=portfolio_spread,
                            slippage_bps=portfolio_slippage,
                        ),
                        initial_capital=capital,
                        min_weight=portfolio_min_weight,
                        max_weight=portfolio_max_weight,
                        cash_reserve=portfolio_cash_reserve,
                        start=portfolio_start.isoformat(),
                        risk_controls=portfolio_risk_controls,
                        benchmark_prices=benchmark_prices,
                        benchmark_alignment=portfolio_benchmark_alignment,
                        asset_groups=asset_groups or None,
                        group_limits=group_limits or None,
                        risk_budgets=risk_budgets or None,
                    )
                    st.session_state["portfolio_research"] = result
            except ValueError as exc:
                st.error(f"Portfolio research failed: {exc}")

    if "portfolio_research" in st.session_state:
        pr = st.session_state["portfolio_research"]
        st.caption("Results below are from the last run; press Run portfolio research after changing controls.")
        for warning in pr["warnings"]:
            st.warning(warning)
        if not pr["risk_events"].empty:
            heading("Protective risk-control events", "portfolio_risk_events", level="bold")
            st.dataframe(pr["risk_events"].tail(250), width="stretch", hide_index=True)
        psummary = pd.DataFrame(pr["metrics"]).T
        comparison_columns = [
            "total_return", "annual_return", "annualized_volatility", "sharpe",
            "sortino", "calmar", "max_drawdown", "current_drawdown",
            "average_invested_exposure", "average_cash_exposure", "turnover_per_year",
            "concentration_hhi", "effective_number_of_assets", "largest_weight",
        ]
        heading("Portfolio vs benchmarks", "portfolio_comparison", level="bold")
        st.dataframe(psummary[comparison_columns].round(4), width="stretch")
        relative_risk = {
            key: pr["risk"].get(key)
            for key in (
                "benchmark_beta",
                "annualized_tracking_error",
                "information_ratio",
                "annualized_alpha",
                "max_drawdown_duration",
                "current_drawdown_duration",
            )
            if key in pr["risk"]
        }
        historical_tail = pr["risk"]["historical_tail_risk"]
        relative_risk.update({
            "historical_95_var": historical_tail["var"],
            "historical_95_expected_shortfall": historical_tail["cvar"],
        })
        parametric_tail = pr["risk"]["parametric_tail_risk"]
        if parametric_tail.get("available", True):
            relative_risk.update({
                "normal_95_var": parametric_tail["var"],
                "normal_95_expected_shortfall": parametric_tail["cvar"],
            })
        if relative_risk:
            heading("Benchmark-relative and drawdown risk", "portfolio_relative_risk", level="bold")
            st.dataframe(
                pd.DataFrame([relative_risk], index=["Selected portfolio"]).round(4),
                width="stretch",
            )

        left, right = st.columns(2)
        latest_weights = pr["weights"].iloc[-1].sort_values(ascending=False)
        heading("Latest simulated allocation", "portfolio_weights", level="bold", container=left)
        left.plotly_chart(
            go.Figure(go.Bar(x=latest_weights.index, y=latest_weights.values))
            .update_layout(height=320, yaxis_tickformat=".0%", yaxis_title="weight", margin=dict(t=20)),
            width="stretch",
        )
        heading("Latest asset risk contributions", "portfolio_risk_contributions",
                level="bold", container=left)
        left.dataframe(pr["risk_contributions"].round(4), width="stretch")

        heading("Historical correlation", "portfolio_correlations", level="bold", container=right)
        corr = pr["correlation"]
        right.plotly_chart(
            go.Figure(go.Heatmap(z=corr.values, x=list(corr.columns), y=list(corr.index),
                                 zmin=-1, zmax=1, colorscale="RdBu", colorbar=dict(title="corr")))
            .update_layout(height=360, margin=dict(t=20)),
            width="stretch",
        )
        pfig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                             vertical_spacing=0.05, subplot_titles=("Equity (start = 1)", "Drawdown"))
        for name, label, dash in (
            ("portfolio", "Selected method", "solid"),
            ("equal_weight", "Equal weight", "dot"),
            ("buy_hold", "Buy & hold", "dash"),
        ):
            pfig.add_trace(
                go.Scatter(x=pr["daily"].index, y=pr["daily"][f"{name}_equity"],
                           name=label, line=dict(dash=dash)),
                row=1, col=1,
            )
            pfig.add_trace(
                go.Scatter(x=pr["daily"].index, y=pr["daily"][f"{name}_drawdown"],
                           name=f"{label} drawdown", fill="tozeroy", showlegend=False, opacity=0.4),
                row=2, col=1,
            )
        pfig.update_layout(height=620, hovermode="x unified", margin=dict(t=40))
        pfig.update_yaxes(tickformat=".0%", row=2, col=1)
        heading("Equity and drawdown", "portfolio_equity", level="bold")
        st.plotly_chart(pfig, width="stretch")
        rolling_risk = pr["rolling_risk"].dropna(how="all")
        if not rolling_risk.empty:
            rfig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                subplot_titles=(
                    "Trailing annualized volatility",
                    "One-observation historical loss VaR / expected shortfall",
                ),
                vertical_spacing=0.10,
            )
            rfig.add_trace(
                go.Scatter(
                    x=rolling_risk.index,
                    y=rolling_risk["annualized_volatility"],
                    name="Annualized volatility",
                ),
                row=1,
                col=1,
            )
            for column, label in (
                ("historical_var", "Historical VaR"),
                ("historical_cvar", "Historical expected shortfall"),
            ):
                rfig.add_trace(
                    go.Scatter(x=rolling_risk.index, y=rolling_risk[column], name=label),
                    row=2,
                    col=1,
                )
            rfig.update_yaxes(tickformat=".1%", row=1, col=1)
            rfig.update_yaxes(tickformat=".1%", row=2, col=1)
            rfig.update_layout(height=520, hovermode="x unified", margin=dict(t=40))
            heading("Rolling historical risk estimates", "portfolio_rolling_risk", level="bold")
            st.plotly_chart(rfig, width="stretch")
            note(
                "Rolling estimates use only trailing observations. Historical VaR and expected shortfall "
                "are one-session loss estimates, not forecasts or guarantees.",
                "portfolio_rolling_risk_note",
            )
        heading("Rebalancing history", "portfolio_rebalances", level="bold")
        st.dataframe(pr["rebalances"].round(4), width="stretch")
        note(
            f"Historical estimate only: {pr['assumptions']['lookback']} complete observations, "
            f"{pr['assumptions']['rebalance']} rebalancing, "
            f"{pr['assumptions']['fee_rate']:.2%} fee per traded notional, "
            f"{pr['assumptions']['cash_reserve']:.0%} minimum cash reserve, "
            f"{pr['assumptions']['cash_rate']:.2%} annual cash yield. "
            "The scored window should be selected before reviewing outcomes.",
            "portfolio_assumptions",
        )

with tab_predict:
    heading("Predictive and advanced-risk research", "predictive_tab")
    st.caption(
        "Historical model and risk research only. Predictions are not guarantees or investment recommendations."
    )
    p1, p2, p3 = st.columns(3)
    ticker = field("Prediction ticker", "prediction_ticker", st.text_input,
                   value="SPY", container=p1)
    target_type = field("Prediction target", "prediction_target", st.selectbox,
                        ["return", "direction", "volatility"], container=p2)
    horizon = field("Forecast horizon", "prediction_horizon", st.number_input,
                    1, 20, 1, container=p3)
    q1, q2 = st.columns(2)
    train_size = field("Training observations", "prediction_train", st.number_input,
                       30, 2520, 252, container=q1)
    test_size = field("Test observations", "prediction_test", st.number_input,
                      5, 504, 63, container=q2)

    if inline("run_predictive", st.button, "Run predictive walk-forward", type="primary"):
        try:
            prices = load_ticker(str(ticker).strip().upper(), config.START_DATE, config.END_DATE)
            if prices is None or prices.empty:
                raise ValueError(f"No price history for {ticker}")
            features = make_features(prices, FeatureConfig())
            target = make_targets(prices, horizon=int(horizon), kind=target_type)
            kind = "classification" if target_type == "direction" else "return"
            result = walk_forward_evaluate(
                features,
                target,
                WalkForwardConfig(
                    train_size=int(train_size),
                    test_size=int(test_size),
                    expanding=True,
                    embargo=int(horizon),
                ),
                kind=kind,
                model="logistic" if kind == "classification" else "ridge",
                horizon=int(horizon),
            )
            st.session_state["predictive_research"] = result
        except ValueError as exc:
            st.error(f"Predictive research failed: {exc}")

    if "predictive_research" in st.session_state:
        result = st.session_state["predictive_research"]
        heading("Walk-forward aggregate metrics", "prediction_metrics", level="bold")
        st.dataframe(pd.Series(result["aggregate"], name="metric").to_frame().round(6),
                     width="stretch")
        heading("Walk-forward folds", "prediction_folds", level="bold")
        fold_rows = [
            {
                "test_start": fold["test_start"].date(),
                "test_end": fold["test_end"].date(),
                **fold["metrics"],
            }
            for fold in result["folds"]
        ]
        st.dataframe(pd.DataFrame(fold_rows), width="stretch")

    st.divider()
    heading("Profit-activated trailing stop", "trailing_stop")
    st.caption(
        "The stop starts inactive, activates after the configured profit threshold, and never lowers "
        "after activation. Close-only research cannot infer exact intraday fills or overnight gaps."
    )
    r1, r2, r3 = st.columns(3)
    stop_activation = field("Stop activation threshold", "stop_activation", st.number_input,
                            0.0, 1.0, 0.05, step=0.01, format="%.2f", container=r1)
    stop_method = field("Trailing method", "stop_method", st.selectbox,
                        ["fixed", "atr", "rolling_volatility"], container=r2)
    stop_distance = field("Fixed trailing distance", "stop_distance", st.number_input,
                          0.0, 1.0, 0.03, step=0.005, format="%.3f", container=r3)
    r4, r5 = st.columns(2)
    stop_execution = field("Stop execution data", "stop_execution", st.selectbox,
                           ["close", "ohlc"], container=r4)
    stop_fee = field("Stop simulation fee", "stop_fee", st.number_input,
                     0.0, 0.05, float(config.LIVE_FEE_RATE), step=0.0005,
                     format="%.4f", container=r5)
    st.caption(
        f"Illustrative close-only rule: activate at {stop_activation:.2%} profit, "
        f"then trail using {stop_method} with a {stop_distance:.2%} fixed fallback. "
        f"Execution data: {stop_execution}."
    )
    if inline("run_stop_sim", st.button, "Simulate trailing stop", type="primary"):
        try:
            prices = load_ticker(str(ticker).strip().upper(), config.START_DATE, config.END_DATE)
            if prices is None or prices.empty:
                raise ValueError(f"No price history for {ticker}")
            stop_config = ProfitActivatedStopConfig(
                activation_threshold=float(stop_activation),
                trail_method=stop_method,
                trail_percent=float(stop_distance),
                execution=stop_execution,
            )
            stop_result = run_backtest(
                prices.assign(signal=1.0),
                initial_capital=100_000,
                fee_rate=float(stop_fee),
                fill="next_open" if stop_execution == "ohlc" else "close",
                profit_stop=stop_config,
            )
            st.session_state["stop_research"] = stop_result
        except ValueError as exc:
            st.error(f"Stop simulation failed: {exc}")

    if "stop_research" in st.session_state:
        stop_result = st.session_state["stop_research"]
        end_return = stop_result["equity"].iloc[-1] / stop_result["equity"].iloc[0] - 1
        st.metric("Simulated stop strategy total return", f"{end_return:.2%}")
        stop_fig = go.Figure()
        stop_fig.add_trace(go.Scatter(
            x=stop_result.index, y=stop_result["close"], name="Close", line=dict(color="#8b949e")
        ))
        stop_fig.add_trace(go.Scatter(
            x=stop_result.index, y=stop_result["stop_level"], name="Trailing stop",
            line=dict(color="#f85149", dash="dash"),
        ))
        stop_fig.update_layout(height=360, hovermode="x unified")
        st.plotly_chart(stop_fig, width="stretch")
        stop_events = stop_result.loc[
            (stop_result["stop_event"] != "") | stop_result["stop_ambiguous"],
            ["stop_event", "stop_level", "stop_exit_price", "stop_ambiguous"],
        ]
        heading("Stop events and ambiguous bars", "stop_results", level="bold")
        st.dataframe(stop_events, width="stretch")
        st.caption(
            "The close mode uses close-based triggers; OHLC mode uses next-open entries, "
            "gap-open fills and explicit ambiguous-bar warnings. Costs are charged on entry and exit turnover."
        )

with tab_market:
    render_alpaca()
    render_data_quality()
    st.subheader("Market data quality and provenance")
    quality_ticker = field("Data ticker", "quality_ticker", st.selectbox, tickers or ["SPY"], key="quality_ticker")
    if inline("data_quality_check", st.button, "Inspect data quality", key="quality_check"):
        try:
            frame = load_ticker(quality_ticker, config.START_DATE, config.END_DATE)
            if frame is None:
                st.error(f"No usable data returned for {quality_ticker}.")
            else:
                report = data_quality_report(
                    frame,
                    ticker=quality_ticker,
                    asof=str(frame.index[-1]),
                    provider="Yahoo Finance via yfinance",
                    requested_start=config.START_DATE,
                    requested_end=config.END_DATE,
                    adjusted="auto-adjusted",
                )
                st.json(report)
                if report["warnings"]:
                    for warning in report["warnings"]:
                        st.warning(warning)
                st.caption("Adjusted vs unadjusted assumptions must be checked against the provider.")
        except Exception as exc:
            st.error(f"Data quality check failed: {exc}")

with tab_validation:
    st.subheader("Validation and reproducible reports")
    if not out:
        st.info(NEED_RUN)
    else:
        validation_rows = []
        for ticker, result in out.items():
            validation_rows.append({
                "ticker": ticker,
                "total_return": result["summary"]["total_return"],
                "sharpe": result["summary"]["sharpe"],
                "max_drawdown": result["summary"]["max_drawdown"],
            })
        st.dataframe(pd.DataFrame(validation_rows), width="stretch")
        st.caption("These are historical backtest summaries, not out-of-sample validation folds.")
        if inline("export_research_report", st.button, "Export research report", key="export_research"):
            report = make_research_report(
                strategy_config={"name": strategy_name, "parameters": strategy_params},
                data_period={"scored_from": eval_start},
                assets=list(out),
                execution_assumptions={"fill": fill},
                costs={"fee_rate": fee, "cash_yield": cash_rate, "borrow_rate": borrow},
                benchmark={"name": "buy & hold"},
                performance={ticker: result["summary"] for ticker, result in out.items()},
                risk={ticker: {
                    "max_drawdown": result["summary"]["max_drawdown"],
                    "sharpe": result["summary"]["sharpe"],
                } for ticker, result in out.items()},
                validation={"method": "historical backtest; run validate CLI for chronological folds"},
                robustness={"method": "parameter sweep and cost sensitivity must be reviewed before promotion"},
                warnings=["Positive historical results are not evidence of future profitability."],
            )
            json_path = export_research_report(report, "results/dashboard_research_report.json")
            st.success(f"Exported {json_path}")
            inline("download_research_markdown", st.download_button,
                "Download Markdown report",
                render_research_report_markdown(report),
                file_name="stockforge_research_report.md",
                mime="text/markdown",
                key="download_research_markdown",
            )

with tab_monitoring:
    st.subheader("Portfolio monitoring and risk alerts")
    if not out:
        st.info(NEED_RUN)
    else:
        metric_history = []
        all_alerts = []
        for ticker, result in out.items():
            frame = result["result"]
            history, alerts = monitoring_history(
                frame["equity"],
                frame["strategy_return"],
                exposure=frame["position"],
                asset=ticker,
            )
            metric_history.append(history.assign(asset=ticker))
            all_alerts.extend(alerts)
        st.caption("Historical metrics are calculated at each scored date. Alert rows mark when a threshold first became active.")
        st.subheader("Historical metrics")
        st.dataframe(
            pd.concat(metric_history).reset_index(names="date").sort_values(["date", "asset"]),
            width="stretch",
            hide_index=True,
        )
        st.subheader("Historical alert events")
        if all_alerts:
            st.dataframe(pd.DataFrame(all_alerts), width="stretch", hide_index=True)
        else:
            st.success("No configured risk alerts were triggered during this period.")

    try:
        paper_store = PaperTradingStore()
        accounts = paper_store.list_accounts()
        if accounts:
            st.subheader("Persistent paper accounts")
            st.dataframe(pd.DataFrame(accounts), width="stretch")
        else:
            st.caption("No persistent paper accounts exist. Create one with `python stockforge.py paper create ...`.")
    except Exception as exc:
        st.warning(f"Paper account monitoring unavailable: {exc}")

with tab_over:
    run_info = st.session_state.get("run_info")
    if not run_info or not run_info["tickers"]:
        st.info(NEED_RUN)
    else:
        allocation = capital_allocation(out)
        heading("Capital allocation", "overview_allocation")
        invested_col, cash_col = st.columns(2)
        average = allocation["average"]
        metric("Invested", format_metric("average_exposure", average["invested"]),
               "overview_invested", container=invested_col)
        metric("Cash", format_metric("average_exposure", average["cash"]),
               "overview_cash", container=cash_col)
        if out:
            st.caption(
                f"Average over the scored period, equal weight across {len(out)} backtested "
                f"ticker(s). Each is a separate backtest, not one portfolio. On the last bar: "
                f"{format_metric('average_exposure', allocation['latest']['invested'])} invested, "
                f"{format_metric('average_exposure', allocation['latest']['cash'])} cash."
            )

        heading("Performance by ticker", "overview_table")
        table = per_asset_table(run_info["tickers"], out)
        st.dataframe(table, width="stretch", hide_index=True, height=35 * (len(table) + 1) + 3,
                     column_config={"Ticker": st.column_config.TextColumn(pinned=True)})
        st.caption("Columns marked Buy & Hold are the benchmark; all others are the strategy. "
                   "N/A means the value is not defined or could not be calculated.")
        for ticker, reason in run_info["failed"].items():
            st.caption(f"{ticker} has no results: {reason}")

        if out:
            heading("Strategy equity", "overview_equity", level="bold")
            st.plotly_chart(overview_figure(out), width="stretch")
            heading("Strategy vs buy & hold", "overview_compare", level="bold")
            st.plotly_chart(compare_figure(out), width="stretch")

with tab_metrics:
    heading("All metrics", "overview_summary")
    if not out:
        st.info(NEED_RUN)
    else:
        summary_table = pd.DataFrame({
            ticker: {
                name: format_metric(name, value, result["summary"]["canonical_report"]["currency"])
                for name, value in result["summary"].items() if name != "canonical_report"
            }
            for ticker, result in out.items()
        }).T
        st.dataframe(summary_table, width="stretch")
        heading("Overfitting and significance ratios", "overview_ratios", level="bold")
        ratio_table = pd.DataFrame({
            ticker: {
                name: format_metric(
                    name, result["summary"].get(name),
                    result["summary"]["canonical_report"]["currency"],
                )
                for name in ADVANCED_RATIO_KEYS
            }
            for ticker, result in out.items()
        }).T
        st.dataframe(ratio_table, width="stretch")
        st.caption("Omega uses the cash rate as its threshold. PSR tests the Sharpe ratio against zero. "
                   "DSR and PBO use the built-in strategy registry as the family of trials. "
                   "The alpha t-statistic compares the strategy with buy & hold of the same ticker.")

with tab_detail:
    heading("Ticker detail", "detail_tab")
    if not out:
        st.info(NEED_RUN)
    else:
        t = st.selectbox("Ticker", list(out))
        o = out[t]
        metric_help = {
            "buy_hold_return": "m_bh_return",
            "buy_hold_drawdown": "m_bh_drawdown",
            "sharpe_ratio": "m_sharpe",
        }
        summary_metrics = [(k, v) for k, v in o["summary"].items() if k != "canonical_report"]
        currency = o["summary"]["canonical_report"]["currency"]
        # Four to a row: all of them side by side squeezes each card to a few characters.
        for i, (k, v) in enumerate(summary_metrics):
            if i % 4 == 0:
                row = st.columns(4)
            metric(k.replace("_", " "), format_metric(k, v, currency),
                   metric_help.get(k, f"m_{k}"), container=row[i % 4], suffix=f"_{k}")
        show_regimes = inline("shade_regimes", st.checkbox, "Shade regimes (green trend, blue range, red crisis)", True)
        heading("Price, equity and drawdown", "detail_chart", level="bold")
        st.plotly_chart(detail_figure(o["result"], o["actions"], show_regimes), width="stretch")

        left, right = st.columns(2)
        with left:
            heading("Strategy return before fees", "contrib", level="bold")
            contrib = pd.Series(o["contrib"])
            st.plotly_chart(go.Figure(go.Bar(x=contrib.index, y=contrib.values))
                            .update_layout(height=280, yaxis_tickformat=".0%"), width="stretch")
            heading("Trade statistics", "trade_stats", level="bold")
            currency = o["summary"]["canonical_report"]["currency"]
            st.dataframe(pd.Series({
                name: format_metric(name, value, currency)
                for name, value in o["stats"].items()
            }).rename("value"), width="stretch")
        with right:
            heading("Regime table (stock = what the stock did on those days)", "regime_table", level="bold")
            st.dataframe(format_metric_frame(
                o["regimes"], {
                    "in_market": "average_exposure",
                    "strategy": "total_return",
                    "stock": "total_return",
                    "fees": "fees_drag",
                }, currency,
            ), width="stretch")
            heading("Year by year", "yearly", level="bold")
            st.dataframe(format_metric_frame(
                o["yearly"], {"strategy": "total_return", "buy_hold": "total_return"},
                currency,
            ), width="stretch")

with tab_trades:
    heading("Trades & export", "trades_tab")
    if not out:
        st.info(NEED_RUN)
    else:
        t = st.selectbox("Ticker ", list(out), key="trade_ticker")
        o = out[t]
        trades = o["trades"]
        if len(trades):
            heading("By side (return per trade)", "by_side", level="bold")
            currency = o["summary"]["canonical_report"]["currency"]
            side_results = trades.groupby("side")["return"].agg(
                trades="count", avg="mean", best="max", worst="min"
            )
            st.dataframe(format_metric_frame(
                side_results, {
                    "avg": "total_return",
                    "best": "total_return",
                    "worst": "total_return",
                }, currency,
            ), width="stretch")
        heading("Trade log", "trade_log", level="bold")
        st.dataframe(
            format_metric_frame(trades, {"return": "total_return"}),
            width="stretch", hide_index=True,
        )
        heading("Action log", "action_log", level="bold")
        st.dataframe(o["actions"], width="stretch", hide_index=True)
        d1, d2 = st.columns(2)
        inline("dl_trades", st.download_button, "Download trades CSV", trades.to_csv(index=False),
               f"{t}_trades.csv", "text/csv", container=d1)
        inline("dl_daily", st.download_button, "Download daily CSV", o["result"].to_csv(),
               f"{t}_daily.csv", "text/csv", container=d2)

with tab_sweep:
    heading("Parameter sweep", "sweep_tab")
    if not out:
        st.info(NEED_RUN)
    else:
        st.caption("Runs one backtest per cell using the sidebar settings for everything not swept. "
                   "Sweeping on the scored period and picking the best cell is overfitting: tune on "
                   "earlier data (move 'Scored from' back), then check on later data.")
        t = field("Ticker  ", "sweep_ticker", st.selectbox, list(out), key="sweep_ticker")
        names = list(SWEEP_PARAMS)
        c1, c2, c3 = st.columns(3)
        x_name = field("X axis", "sweep_axes", st.selectbox, names, index=0, container=c1, suffix="_x")
        y_name = field("Y axis", "sweep_axes", st.selectbox, names, index=1,
                       container=c2, suffix="_y")
        sweep_metric = field("Metric", "sweep_metric", st.selectbox, list(SWEEP_METRICS), container=c3)

        def axis_inputs(label, default):
            lo, hi, step = default
            a, b, c = st.columns(3)
            return (a.number_input(f"{label} from", value=float(lo), key=f"{label}lo"),
                    b.number_input(f"{label} to", value=float(hi), key=f"{label}hi"),
                    c.number_input(f"{label} step", value=float(step), min_value=0.001, key=f"{label}st"))

        heading("Values to test (from, to, step)", "sweep_ranges", level="bold")
        xa = axis_inputs("X", (10, 60, 10))
        ya = axis_inputs("Y", (15, 35, 5))

        def values(lo, hi, step, name):
            vals, v = [], lo
            while v <= hi + 1e-9:
                vals.append(v)
                v += step
            return [int(round(v)) for v in vals]

        xs, ys = values(*xa, x_name), values(*ya, y_name)
        st.write(f"{len(xs)} x {len(ys)} = {len(xs) * len(ys)} backtests")
        if x_name == y_name:
            st.warning("Pick two different parameters.")
        elif len(xs) * len(ys) > 150:
            st.warning("Grid too large (max 150 cells). Widen the step.")
        elif inline("run_sweep", st.button, "Run sweep", type="primary"):
            config.ADX_TREND, config.ADX_RANGE, config.VOL_CAP = adx_trend, adx_range, vol_cap
            prices = load_ticker(t, config.START_DATE, config.END_DATE)
            with st.spinner("Sweeping..."):
                st.session_state["sweep"] = (t, sweep_metric, sweep_grid(
                    prices, eval_start, capital, fee, borrow, short,
                    x_name, xs, y_name, ys, sweep_metric, strategy_params, cash_rate))
        if "sweep" in st.session_state:
            st_t, st_metric, grid = st.session_state["sweep"]
            fmt_z = ".0%" if st_metric != "Sharpe" else ".2f"
            heading("Sweep heatmap", "sweep_heatmap", level="bold")
            fig = go.Figure(go.Heatmap(
                z=grid.values, x=[str(c) for c in grid.columns], y=[str(i) for i in grid.index],
                colorscale="RdYlGn", zmid=0, texttemplate="%{z:" + fmt_z + "}",
                colorbar=dict(title=st_metric)))
            fig.update_layout(height=450, title=f"{st_t}: {st_metric}",
                              xaxis_title=grid.columns.name, yaxis_title=grid.index.name)
            st.plotly_chart(fig, width="stretch")

with tab_card:
    scorecard_extra_tickers = list(dict.fromkeys(
        ticker.strip().upper() for ticker in extra.split(",")
        if ticker.strip() and ticker.strip().upper() not in ETF_ASSETS
    ))
    render_scorecard_tab(eval_start, fee, borrow, cash_rate, scorecard_extra_tickers)

with tab_optimise:
    render_optimisation_tab(tickers, eval_start, capital, fee, borrow, short, cash_rate, fill, load_ticker)

with tab_intel:
    render_market_intelligence_tab(load_ticker, tickers or list(config.LIVE_TICKERS), config.START_DATE)

with tab_forecast:
    render_forecasting_tab(load_ticker, (tickers[0] if tickers else config.LIVE_TICKERS[0]), config.START_DATE)

with tab_pintel:
    render_portfolio_intelligence_tab(load_ticker, tickers or list(config.LIVE_TICKERS), config.START_DATE)

with tab_reports:
    render_reports_tab(load_ticker, (tickers[0] if tickers else config.LIVE_TICKERS[0]),
                      config.START_DATE, fee, cash_rate)
