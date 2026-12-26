"""Market data tab: provider choice, Alpaca key setup and candle viewer."""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtesting.intraday import backtest_candles
from data import credentials
from data.alpaca import FEEDS, AlpacaProvider, check_credentials
from data.providers import DataProviderError
from data.timeframes import TIMEFRAMES
from portfolio.annualization import PERIODS_PER_YEAR, annualization
from research.crosscheck import OptionalDependencyError, check_metrics
from visualisation.help_ui import field, heading, inline

ALPACA_URL = "https://app.alpaca.markets/"
SECRETSHIELD_URL = "https://github.com/Sam3360/secretshield"


def branding():
    st.markdown("**Your keys. Your machine. Your control.**")
    st.caption(
        "Local-first credential protection, backed by "
        f"[SecretShield]({SECRETSHIELD_URL}). Your credentials stay on your device, are not "
        "collected by StockForge, and are sent directly to Alpaca when needed. SecretShield "
        "redacts many, though not all, secret-like values in terminal and log output. It does "
        "not encrypt or store your keys.")


@st.dialog("Connect Alpaca")
def credential_dialog():
    st.write("Alpaca needs your own free account keys to return market data. "
             f"Get them from your [Alpaca dashboard]({ALPACA_URL}).")
    with st.form("alpaca_credentials", clear_on_submit=True):
        key = field("API Key", "alpaca_key", st.text_input, type="password",
                    key="alpaca_key_input", autocomplete="off")
        secret = field("Secret Key", "alpaca_secret", st.text_input, type="password",
                       key="alpaca_secret_input", autocomplete="off")
        submitted = inline("alpaca_connect", st.form_submit_button, "Connect")
    branding()
    if not submitted:
        return
    key, secret = key.strip(), secret.strip() #secretshield: ignore
    try:
        with st.spinner("Checking keys with Alpaca..."):
            check_credentials(key, secret)
        where = credentials.save(key, secret)
    except (DataProviderError, OSError) as exc:
        st.error(str(exc))
        return
    st.session_state["alpaca_message"] = f"Connected. Keys saved in the {where}."
    st.rerun()


def _provider_changed():
    if st.session_state["data_provider"] == "Alpaca" and credentials.load() is None:
        st.session_state["alpaca_open"] = True


def _connection():
    stored = credentials.load()
    message = st.session_state.pop("alpaca_message", None)
    if message:
        st.success(message)
    heading("Alpaca connection", "alpaca_connection")
    st.caption(f"Keys found in {stored[2]}." if stored else "Not connected.")
    if inline("alpaca_setup", st.button, "Replace keys" if stored else "Set up keys",
              key="alpaca_setup") or st.session_state.pop("alpaca_open", False):
        credential_dialog()
    if not stored:
        return False
    if inline("alpaca_test", st.button, "Test connection", key="alpaca_test"):
        try:
            with st.spinner("Checking..."):
                check_credentials(stored[0], stored[1])
            st.success("Alpaca accepted the saved keys.")
        except DataProviderError as exc:
            st.error(str(exc))
    if stored[2] != "environment variables" and inline(
            "alpaca_disconnect", st.button, "Disconnect", key="alpaca_disconnect"):
        try:
            credentials.delete()
        except OSError as exc:
            st.error(str(exc))
        else:
            st.rerun()
    return True


def render_alpaca():
    provider = field("Market data provider", "data_provider", st.selectbox,
                     ["Yahoo Finance", "Alpaca"], key="data_provider",
                     on_change=_provider_changed)
    if provider != "Alpaca":
        return
    if not _connection():
        return
    heading("Alpaca candles", "alpaca_section")
    symbol = field("Symbol", "alpaca_symbol", st.text_input, "SPY", key="alpaca_symbol")
    start = field("Start date", "alpaca_start", st.date_input,
                  dt.date.today() - dt.timedelta(days=30), key="alpaca_start")
    timeframe = field("Candle interval", "alpaca_timeframe", st.selectbox,
                      list(TIMEFRAMES), key="alpaca_timeframe")
    feed = field("Data feed", "alpaca_feed", st.selectbox, list(FEEDS), key="alpaca_feed")
    run = field("Backtest these candles", "candle_backtest", st.toggle, key="candle_backtest")
    settings = {}
    if run:
        settings["capital"] = field("Starting capital", "candle_capital", st.number_input,
                                    min_value=1000.0, value=100000.0, key="candle_capital")
        settings["fee_rate"] = field("Fee rate per trade", "candle_fee", st.number_input,
                                     min_value=0.0, max_value=0.05, value=0.001,
                                     step=0.0005, format="%.4f", key="candle_fee")
        settings["allow_short"] = field("Allow short positions", "candle_short", st.toggle,
                                        key="candle_short")
        allow_gaps = field("Allow gaps", "candle_gaps", st.toggle, key="candle_gaps")
        verify = field("Cross-check metrics", "candle_verify", st.toggle, key="candle_verify")
    if not inline("alpaca_load", st.button, "Load candles", key="alpaca_load"):
        return
    try:
        with st.spinner("Loading candles..."):
            response = AlpacaProvider(feed=feed).fetch_bars(symbol, timeframe, start)
    except (DataProviderError, ValueError) as exc:
        st.error(str(exc))
        return
    meta = response.metadata
    st.caption(f"Alpaca {meta['feed']}, {meta['timeframe']}: {meta['rows']} candles, "
               f"{meta['first']} to {meta['last']}. Dropped incomplete: {meta['dropped_candles']}.")
    frame = response.frame
    st.plotly_chart(go.Figure(go.Candlestick(
        x=frame.index, open=frame["open"], high=frame["high"], low=frame["low"],
        close=frame["close"])))
    if not run:
        return
    if meta["dropped_candles"] and not allow_gaps:
        st.error(f"Backtest not run: {meta['dropped_candles']} candles were dropped. "
                 "Turn on Allow gaps to run on the remaining candles.")
        return
    _backtest(frame, timeframe, meta["symbol"] if "symbol" in meta else symbol, verify, settings)


def _backtest(frame, timeframe, symbol, verify, settings):
    try:
        with st.spinner("Running backtest..."):
            result, summary, matched = backtest_candles(frame, timeframe, symbol, **settings)
    except ValueError as exc:
        st.error(str(exc))
        return
    heading("Candle backtest results", "candle_results")
    equity = {"Strategy": result["equity"], "Buy & Hold": result["buy_hold"],
              "Exposure-matched": matched}
    rows = {}
    for name, values in equity.items():
        returns = values.pct_change().dropna()
        years = len(values) / PERIODS_PER_YEAR[timeframe]
        growth = values.iloc[-1] / values.iloc[0]
        rows[name] = {"Total return %": (growth - 1) * 100,
                      "Max drawdown %": (values / values.cummax() - 1).min() * 100,
                      "Volatility % (annual)":
                          returns.std() * PERIODS_PER_YEAR[timeframe] ** 0.5 * 100,
                      "CAGR %": (growth ** (1 / years) - 1) * 100 if years >= 1 else None}
    st.dataframe(pd.DataFrame(rows).round(2))
    st.caption(f"Strategy Sharpe {summary['sharpe_ratio']}, average exposure "
               f"{summary['average_exposure']}, completed trades "
               f"{summary['completed_trade_count']}, win rate {summary['win_rate']}. "
               "CAGR is shown only for a year or more of data.")
    st.line_chart(pd.DataFrame(equity))
    if verify:
        try:
            with annualization(PERIODS_PER_YEAR[timeframe]):
                st.dataframe(check_metrics(result["equity"]))
        except OptionalDependencyError as exc:
            st.warning(str(exc))
