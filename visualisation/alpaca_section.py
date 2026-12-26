"""Market data tab: provider choice, Alpaca key setup and candle viewer."""

import datetime as dt

import streamlit as st

from data import credentials
from data.alpaca import FEEDS, AlpacaProvider, check_credentials
from data.providers import DataProviderError
from data.timeframes import TIMEFRAMES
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
    if not inline("alpaca_load", st.button, "Load candles", key="alpaca_load"):
        return
    try:
        response = AlpacaProvider(feed=feed).fetch_bars(symbol, timeframe, start)
    except (DataProviderError, ValueError) as exc:
        st.error(str(exc))
        return
    meta = response.metadata
    st.caption(f"Alpaca {meta['feed']}, {meta['timeframe']}: {meta['rows']} candles, "
               f"{meta['first']} to {meta['last']}. Dropped incomplete: {meta['dropped_candles']}.")
    st.line_chart(response.frame["close"])
