"""Market data tab: inspect Alpaca candles. Research data only."""

import datetime as dt

import streamlit as st

from data.alpaca import FEEDS, AlpacaProvider
from data.providers import DataProviderError
from data.timeframes import TIMEFRAMES
from visualisation.help_ui import field, heading, inline


def render_alpaca():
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
