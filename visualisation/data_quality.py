"""Market data tab: the data-quality log."""

import streamlit as st

from data import anomalies
from visualisation.help_ui import heading


def render_data_quality():
    heading("Data quality", "data_quality")
    st.caption(anomalies.summary())
    frame = anomalies.to_frame()
    if not frame.empty:
        st.dataframe(frame, hide_index=True, width="stretch")
