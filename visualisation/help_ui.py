"""Contextual help for the Streamlit dashboard: a small circled ? that opens a popover.

Built on st.popover, so it already closes on a click outside, on Escape and when the icon is
clicked again, works with touch and keyboard, and is positioned by Streamlit so it stays on
screen. The ? is the app's own Material "help" icon; each button keeps a text name
("Help: <title>") that screen readers read, hidden visually by the CSS below.

Texts live in visualisation/help_text.py. Use these helpers, passing plain st.* widgets (inside
`with st.sidebar:` or `with column:` to place them), not widgets bound to a container:

    inject_css()                                    once, near the top of the page
    field("Fee rate", "fee", st.number_input, ...)  a labelled input with a ? beside the label
    inline("run_backtest", st.button, "Run", ...)   a button, toggle or checkbox with a ? after it
    heading("Summary", "overview_summary")          a section heading with a ?
    metric("Sharpe", "0.8", "m_sharpe")             a metric whose label has a ?
    help_icon("band")                               just the ?

Needs Streamlit 1.55 or newer (horizontal containers, so the ? stays beside its label on phones).
"""

import secretshield

import streamlit as st

from visualisation.help_text import HELP, Help

_CSS = """
/* ---- contextual help icons (visualisation/help_ui.py) ---- */
[class*="st-key-help_"] [data-testid="stPopoverButton"] {
    min-height: 1.5rem; min-width: 1.5rem; padding: 0.125rem; border-radius: 50%;
    color: inherit; opacity: 0.55;
}
[class*="st-key-help_"] [data-testid="stPopoverButton"]:hover,
[class*="st-key-help_"] [data-testid="stPopoverButton"][aria-expanded="true"] { opacity: 1; }
[class*="st-key-help_"] [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] { font-size: 1.1rem; }
/* in a row with a help icon, the text before it may wrap instead of pushing the icon to a new line */
[data-testid="stHorizontalBlock"]:has(> [class*="st-key-help_"]) { flex-wrap: nowrap; }
[data-testid="stHorizontalBlock"] > :has(+ [class*="st-key-help_"]) { flex: 0 1 auto; min-width: 0; }
[data-testid="stHorizontalBlock"] > [class*="st-key-help_"] { flex-shrink: 0; }
/* a long heading can wrap (narrow columns, phones) and push its icon to the right edge, where a table's
   hidden toolbar sits just above the table: leave room so the toolbar never covers the icon */
[data-testid="stLayoutWrapper"]:has(> [data-testid="stHorizontalBlock"] > [class*="st-key-help_"])
    + [data-testid="stElementContainer"]:has([data-testid="stDataFrame"]) { margin-top: 1rem; }
/* the text label stays for screen readers but is not shown; the chevron is decoration */
[class*="st-key-help_"] [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] {
    position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; overflow: hidden;
    clip-path: inset(50%); white-space: nowrap;
}
[class*="st-key-help_"] [data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }
/* the popover itself: readable width, never taller or wider than the screen */
[data-testid="stPopoverBody"] {
    max-width: min(26rem, calc(100vw - 2rem)); max-height: min(70vh, 32rem); overflow-y: auto;
    font-size: 0.875rem;
}
[data-testid="stPopoverBody"] p, [data-testid="stPopoverBody"] li { font-size: 0.875rem; }
[data-testid="stPopoverBody"] p { margin-bottom: 0.5rem; }
"""


def inject_css():
    """Add the help-icon styles. Call once per run, before any help is drawn."""
    st.html(f"<style>{_CSS}</style>")


def _body(entry):
    st.markdown(f"**{entry.title}**")
    st.markdown(entry.what)
    if entry.terms:
        st.markdown("\n".join(f"- **{term}**: {text}" for term, text in entry.terms))
    if entry.why:
        st.markdown(f"**{entry.why_label}.** {entry.why}")
    if entry.note:
        st.markdown(f"**Worth knowing.** {entry.note}")


def help_icon(topic, container=None, suffix=""):
    """The ? button for HELP[topic]. `suffix` keeps the widget key unique if a topic is shown twice."""
    entry = HELP.get(topic)
    if entry is None:
        entry = Help(
            "Help unavailable",
            f"No contextual help is available for {topic!r}.",
        )
    with (container or st).popover(f"Help: {entry.title}", icon=":material/help:", type="tertiary",
                                   key=f"help_{topic}{suffix}"):
        _body(entry)


def _row(container=None):
    return (container or st).container(horizontal=True, gap="xsmall", vertical_alignment="center")


def field(label, topic, widget, *args, container=None, suffix="", **kwargs):
    """A labelled input with the ? beside its label. Returns the widget's value.

    The widget's own label is collapsed (it is still its accessible name) and drawn here instead.
    """
    box = (container or st).container(gap="xxsmall")
    with box:
        with _row():
            st.markdown(label, width="content")
            help_icon(topic, suffix=suffix)
        return widget(label, *args, label_visibility="collapsed", **kwargs)


def inline(topic, widget, *args, container=None, stretch=False, suffix="", **kwargs):
    """A button, toggle, checkbox or download button with the ? after it. Returns its value."""
    with _row(container):
        value = widget(*args, width="stretch" if stretch else "content", **kwargs)
        help_icon(topic, suffix=suffix)
    return value


def heading(text, topic, container=None, level="subheader", suffix=""):
    """A section heading with the ?. level: 'title', 'subheader' or 'bold' (a bold line)."""
    with _row(container):
        if level == "title":
            st.title(text, width="content")
        elif level == "subheader":
            st.subheader(text, width="content")
        else:
            st.markdown(f"**{text}**", width="content")
        help_icon(topic, suffix=suffix)


def note(text, topic, container=None, suffix=""):
    """A short caption with the ? after it."""
    with _row(container):
        st.caption(text, width="content")
        help_icon(topic, suffix=suffix)


def metric(label, value, topic, delta=None, container=None, suffix=""):
    """st.metric with the ? beside its label."""
    box = (container or st).container(gap="xxsmall")
    with box:
        with _row():
            st.caption(label, width="content")
            help_icon(topic, suffix=suffix)
        st.metric(label, value, delta=delta, label_visibility="collapsed")
