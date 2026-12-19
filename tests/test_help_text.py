"""Checks for the dashboard's contextual help (visualisation/help_text.py).

No Streamlit needed: the dashboard sources are parsed, not run.
"""

import secretshield

import ast
from pathlib import Path

import pytest

from visualisation.help_text import HELP, Help

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "dashboard.py", ROOT / "visualisation" / "scorecard_tab.py"]

# helper name -> position of the help topic among its positional arguments
TOPIC_ARG = {"field": 1, "inline": 0, "heading": 1, "note": 1, "metric": 2, "help_icon": 0}
INPUT_WIDGETS = {"button", "toggle", "checkbox", "selectbox", "multiselect", "number_input", "text_input",
                 "text_area", "date_input", "slider", "download_button"}
# metric topics chosen at run time in dashboard.py (the f"m_{key}" and metric_help lookups)
DYNAMIC = {"m_total_return", "m_annual_return", "m_sharpe", "m_max_drawdown", "m_bh_return", "m_bh_drawdown"}
# inputs that are self-explanatory or are explained by the help on the section they belong to
NO_HELP_NEEDED = {
    "Ticker",                                   # picks which backtested ticker to show
    "Portfolio value", "Current holdings",      # explained by the Position sizing help
    "X from", "X to", "X step", "Y from", "Y to", "Y step",   # explained by the sweep ranges help
}


def _calls(path):
    return [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call)]


def _name(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _used_topics():
    topics = set()
    for path in SOURCES:
        for c in _calls(path):
            i = TOPIC_ARG.get(_name(c))
            if i is not None and len(c.args) > i and isinstance(c.args[i], ast.Constant):
                topics.add(c.args[i].value)
    return topics


def test_entries_are_well_formed():
    assert HELP
    for key, h in HELP.items():
        assert isinstance(h, Help), key
        assert h.title.strip() and h.what.strip(), key
        assert all(len(t) == 2 and all(isinstance(x, str) and x.strip() for x in t) for t in h.terms), key
        assert key == key.lower() and " " not in key, key
        total = len(h.what) + len(h.why) + len(h.note) + sum(len(a) + len(b) for a, b in h.terms)
        assert total < 1800, f"{key} is too long for a popover ({total} characters)"


def test_every_topic_used_in_the_dashboard_has_text():
    missing = sorted(t for t in _used_topics() | DYNAMIC if t not in HELP)
    assert not missing, f"help topics used but not defined: {missing}"


def test_no_orphaned_help_entries():
    unused = sorted(set(HELP) - _used_topics() - DYNAMIC)
    assert not unused, f"help entries never shown: {unused}"


def test_every_input_widget_has_help():
    """Coverage audit: an input widget called directly (not through field/inline) needs a reason."""
    bare = []
    for path in SOURCES:
        for c in _calls(path):
            f = c.func
            if (isinstance(f, ast.Attribute) and f.attr in INPUT_WIDGETS and isinstance(f.value, ast.Name)
                    and f.value.id == "st" or (isinstance(f, ast.Attribute) and f.attr in INPUT_WIDGETS
                                               and isinstance(f.value, ast.Attribute) and f.value.attr == "sidebar")):
                label = c.args[0].value if c.args and isinstance(c.args[0], ast.Constant) else "?"
                bare.append((path.name, label))
    # inputs passed to field()/inline() appear as bare names (st.number_input), not calls, so only
    # directly-called widgets are listed here.
    unexpected = [(p, l) for p, l in bare if not any(l.strip() == n or l.strip().startswith(n + " ")
                                                      for n in NO_HELP_NEEDED)]
    assert not unexpected, f"input widgets without contextual help: {unexpected}"


def test_thresholds_in_text_follow_the_code():
    from portfolio import scorecard as sc
    text = " ".join(x for _, x in HELP["card_checks"].terms)
    assert str(sc.MIN_TRADES) in text and str(sc.LUCK_P) in text and str(sc.TARGET_SHARPE) in text
