"""Checks for the dashboard's contextual help (visualisation/help_text.py).

No Streamlit needed: the dashboard sources are parsed, not run.
"""

import secretshield

import ast
from pathlib import Path

import pytest

from visualisation.help_text import HELP, Help

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "dashboard.py", ROOT / "visualisation" / "scorecard_tab.py",
           ROOT / "visualisation" / "alpaca_section.py",
           ROOT / "visualisation" / "data_quality.py"]
PIPELINE = ROOT / "backtesting" / "pipeline.py"
METRICS = ROOT / "portfolio" / "metrics.py"

# helper name -> position of the help topic among its positional arguments
TOPIC_ARG = {"field": 1, "inline": 0, "heading": 1, "note": 1, "metric": 2, "help_icon": 0}
INPUT_WIDGETS = {"button", "toggle", "checkbox", "selectbox", "multiselect", "number_input", "text_input",
                 "text_area", "date_input", "slider", "download_button"}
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


def _literal_dict_keys(node):
    if not isinstance(node, ast.Dict):
        return set()
    return {
        key.value for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }


def _dynamic_metric_topics():
    metrics_tree = ast.parse(METRICS.read_text())
    summary = next(
        node for node in metrics_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "summary"
    )
    base_summary = next(
        node.value for node in ast.walk(summary)
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
    )
    metric_keys = _literal_dict_keys(base_summary)

    pipeline_tree = ast.parse(PIPELINE.read_text())
    for call in (node for node in ast.walk(pipeline_tree) if isinstance(node, ast.Call)):
        func = call.func
        if (isinstance(func, ast.Attribute) and func.attr == "update"
                and isinstance(func.value, ast.Name) and func.value.id == "summary_metrics"
                and call.args):
            metric_keys.update(_literal_dict_keys(call.args[0]))
    metric_keys.discard("canonical_report")

    dashboard_tree = ast.parse((ROOT / "dashboard.py").read_text())
    metric_help = next(
        node.value for node in ast.walk(dashboard_tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "metric_help" for target in node.targets)
    )
    overrides = {
        key.value: value.value
        for key, value in zip(metric_help.keys, metric_help.values)
        if isinstance(key, ast.Constant) and isinstance(value, ast.Constant)
        and isinstance(key.value, str) and isinstance(value.value, str)
    }
    return {overrides.get(key, f"m_{key}") for key in metric_keys}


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
    missing = sorted(t for t in _used_topics() | _dynamic_metric_topics() if t not in HELP)
    assert not missing, f"help topics used but not defined: {missing}"


def test_no_orphaned_help_entries():
    unused = sorted(set(HELP) - _used_topics() - _dynamic_metric_topics())
    assert not unused, f"help entries never shown: {unused}"


def test_cagr_help_explains_interpretation_and_limitations():
    cagr = HELP["m_cagr"]
    text = " ".join((cagr.title, cagr.what, cagr.why, cagr.note)).lower()
    assert "compound annual growth rate" in text
    assert "annualized" in text
    assert "drawdown" in text
    assert "short periods" in text
    assert "does not predict" in text


def test_unknown_help_topic_renders_fallback_instead_of_crashing(monkeypatch):
    from unittest.mock import MagicMock
    from visualisation import help_ui

    streamlit = MagicMock()
    monkeypatch.setattr(help_ui, "st", streamlit)

    help_ui.help_icon("future_metric")

    streamlit.popover.assert_called_once_with(
        "Help: Help unavailable",
        icon=":material/help:",
        type="tertiary",
        key="help_future_metric",
    )
    streamlit.markdown.assert_any_call(
        "**Help unavailable**"
    )
    streamlit.markdown.assert_any_call(
        "No contextual help is available for 'future_metric'."
    )


def test_repeated_metric_help_topics_use_distinct_popover_keys(monkeypatch):
    from unittest.mock import MagicMock
    from visualisation import help_ui

    streamlit = MagicMock()
    monkeypatch.setattr(help_ui, "st", streamlit)

    help_ui.metric("Sharpe", "0.8", "m_sharpe", suffix="_sharpe")
    help_ui.metric("Sharpe ratio", "0.8", "m_sharpe", suffix="_sharpe_ratio")
    help_ui.metric("CAGR", "5%", "m_cagr", suffix="_cagr")

    keys = [call.kwargs["key"] for call in streamlit.popover.call_args_list]
    assert keys == [
        "help_m_sharpe_sharpe",
        "help_m_sharpe_sharpe_ratio",
        "help_m_cagr_cagr",
    ]
    assert len(keys) == len(set(keys))
    assert streamlit.markdown.call_args_list[0].args[0] == f"**{HELP['m_sharpe'].title}**"
    assert any(call.args[0] == f"**{HELP['m_cagr'].title}**" for call in streamlit.markdown.call_args_list)


def test_dashboard_summary_metrics_use_the_summary_key_as_help_suffix():
    dashboard = ast.parse((ROOT / "dashboard.py").read_text())
    metric_call = next(
        node for node in ast.walk(dashboard)
        if isinstance(node, ast.Call) and _name(node) == "metric"
        and node.args and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Attribute)
        and node.args[0].func.attr == "replace"
    )
    suffix = next(keyword.value for keyword in metric_call.keywords if keyword.arg == "suffix")

    assert isinstance(suffix, ast.JoinedStr)
    assert len(suffix.values) == 2
    assert isinstance(suffix.values[0], ast.Constant) and suffix.values[0].value == "_"
    assert isinstance(suffix.values[1], ast.FormattedValue)
    assert isinstance(suffix.values[1].value, ast.Name) and suffix.values[1].value.id == "k"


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
