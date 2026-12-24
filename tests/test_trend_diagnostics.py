import numpy as np
import pandas as pd
import pytest

from research import trend_diagnostics as td
from strategies.registry import STRATEGIES


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2010-01-01", "2023-12-29")
    close = 100 * np.cumprod(1 + rng.normal(0.0003, 0.011, len(index)))
    open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.002, len(index)))
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
        "close": close, "volume": 1e6,
    }, index=index)


def test_all_parts_on_is_exactly_the_live_rule(prices):
    pd.testing.assert_series_equal(
        td.signal_variant(prices), STRATEGIES["live_rule"](prices)["signal"], check_names=False)


@pytest.mark.parametrize("off", [None, "trend", "vol_target", "band"])
def test_signals_do_not_change_when_future_prices_are_removed(prices, off):
    parts = {off: False} if off else {}
    full = td.signal_variant(prices, **parts)
    cut = td.signal_variant(prices.iloc[:1500], **parts)
    pd.testing.assert_series_equal(full.iloc[:1500], cut)


def test_opportunity_cost_parts_add_up(prices):
    result = td.backtest(prices, td.signal_variant(prices), "2012-01-01", 0.001, 0.02)
    parts = td.opportunity_cost(result)
    assert parts["avoided_loss"] - parts["missed_upside"] - parts["costs"] == pytest.approx(
        parts["net_gap"], abs=1e-10)


def test_component_effects_add_up_to_the_total_gap(prices):
    tables = td.diagnose({"SPY": prices}, 0.001, 0.0, n_random=20)
    table = tables["components"]
    total = table["buy_hold"] + table[list(td.FACTORS)].sum(axis=1)
    np.testing.assert_allclose(total, table["live_rule"], atol=1e-10)


def test_test_period_is_not_read_unless_requested(prices):
    changed = prices.copy()
    changed.loc["2022-01-01":, ["open", "high", "low", "close"]] *= 3
    first = td.diagnose({"SPY": prices}, 0.001, 0.0, n_random=20)
    second = td.diagnose({"SPY": changed}, 0.001, 0.0, n_random=20)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert set(first["benchmarks"]["period"]) == {"development", "validation"}


def test_opportunity_cost_of_separate_market_states_sums_to_the_whole(prices):
    result = td.backtest(prices, td.signal_variant(prices), "2012-01-01", 0.001, 0.0)
    odd_weeks = result.index.isocalendar().week.to_numpy() % 2 == 1
    whole = td.opportunity_cost(result)
    first, second = td.opportunity_cost(result[odd_weeks]), td.opportunity_cost(result[~odd_weeks])
    for name, value in whole.items():
        assert first[name] + second[name] == pytest.approx(value, abs=1e-10)
