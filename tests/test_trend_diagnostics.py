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


def test_next_open_diagnostics_charge_spread_and_slippage(prices):
    signal = pd.Series(1.0, index=prices.index)
    without_market_costs = td.backtest(
        prices, signal, "2012-01-01", 0.001, 0.0
    )
    with_market_costs = td.backtest(
        prices, signal, "2012-01-01", 0.001, 0.0,
        spread_bps=4.0, slippage_bps=2.0,
    )
    assert without_market_costs["transaction_cost"].sum() > 0
    assert with_market_costs["transaction_cost"].sum() > (
        without_market_costs["transaction_cost"].sum()
    )
    assert with_market_costs["execution_audit"].notna().any()


def test_component_effects_add_up_to_the_total_gap(prices):
    tables = td.diagnose({"SPY": prices}, 0.001, 0.0, n_random=20)
    table = tables["components"]
    total = table["buy_hold"] + table[list(td.FACTORS)].sum(axis=1)
    np.testing.assert_allclose(total, table["live_rule"], atol=1e-10)


def test_diagnostics_include_cash_and_development_exposure_matched_baselines(prices):
    tables = td.diagnose(
        {"SPY": prices}, 0.001, 0.02, include_test=True, n_random=10
    )
    benchmarks = tables["benchmarks"]
    assert set(benchmarks["period"]) == {"development", "validation", "test"}
    assert {
        "strategy", "buy_hold", "cash", "development_exposure_matched",
        "past_exposure_only",
    } == set(benchmarks["benchmark"])
    assert {
        "mean_exposure", "mean_cash_balance", "turnover", "transaction_costs",
        "cost_fraction_of_initial_capital", "cash_return_contribution",
        "borrow_cost_return_contribution",
    }.issubset(benchmarks.columns)
    cash = benchmarks[benchmarks["benchmark"] == "cash"]
    assert cash["mean_exposure"].eq(0.0).all()
    assert cash["transaction_costs"].eq(0.0).all()
    assert (cash["cash_return_contribution"] > 0.0).all()
    assert cash["strategy_sharpe_minus_this"].isna().all()
    exposure_matched = benchmarks[
        benchmarks["benchmark"] == "development_exposure_matched"
    ]
    assert exposure_matched["target_exposure"].nunique() == 1


def test_test_period_is_not_read_unless_requested(prices):
    changed = prices.copy()
    changed.loc["2022-01-01":, ["open", "high", "low", "close"]] *= 3
    first = td.diagnose({"SPY": prices}, 0.001, 0.0, n_random=20)
    second = td.diagnose({"SPY": changed}, 0.001, 0.0, n_random=20)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert set(first["benchmarks"]["period"]) == {"development", "validation"}


def test_exposure_matched_comparison_requires_development_history(prices):
    with pytest.raises(ValueError, match="development-period observations"):
        td.diagnose({"SPY": prices.loc["2018-01-01":]}, 0.001, 0.0, n_random=10)


def test_opportunity_cost_of_separate_market_states_sums_to_the_whole(prices):
    result = td.backtest(prices, td.signal_variant(prices), "2012-01-01", 0.001, 0.0)
    odd_weeks = result.index.isocalendar().week.to_numpy() % 2 == 1
    whole = td.opportunity_cost(result)
    first, second = td.opportunity_cost(result[odd_weeks]), td.opportunity_cost(result[~odd_weeks])
    for name, value in whole.items():
        assert first[name] + second[name] == pytest.approx(value, abs=1e-10)


def _hand_made(opens, closes, position):
    index = pd.bdate_range("2020-01-01", periods=len(closes))
    frame = pd.DataFrame({"open": opens, "close": closes}, index=index, dtype=float)
    return frame, pd.DataFrame(
        {"position": position, "strategy_return": 0.0}, index=index)


def test_exit_outcome_stops_at_the_reentry_fill():
    # Out at day 1's open (100), back at day 3's open (98). Day 3 then closes at 80,
    # which happens while invested and must not count as a fall avoided.
    prices, vote = _hand_made([100, 100, 97, 98], [100, 99, 96, 80], [1, 0, 0, 1])
    row = td.exits(prices, vote).iloc[0]
    assert row["further_fall_while_out"] == pytest.approx(96 / 100 - 1)
    assert row["market_move_while_out"] == pytest.approx(98 / 100 - 1)
    assert row["days_out"] == 2


def test_rebound_before_reinvest_ends_at_the_reentry_open():
    # Trough closes at 80; the vote is back at day 3's open (88), which then closes at 95.
    prices, vote = _hand_made(
        [100, 95, 82, 88, 96], [100, 80, 85, 95, 101], [1, 0, 0, 1, 1])
    row = td.episodes(prices, vote, vote).iloc[0]
    assert row["days_to_reinvest"] == 2
    assert row["market_rebound_before_reinvest"] == pytest.approx(88 / 80 - 1)


def test_opportunity_cost_matches_a_day_by_day_recalculation(prices):
    """Recompute from the raw columns, including periods that start mid-history."""
    result = td.backtest(prices, td.signal_variant(prices), "2012-01-01", 0.001, 0.0)
    chunk = result.loc["2018-01-01":"2021-12-31"]
    previous_close = result["close"].shift(1).loc[chunk.index]
    market = chunk["close"] / previous_close - 1
    missed = avoided = 0.0
    for day in chunk.index:
        gap = chunk.at[day, "gross_strategy_return"] - market[day]
        if market[day] > 0:
            missed -= gap
        else:
            avoided += gap
    parts = td.opportunity_cost(chunk)
    assert parts["missed_upside"] == pytest.approx(missed)
    assert parts["avoided_loss"] == pytest.approx(avoided)
