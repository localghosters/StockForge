import numpy as np
import pandas as pd
import pytest

from live.signals_today import apply_live_drawdown_guard
from live.track import simulate
from research import trend_diagnostics as td
from research import trend_investigation as ti


def _prices(seed, drift=0.0003):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2004-01-01", "2023-12-29")
    close = 100 * np.cumprod(1 + rng.normal(drift, 0.012, len(index)))
    open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.003, len(index)))
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
        "close": close, "volume": 1e6,
    }, index=index)


@pytest.fixture(scope="module")
def data():
    return {"SPY": _prices(1), "TLT": _prices(2), "GLD": _prices(3)}


def test_gap_parts_add_up_exactly(data):
    result = td.backtest(data["SPY"], td.signal_variant(data["SPY"]), "2012-01-01", 0.001, 0.0)
    split = ti.gap_split(result.loc["2018-01-01":"2021-12-31"])
    total = split["held_less"] + split["timing"] + split["fill"] + split["costs"]
    assert total == pytest.approx(split["gap"], abs=1e-12)


def test_constant_exposure_has_no_timing_term():
    market = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    low, high = ti.timing_ci(np.full(300, 0.6), market, n_boot=50)
    assert low == pytest.approx(0, abs=1e-12) and high == pytest.approx(0, abs=1e-12)


def test_interactions_add_up_to_the_live_rule():
    rng = np.random.default_rng(4)
    values = {frozenset(f for i, f in enumerate(td.FACTORS) if bits >> i & 1): rng.normal()
              for bits in range(8)}
    assert values[frozenset()] + sum(ti.interactions(values).values()) == pytest.approx(values[ti.LIVE])


def test_guard_replay_matches_the_live_guard_on_every_day():
    # A steady fall and recovery, so that the guard both trips and releases.
    index = pd.bdate_range("2020-01-01", periods=260)
    step = np.r_[np.full(80, 0.001), np.full(80, -0.004), np.full(100, 0.006)]
    close = 100 * np.cumprod(1 + step)
    frame = pd.DataFrame({"open": np.r_[100, close[:-1]], "close": close}, index=index)
    targets = pd.DataFrame({"A": 1.0}, index=index)
    scaled, scale = ti.guarded_targets(targets, {"A": frame}, 0.001, 0.0)
    equity = simulate(scaled, {"A": frame}, 0.001, 0.0)["paper_equity"]
    assert set(scale) == {1.0, 0.5}
    for day in range(1, len(index)):
        live = apply_live_drawdown_guard(pd.DataFrame({"weight": [1.0]}), equity.iloc[:day])
        assert live["weight"].iloc[0] == scale.iloc[day], index[day]


def test_prices_after_validation_are_never_used(data):
    changed = {t: f.copy() for t, f in data.items()}
    for frame in changed.values():
        frame.loc["2022-01-01":, ["open", "high", "low", "close"]] *= 3
    first, second = ti.investigate(data), ti.investigate(changed)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_each_portfolio_period_ends_where_the_period_ends(data):
    table = ti.investigate(data)["portfolio"]
    for period, (start, end) in ti.PERIODS.items():
        rows = table[table["period"] == period]
        assert rows["first_day"].min() >= pd.Timestamp(start).date()
        assert rows["last_day"].max() <= pd.Timestamp(end).date()


def test_later_prices_do_not_change_earlier_portfolio_results(data):
    cut = {t: f.loc[:"2017-12-31"] for t, f in data.items()}
    full, short = ti.investigate(data)["portfolio"], ti.investigate(cut)["portfolio"]
    pd.testing.assert_frame_equal(
        full[full["period"] == "development"].reset_index(drop=True),
        short[short["period"] == "development"].reset_index(drop=True))
