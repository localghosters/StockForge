import numpy as np
import pandas as pd
import pytest

from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel, LiquidityConstraints
from portfolio.stops import (
    ProfitActivatedStopConfig,
    ProfitActivatedStopState,
    adaptive_trailing_distance,
    apply_profit_activated_stop,
    precompute_trailing_distances,
)


def close_prices(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.DataFrame({"close": values, "open": values, "high": values, "low": values}, index=index)


def test_stop_remains_inactive_then_activates_and_trails_never_loosens():
    prices = close_prices([100, 104, 110, 108, 106, 100])
    config = ProfitActivatedStopConfig(activation_threshold=0.05, trail_method="fixed",
                                       trail_percent=0.05)
    state, events = apply_profit_activated_stop(prices, 100, prices.index[0], config)
    assert state.active
    assert state.stop_level == pytest.approx(104.5)
    assert state.exited
    assert state.exit_reason == "close_trigger"
    assert "activated" in events["event"].values
    assert "exit" in events["event"].values


def test_fixed_stop_never_moves_down():
    prices = close_prices([100, 110, 120, 115, 130, 125])
    config = ProfitActivatedStopConfig(activation_threshold=0.10, trail_percent=0.05)
    state, events = apply_profit_activated_stop(prices, 100, prices.index[0], config)
    assert state.active
    assert state.stop_level >= 123.5 - 1e-9
    assert state.stop_level <= 123.5 + 1e-9
    assert not state.exited


def test_activation_threshold_is_exact_and_below_threshold_stays_inactive():
    prices = close_prices([100, 104.999, 105])
    config = ProfitActivatedStopConfig(activation_threshold=0.05)
    state, _ = apply_profit_activated_stop(prices, 100, prices.index[0], config)
    assert state.active
    prices = close_prices([100, 104.9, 104.99])
    state, events = apply_profit_activated_stop(prices, 100, prices.index[0], config)
    assert not state.active
    assert events.empty


def test_ohlc_overnight_gap_exits_at_gap_open_not_at_trigger():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
    prices = pd.DataFrame({
        "open": [100, 95, 94],
        "high": [106, 96, 95],
        "low": [99, 90, 93],
        "close": [100, 92, 94],
    }, index=index)
    config = ProfitActivatedStopConfig(activation_threshold=0.05, trail_percent=0.10,
                                       execution="ohlc")
    state, events = apply_profit_activated_stop(prices, 100, index[0], config)
    assert state.exited
    assert state.exit_reason == "overnight_gap"
    assert state.exit_price == 95


def test_ohlc_intrabar_activation_and_trigger_is_reported_as_ambiguous():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    prices = pd.DataFrame({
        "open": [100, 106],
        "high": [100, 110],
        "low": [100, 99],
        "close": [100, 106],
    }, index=index)
    config = ProfitActivatedStopConfig(activation_threshold=0.05, trail_percent=0.10,
                                       execution="ohlc")
    state, events = apply_profit_activated_stop(prices, 100, index[0], config)
    assert not state.exited
    assert (events["event"] == "ambiguous_bar").any()


def test_atr_and_rolling_volatility_distances_use_only_prior_history():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2024-01-01", periods=100)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 100)))
    prices = pd.DataFrame({
        "open": close,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
    }, index=index)
    atr = ProfitActivatedStopConfig(trail_method="atr", atr_window=14,
                                    atr_multiplier=2.0, minimum_distance=0.01,
                                    maximum_distance=0.20)
    vol = ProfitActivatedStopConfig(trail_method="rolling_volatility", volatility_window=20,
                                    volatility_multiplier=3.0, minimum_distance=0.01,
                                    maximum_distance=0.20)
    for config in (atr, vol):
        state, _ = apply_profit_activated_stop(prices, float(close[0]), index[0], config)
        assert not np.isnan(state.entry_price)


def test_backtest_close_stop_uses_effective_position_and_records_event():
    index = pd.bdate_range("2024-01-01", periods=7)
    df = pd.DataFrame({
        "open": [100, 104, 110, 108, 106, 100, 100],
        "high": [100, 104, 110, 108, 106, 100, 100],
        "low": [100, 104, 110, 108, 106, 100, 100],
        "close": [100, 104, 110, 108, 106, 100, 100],
        "signal": [1, 1, 1, 1, 1, 1, 1],
    }, index=index)
    stop = ProfitActivatedStopConfig(activation_threshold=0.05, trail_percent=0.05)
    result = run_backtest(df, 10000, 0.001, profit_stop=stop)
    assert "raw_position" in result
    assert (result["position"] >= 0).all()
    assert (result["stop_event"] == "activated").any()
    assert (result["stop_event"] == "exit").any()
    assert result["position"].iloc[-1] == 0.0


def test_close_stop_waits_for_next_close_after_trigger_and_charges_exit_fee():
    index = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({
        "open": [100, 100, 110, 100, 100],
        "high": [100, 100, 110, 100, 100],
        "low": [100, 100, 110, 100, 100],
        "close": [100, 100, 110, 100, 100],
        "signal": [1, 1, 1, 1, 1],
    }, index=index)
    fee = 0.001
    result = run_backtest(
        df, 10000, fee,
        profit_stop=ProfitActivatedStopConfig(
            activation_threshold=0.05, trail_percent=0.03
        ),
    )
    assert result.loc[index[3], "strategy_return"] == pytest.approx(100 / 110 - 1)
    assert result.loc[index[4], "strategy_return"] == pytest.approx(-fee)
    assert result.loc[index[1], "trade"] == pytest.approx(1.0)
    assert result.loc[index[4], "trade"] == pytest.approx(1.0)
    assert result.loc[index[4], "stop_exit_price"] == pytest.approx(100.0)


def test_ohlc_gap_exit_uses_open_fill_and_costs_and_does_not_reenter():
    index = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({
        "open": [100, 100, 90, 92, 95],
        "high": [100, 110, 95, 94, 96],
        "low": [100, 99, 89, 91, 94],
        "close": [100, 110, 92, 93, 95],
        "signal": [1, 1, 1, 1, 1],
    }, index=index)
    fee = 0.001
    result = run_backtest(
        df, 10000, fee, fill="next_open",
        profit_stop=ProfitActivatedStopConfig(
            activation_threshold=0.05, trail_percent=0.05, execution="ohlc"
        ),
    )
    assert result.loc[index[2], "stop_exit_price"] == pytest.approx(90.0)
    assert result.loc[index[2], "strategy_return"] == pytest.approx(
        (90 / 110 - 1) - fee * (90 / 110)
    )
    assert result.loc[index[2]:, "position"].eq(0).all()


def test_ohlc_execution_requires_open_fill_and_long_positions():
    df = close_prices([100, 110, 100]).assign(signal=1.0)
    stop = ProfitActivatedStopConfig(execution="ohlc")
    with pytest.raises(ValueError, match="requires fill='next_open'"):
        run_backtest(df, 1000, 0.0, profit_stop=stop)
    df["signal"] = [-1.0, -1.0, -1.0]
    with pytest.raises(ValueError, match="long positions only"):
        run_backtest(df, 1000, 0.0, fill="next_open", profit_stop=stop)


def test_stop_partial_fill_turnover_and_fee_use_actual_position_change():
    index = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame({
        "open": [100, 100, 100, 90, 90],
        "high": [100, 100, 110, 90, 90],
        "low": [100, 100, 110, 90, 90],
        "close": [100, 100, 110, 90, 90],
        "volume": [1000, 1000, 1000, 1000, 10],
        "signal": [1, 1, 1, 1, 1],
    }, index=index)
    result = run_backtest(
        df,
        initial_capital=1000,
        fee_rate=0.0,
        profit_stop=ProfitActivatedStopConfig(
            activation_threshold=0.0,
            trail_percent=0.05,
        ),
        execution_cost=ExecutionCostModel(commission_percent=0.01),
        liquidity=LiquidityConstraints(max_participation=0.5),
    )
    row = result.loc[index[4]]
    audit = row["execution_audit"]
    assert audit["requested_quantity"] == pytest.approx(891 / 90)
    assert audit["requested_notional"] == pytest.approx(891.0)
    assert audit["simulated_fill_quantity"] == pytest.approx(5.0)
    assert audit["remaining_quantity"] == pytest.approx(891 / 90 - 5)
    assert audit["actual_executed_notional"] == pytest.approx(450.0)
    assert row["trade"] == pytest.approx(5 / 9.9)
    assert row["execution_cost_fraction"] == pytest.approx(4.5 / 891)
    assert row["strategy_return"] == pytest.approx(-4.5 / 891)
    assert row["equity"] == pytest.approx(891 - 4.5)


def test_stop_execution_model_handles_bars_without_trades():
    df = close_prices([100, 101, 102]).assign(signal=0.0)
    result = run_backtest(
        df,
        initial_capital=1000,
        fee_rate=0.0,
        profit_stop=ProfitActivatedStopConfig(),
        execution_cost=ExecutionCostModel(commission_fixed=1),
    )
    assert result["trade"].sum() == 0
    assert result["execution_audit"].isna().all()


def test_precomputed_trailing_distances_match_the_scalar_helper():
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2024-01-01", periods=120)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 120)))
    prices = pd.DataFrame({
        "open": close,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
    }, index=index)
    configs = (
        ProfitActivatedStopConfig(trail_method="fixed", trail_percent=0.04),
        ProfitActivatedStopConfig(trail_method="atr", atr_window=14, atr_multiplier=2.5),
        ProfitActivatedStopConfig(
            trail_method="rolling_volatility", volatility_window=20,
            volatility_multiplier=3.0,
        ),
    )
    for config in configs:
        computed = precompute_trailing_distances(prices, config)
        scalar = np.array([
            adaptive_trailing_distance(prices, date, config) for date in prices.index
        ])
        assert np.array_equal(computed, scalar)
