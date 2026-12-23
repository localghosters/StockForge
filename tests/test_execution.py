import pytest
import pandas as pd
import numpy as np

from backtesting.engine import run_backtest

from backtesting.execution import (
    ExecutionCostModel,
    LiquidityConstraints,
    simulate_order,
)


def test_execution_cost_is_hand_calculated_without_double_counting():
    costs = ExecutionCostModel(
        commission_fixed=1.0,
        commission_percent=0.001,
        minimum_cost=3.0,
    )
    assert costs.transaction_cost(100, 10) == pytest.approx(3.0)
    costs = ExecutionCostModel(
        commission_fixed=0.0,
        commission_percent=0.001,
        minimum_cost=0.0,
        spread_bps=20,
        slippage_bps=10,
        impact_bps=0,
    )
    assert costs.transaction_cost(100, 10) == pytest.approx(1.0)
    assert costs.fill_price("buy", 10) == pytest.approx(10.02)
    assert costs.fill_price("sell", 10) == pytest.approx(9.98)
    assert costs.transaction_cost(0, 10) == 0


def test_execution_cost_components_are_applied_once_on_filled_quantity():
    model = ExecutionCostModel(
        commission_fixed=1,
        commission_percent=0.01,
        spread_bps=20,
        slippage_bps=10,
        impact_bps=100,
    )
    result = simulate_order(
        side="buy",
        order_type="market",
        requested_quantity=10,
        reference_price=100,
        available_volume=20,
        liquidity=LiquidityConstraints(max_participation=0.25),
        cost_model=model,
    )
    # 5 shares fill at $100.45: 10 bps half-spread, 10 bps slippage,
    # and 25 bps participation-scaled impact.
    assert result["simulated_fill_quantity"] == pytest.approx(5)
    assert result["fill_price"] == pytest.approx(100.45)
    assert result["commission_cost"] == pytest.approx(1 + 0.01 * 5 * 100.45)
    assert result["price_impact_cost"] == pytest.approx(5 * 0.45)
    assert result["execution_cost"] == pytest.approx(
        result["commission_cost"] + result["price_impact_cost"]
    )


def test_market_order_partial_fill_and_remaining_quantity():
    result = simulate_order(
        side="buy",
        order_type="market",
        requested_quantity=100,
        reference_price=10,
        available_volume=500,
        liquidity=LiquidityConstraints(max_participation=0.10),
        cost_model=ExecutionCostModel(),
    )
    assert result["simulated_fill_quantity"] == 50
    assert result["remaining_quantity"] == 50
    assert result["rejected_quantity"] == 0
    assert result["state"] == "partially_filled"


def test_limit_rejection_stop_activation_and_volume_unavailable():
    limit = simulate_order(
        side="buy",
        order_type="limit",
        requested_quantity=10,
        reference_price=11,
        limit_price=10,
    )
    assert limit["state"] == "rejected"
    assert limit["reason"] == "limit_not_reached"

    stop = simulate_order(
        side="sell",
        order_type="stop",
        requested_quantity=10,
        reference_price=9,
        stop_price=10,
    )
    assert stop["simulated_fill_quantity"] == 10
    assert stop["state"] == "filled"

    unavailable = simulate_order(
        side="buy",
        order_type="market",
        requested_quantity=10,
        reference_price=10,
        liquidity=LiquidityConstraints(require_volume=True),
    )
    assert unavailable["state"] == "rejected"
    assert unavailable["reason"] == "volume_unavailable"
    assert unavailable["rejected_quantity"] == 10
    limited_without_volume = simulate_order(
        side="buy",
        order_type="market",
        requested_quantity=10,
        reference_price=10,
        liquidity=LiquidityConstraints(max_participation=0.5),
    )
    assert limited_without_volume["reason"] == "volume_unavailable"


def test_execution_delayed_next_bar_is_recorded_in_audit():
    result = simulate_order(
        side="buy",
        order_type="market",
        requested_quantity=10,
        reference_price=12,
        available_volume=1000,
        signal_timestamp="2024-01-01",
        order_timestamp="2024-01-02",
    )
    assert result["execution_model"] == "next_bar"
    assert result["signal_timestamp"] == "2024-01-01"
    assert result["order_creation_timestamp"] == "2024-01-02"


def test_backtest_engine_exposes_execution_cost_and_audit():
    index = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame({
        "open": [100, 100, 110],
        "high": [100, 105, 110],
        "low": [100, 95, 105],
        "close": [100, 100, 110],
        "volume": [1000, 1000, 1000],
        "signal": [1, 1, 0],
    }, index=index)
    cost = ExecutionCostModel(commission_fixed=1.0)
    result = run_backtest(
        df,
        initial_capital=1000,
        fee_rate=0.0,
        execution_cost=cost,
    )
    records = [record for record in result["execution_audit"] if record is not None]
    assert records
    assert all("requested_quantity" in record for record in records)
    assert all("commission_cost" in record for record in records)
    assert all("price_impact_cost" in record for record in records)
    assert (result["execution_cost_fraction"] > 0).any()


def test_backtest_engine_applies_partial_liquidity_fill():
    index = pd.bdate_range("2024-01-01", periods=4)
    df = pd.DataFrame({
        "open": [100, 100, 100, 100],
        "high": [100, 100, 100, 100],
        "low": [100, 100, 100, 100],
        "close": [100, 100, 100, 100],
        "volume": [10, 10, 10, 10],
        "signal": [0, 1, 1, 1],
    }, index=index)
    result = run_backtest(
        df,
        initial_capital=1000,
        fee_rate=0.0,
        execution_cost=ExecutionCostModel(),
        liquidity=LiquidityConstraints(max_participation=0.10),
    )
    record = result["execution_audit"].iloc[2]
    assert record["state"] == "partially_filled"
    assert record["simulated_fill_quantity"] == pytest.approx(1)
    assert record["requested_quantity"] == pytest.approx(10)
    assert record["remaining_quantity"] == pytest.approx(9)
    assert record["requested_notional"] == pytest.approx(1000)
    assert record["actual_executed_notional"] == pytest.approx(100)
    assert result["position"].iloc[2] == pytest.approx(0.1)
    next_fill = result["execution_audit"].iloc[3]
    assert next_fill["requested_quantity"] == pytest.approx(9)
    assert next_fill["simulated_fill_quantity"] == pytest.approx(1)
    assert result["position"].iloc[3] == pytest.approx(0.2)
    assert result["trade"].iloc[3] == pytest.approx(0.1)


def test_backtest_rejects_ambiguous_legacy_and_model_fee_combination():
    df = pd.DataFrame({"close": [100, 101], "signal": [1, 1]})
    with pytest.raises(ValueError, match="fee_rate must be zero"):
        run_backtest(
            df,
            initial_capital=1000,
            fee_rate=0.001,
            execution_cost=ExecutionCostModel(commission_percent=0.001),
        )
