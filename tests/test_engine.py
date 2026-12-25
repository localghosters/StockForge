import secretshield

import pandas as pd
import pytest
from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel
from portfolio.diagnostics import action_log


def test_cash_signal_keeps_capital_unchanged():
    df = pd.DataFrame({"close": [100, 101, 102, 103], "signal": [0, 0, 0, 0]})
    out = run_backtest(df, 1000, 0.0)
    assert out["equity"].iloc[-1] == 1000


def test_always_invested_matches_price_change():
    df = pd.DataFrame({"close": [100, 101, 102, 103], "signal": [1, 1, 1, 1]})
    out = run_backtest(df, 1000, 0.0)
    assert out["equity"].iloc[-1] == pytest.approx(1000 * 103 / 101)


def _next_open_prices(close, signal):
    return pd.DataFrame({
        "open": [close[0], *close[:-1]],
        "close": close,
        "signal": signal,
    }, index=pd.date_range("2024-01-02", periods=len(close), freq="B"))


def test_rising_and_falling_prices_respect_long_position_direction():
    rising = run_backtest(
        _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0]),
        100_000, 0.0, fill="next_open",
    )
    falling = run_backtest(
        _next_open_prices([100.0, 90.0, 81.0], [1.0, 1.0, 1.0]),
        100_000, 0.0, fill="next_open",
    )

    assert rising["equity"].iloc[-1] == pytest.approx(121_000)
    assert falling["equity"].iloc[-1] == pytest.approx(81_000)


def test_flat_prices_preserve_equity_for_an_always_long_strategy():
    flat = _next_open_prices([100.0, 100.0, 100.0], [1.0, 1.0, 1.0])
    out = run_backtest(flat, 100_000, 0.0, fill="next_open")

    assert out["equity"].tolist() == pytest.approx([100_000] * 3)


def test_no_trade_strategy_preserves_initial_equity():
    flat = _next_open_prices([100.0, 100.0, 100.0], [0.0, 0.0, 0.0])
    out = run_backtest(flat, 100_000, 0.0, fill="next_open")

    assert out["trade"].sum() == pytest.approx(0.0)
    assert out["position"].eq(0.0).all()
    assert out["equity"].tolist() == pytest.approx([100_000] * 3)


def test_always_long_strategy_matches_buy_and_hold_at_same_fill_prices():
    prices = pd.DataFrame({
        "open": [100.0, 102.0, 104.0, 105.0],
        "close": [100.0, 105.0, 100.0, 110.0],
        "signal": [1.0, 1.0, 1.0, 1.0],
    })
    out = run_backtest(prices, 100_000, 0.0, fill="next_open")

    assert out["equity"].iloc[0] == pytest.approx(100_000)
    assert out["buy_hold"].iloc[0] == pytest.approx(100_000)
    assert out["equity"].tolist() == pytest.approx(out["buy_hold"].tolist())


def test_short_only_position_gains_when_price_falls():
    prices = _next_open_prices([100.0, 90.0, 81.0], [-1.0, -1.0, -1.0])
    out = run_backtest(prices, 100_000, 0.0, fill="next_open")

    assert out["position"].tolist() == pytest.approx([0.0, -1.0, -1.0])
    assert out["equity"].iloc[-1] == pytest.approx(121_000)


def test_nonzero_transaction_cost_reduces_equity_by_the_charged_amount():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    gross = run_backtest(prices, 100_000, 0.0, fill="next_open")
    net = run_backtest(prices, 100_000, 0.01, fill="next_open")

    assert gross["equity"].iloc[-1] == pytest.approx(121_000)
    assert net["transaction_cost"].sum() == pytest.approx(1_000)
    assert net["equity"].iloc[-1] == pytest.approx(119_900)
    assert net["equity"].iloc[-1] < gross["equity"].iloc[-1]


def test_daily_returns_compound_instead_of_summing():
    prices = _next_open_prices([100.0, 110.0, 99.0], [1.0, 1.0, 1.0])
    out = run_backtest(prices, 100_000, 0.0, fill="next_open")

    assert out["strategy_return"].iloc[1:].tolist() == pytest.approx([0.1, -0.1])
    assert out["equity"].iloc[-1] == pytest.approx(99_000)


def test_close_fill_does_not_earn_signal_bar_return():
    df = pd.DataFrame({"close": [100, 110, 100], "signal": [1, 1, 1]})
    out = run_backtest(df, 1000, 0.0, fill="close")

    assert out["position"].tolist() == [0.0, 1.0, 1.0]
    assert out["strategy_return"].iloc[1] == pytest.approx(0.0)
    assert out["strategy_return"].iloc[2] == pytest.approx(100 / 110 - 1)
    assert out.attrs["fill_assumption"] == "next_available_close"


def test_next_open_long_short_returns_and_reversal_are_signed_correctly():
    df = pd.DataFrame({
        "open": [100.0] * 4,
        "close": [100.0, 110.0, 100.0, 90.0],
        "signal": [1.0, 1.0, -1.0, -1.0],
    }, index=pd.date_range("2024-01-02", periods=4, freq="B"))

    out = run_backtest(
        df, 1000, 0.0, fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.0),
    )

    assert out["position"].tolist() == [0.0, 1.0, 1.0, -1.0]
    assert out["strategy_return"].iloc[1:].tolist() == pytest.approx(
        [0.1, 100 / 110 - 1, 0.1]
    )
    assert out["trade"].iloc[3] == pytest.approx(2.0)
    reversal = out["execution_audit"].iloc[3]
    assert reversal["signal_timestamp"] == df.index[2]
    assert reversal["order_creation_timestamp"] == df.index[3]


def test_buy_hold_uses_the_same_execution_timing_as_the_strategy():
    df = pd.DataFrame({
        "open": [100.0, 105.0, 110.0],
        "close": [100.0, 110.0, 121.0],
        "signal": [0.0, 0.0, 0.0],
    })
    next_open = run_backtest(df, 1000, 0.0, fill="next_open")
    next_close = run_backtest(df, 1000, 0.0, fill="close")

    assert next_open["buy_hold"].tolist() == pytest.approx(
        [1000.0, 1000 * 110 / 105, 1000 * 121 / 105]
    )
    assert next_close["buy_hold"].tolist() == pytest.approx([1000.0, 1000.0, 1100.0])


def test_costs_use_actual_reversal_notional_and_current_equity():
    df = pd.DataFrame({
        "open": [100.0] * 4,
        "close": [100.0] * 4,
        "signal": [1.0, 1.0, -1.0, 0.0],
    })
    out = run_backtest(
        df,
        1000,
        0.0,
        borrow_rate=0.252,
        fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.01),
    )

    entry, reversal = out["execution_audit"].iloc[1], out["execution_audit"].iloc[3]
    assert entry["requested_notional"] == pytest.approx(1000)
    assert reversal["requested_notional"] == pytest.approx(1980)
    assert out["trade"].iloc[3] == pytest.approx(2.0)
    assert out["transaction_cost"].sum() == pytest.approx(29.8)
    assert out["borrow"].iloc[3] == pytest.approx(0.001)
    assert out["equity"].iloc[-1] == pytest.approx(1000 * (1 - 0.01) * (1 - 0.021))
    assert out["gross_equity"].iloc[-1] == pytest.approx(1000)


def test_action_log_uses_the_configured_execution_price():
    df = pd.DataFrame({
        "open": [100.0, 101.0, 102.0],
        "close": [100.0, 102.0, 103.0],
        "signal": [1.0, 1.0, 1.0],
        "regime": ["RANGE"] * 3,
    })
    next_open = run_backtest(df, 1000, 0.0, fill="next_open")
    next_close = run_backtest(df, 1000, 0.0, fill="close")

    assert action_log(next_open).iloc[0]["price"] == pytest.approx(101.0)
    assert action_log(next_close).iloc[0]["price"] == pytest.approx(102.0)


def test_invalid_frames_fail_with_clear_errors():
    pytest.raises(ValueError, run_backtest, pd.DataFrame(), 1000, 0.0)
    pytest.raises(ValueError, run_backtest, pd.DataFrame({"close": [100], "signal": [float("nan")]}), 1000, 0.0)
    pytest.raises(ValueError, run_backtest, pd.DataFrame({"close": [100], "signal": [1], "open": [0]}),
                  1000, 0.0, fill="next_open")
