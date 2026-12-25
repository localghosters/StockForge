import secretshield

import pandas as pd
import pytest
from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel
from backtesting.reconciliation import BacktestIntegrityError, reconcile_backtest_accounting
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


def test_duplicate_and_unsorted_dates_are_rejected():
    duplicate = pd.DataFrame(
        {"close": [100, 101], "signal": [1, 1]},
        index=pd.to_datetime(["2024-01-02", "2024-01-02"]),
    )
    unsorted = pd.DataFrame(
        {"close": [101, 100], "signal": [1, 1]},
        index=pd.to_datetime(["2024-01-03", "2024-01-02"]),
    )
    with pytest.raises(ValueError, match="unique"):
        run_backtest(duplicate, 1000, 0.0)
    with pytest.raises(ValueError, match="sorted"):
        run_backtest(unsorted, 1000, 0.0)


def test_tampered_accounting_is_rejected_by_independent_reconciliation():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    out = run_backtest(prices, 100_000, 0.0, fill="next_open")
    tampered = out.copy()
    tampered.loc[tampered.index[-1], "equity"] = 999.0
    with pytest.raises(BacktestIntegrityError, match="equity is not reconstructed"):
        reconcile_backtest_accounting(tampered, initial_capital=100_000, fill="next_open")


def test_deterministic_randomized_accounting_reconciliation():
    rng = __import__("numpy").random.default_rng(20261225)
    import numpy as np
    for seed in range(100):
        n = 12 + seed % 20
        close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, n)))
        opens = np.r_[close[0], close[:-1] * (1 + rng.normal(0, 0.002, n - 1))]
        signal = rng.choice([-1.0, -0.25, 0.0, 0.5, 1.0], size=n)
        frame = pd.DataFrame(
            {"open": opens, "close": close, "signal": signal},
            index=pd.bdate_range("2024-01-01", periods=n),
        )
        out = run_backtest(
            frame,
            100_000,
            0.001,
            borrow_rate=0.02,
            fill="next_open",
        )
        check = out.attrs["integrity"]
        assert check["status"] == "verified"


def test_positional_indexes_are_explicit_and_next_open_does_not_fabricate_dates():
    positional = pd.DataFrame({"close": [100, 101], "signal": [1, 1]})
    close = run_backtest(positional, 1000, 0.0, fill="close")
    assert close.attrs["index_type"] == "positional"
    assert close.attrs["provenance"].startswith("positional-index")
    positional_next = run_backtest(
        positional.assign(open=[100, 100]),
        1000,
        0.0,
        fill="next_open",
    )
    assert positional_next.attrs["provenance"] == (
        "positional-index next_open-fill simulation; no market dates"
    )


def test_invalid_string_and_timezone_indexes_are_handled_explicitly():
    with pytest.raises(ValueError, match="DatetimeIndex or positional integer"):
        run_backtest(
            pd.DataFrame(
                {"close": [100, 101], "signal": [1, 1]},
                index=["2024-01-02", "2024-01-03"],
            ),
            1000,
            0.0,
            fill="close",
        )
    tz = pd.DataFrame(
        {"open": [100, 100], "close": [100, 110], "signal": [1, 1]},
        index=pd.DatetimeIndex(
            ["2024-01-02", "2024-01-03"], tz="America/New_York"
        ),
    )
    assert run_backtest(tz, 1000, 0.0, fill="next_open").index.tz is not None


def test_missing_calendar_dates_remain_visible_without_fabricated_rows():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-04"])
    frame = pd.DataFrame(
        {"open": [100, 100], "close": [100, 110], "signal": [1, 1]},
        index=index,
    )
    out = run_backtest(frame, 1000, 0.0, fill="next_open")
    assert list(out.index) == list(index)
    assert len(out) == 2


def test_tampered_execution_audit_cost_is_failed():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    out = run_backtest(
        prices,
        100_000,
        0.0,
        fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.01),
    )
    tampered = out.copy()
    audit = dict(tampered["execution_audit"].dropna().iloc[0])
    audit["execution_cost"] = float(audit["execution_cost"]) + 123.0
    first_trade_index = tampered.index[tampered["trade"].gt(0)][0]
    tampered.at[first_trade_index, "execution_audit"] = audit
    check = reconcile_backtest_accounting(
        tampered,
        initial_capital=100_000,
        fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.01),
    )
    assert check["checks"]["cost_reconciliation"] == "failed"
    assert check["status"] == "failed"


def test_missing_or_empty_execution_audits_are_unavailable_not_passed():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    out = run_backtest(
        prices,
        100_000,
        0.0,
        fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.01),
    )
    model = ExecutionCostModel(commission_percent=0.01)
    missing = out.copy()
    missing.loc[missing["trade"] > 0, "execution_audit"] = None
    check = reconcile_backtest_accounting(
        missing, initial_capital=100_000, fill="next_open",
        execution_cost=model,
    )
    assert check["checks"]["cost_reconciliation"] == "unavailable"
    assert check["status"] == "unavailable"

    empty = out.copy()
    empty.loc[empty["trade"] > 0, "execution_audit"] = {}
    check = reconcile_backtest_accounting(
        empty, initial_capital=100_000, fill="next_open",
        execution_cost=model,
    )
    assert check["checks"]["cost_reconciliation"] == "unavailable"
    assert check["status"] == "unavailable"


def test_legacy_fee_and_zero_cost_models_have_explicit_cost_states():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    zero = run_backtest(prices, 100_000, 0.0, fill="next_open")
    assert zero.attrs["integrity"]["checks"]["cost_reconciliation"] == "passed"
    assert zero.attrs["integrity"]["status"] == "verified"
    legacy = run_backtest(prices, 100_000, 0.01, fill="next_open")
    assert legacy.attrs["integrity"]["checks"]["cost_reconciliation"] == "passed"
    assert legacy.attrs["integrity"]["status"] == "verified"
    tampered = legacy.copy()
    tampered.loc[tampered.index[-1], "transaction_cost"] += 1.0
    check = reconcile_backtest_accounting(
        tampered, initial_capital=100_000, fill="next_open", fee_rate=0.01,
    )
    assert check["checks"]["cost_reconciliation"] == "failed"
    assert check["status"] == "failed"


def test_cost_reconciliation_without_trades_is_not_applicable():
    prices = _next_open_prices([100.0, 110.0, 121.0], [0.0, 0.0, 0.0])
    out = run_backtest(
        prices,
        100_000,
        0.0,
        fill="next_open",
        execution_cost=ExecutionCostModel(commission_percent=0.01),
    )
    assert out.attrs["integrity"]["checks"]["cost_reconciliation"] == "not_applicable"
    assert out.attrs["integrity"]["status"] == "verified"


def test_buy_hold_next_open_uses_open_entry_and_close_to_close_afterwards():
    frame = pd.DataFrame(
        {
            "open": [50.0, 80.0, 90.0, 70.0],
            "close": [100.0, 120.0, 60.0, 75.0],
            "signal": [0.0, 0.0, 0.0, 0.0],
        },
        index=pd.bdate_range("2024-01-02", periods=4),
    )
    out = run_backtest(frame, 1000.0, 0.0, fill="next_open")
    assert out["buy_hold"].tolist() == pytest.approx([
        1000.0,
        1000.0 * 120 / 80,
        1000.0 * 120 / 80 * 60 / 120,
        1000.0 * 120 / 80 * 60 / 120 * 75 / 60,
    ])


def test_tampered_gross_position_pnl_is_rejected():
    prices = _next_open_prices([100.0, 110.0, 121.0], [1.0, 1.0, 1.0])
    out = run_backtest(prices, 100_000, 0.0, fill="next_open")
    tampered = out.copy()
    tampered.loc[tampered.index[-1], "gross_strategy_return"] = 0.123
    with pytest.raises(BacktestIntegrityError, match="gross equity|position P&L"):
        reconcile_backtest_accounting(
            tampered, initial_capital=100_000, fill="next_open"
        )
