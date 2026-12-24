"""Capital deployment and cash reconciliation."""

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import run_backtest
from portfolio.backtest import backtest_portfolio
from portfolio.risk_controls import (
    DrawdownControl, HoldingPeriodControl, LossLimitControl, VolatilityTargetControl,
)
from research.canonical_evaluation import evaluate_portfolio
from research.portfolio import evaluate_portfolio_prices

GUARD = DrawdownControl(
    warning_threshold=-0.05, reduction_threshold=-0.10,
    reactivation_threshold=-0.05, reduced_multiplier=0.5,
)


def _returns(values):
    index = pd.bdate_range("2024-01-01", periods=len(values))
    return pd.DataFrame({"A": values, "B": values}, index=index)


def _exposure(result):
    return result["weights"].drop(columns="cash").sum(axis=1)


def _run(values, **controls):
    """`values` are the scored days; two flat warm-up rows are added in front.

    Yearly rebalancing: everything after the first scored day is between rebalances.
    """
    return backtest_portfolio(
        _returns([0.0, 0.0, *values]), lookback=2, min_observations=2, rebalance="yearly",
        fee_rate=0.0, risk_controls=controls,
    )


def _prices(returns, start=100.0):
    close = start * np.cumprod(1 + returns)
    index = pd.bdate_range("2023-01-02", periods=len(returns))
    open_ = np.r_[start, close[:-1]]
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
        "close": close, "volume": 1e9,
    }, index=index)


def _basket():
    rng = np.random.default_rng(7)
    return {name: _prices(rng.normal(0.0002, 0.012, 320)) for name in ("SPY", "TLT", "GLD")}


def test_drawdown_multiplier_is_applied_once_not_compounded():
    result = _run([-0.12] + [0.0] * 10, drawdown=GUARD)
    assert _exposure(result).iloc[1:].to_list() == pytest.approx([0.5] * 10)


def test_drawdown_guard_restores_full_exposure_after_recovery():
    result = _run([-0.12, 0, 0.20, 0, 0, 0], drawdown=GUARD)
    assert _exposure(result).iloc[-1] == pytest.approx(1.0)


def test_loss_suspension_ends_after_cooldown():
    control = LossLimitControl(daily_limit=-0.02, weekly_limit=-0.9, monthly_limit=-0.9)
    result = _run([-0.03, 0, 0, 0], loss_limits=control)
    assert _exposure(result).to_list() == pytest.approx([1.0, 0.0, 1.0, 1.0])


def test_holding_exit_is_not_reversed_by_a_later_multiplier_change():
    # After the exit the volatility multiplier moves back towards 1 as the window
    # fills with flat cash days. That must not buy the exited assets back.
    result = _run(
        [0.04, -0.04, 0.04, -0.04] + [0.0] * 8,
        holding_period=HoldingPeriodControl(max_periods=4, cooldown_periods=1),
        volatility_target=VolatilityTargetControl(target=0.05, lookback=4),
    )
    exposure = _exposure(result)
    assert exposure.iloc[2] == pytest.approx(0.25)
    assert exposure.iloc[4:].to_list() == pytest.approx([0.0] * 8)


def test_mid_period_risk_action_is_executed_by_canonical_engine():
    returns = np.r_[np.zeros(80), -0.15, np.zeros(20)]
    prices = {name: _prices(returns) for name in ("SPY", "TLT")}
    result = evaluate_portfolio_prices(
        prices, lookback=60, rebalance="yearly", fee_rate=0.0,
        risk_controls={"drawdown": GUARD},
    )
    assert 1 - result["weights"]["cash"].iloc[-1] == pytest.approx(0.5)


def test_equal_weight_benchmark_does_not_inherit_risk_controls():
    prices = _basket()
    plain = evaluate_portfolio_prices(prices, lookback=60)
    guarded = evaluate_portfolio_prices(
        prices, lookback=60,
        risk_controls={"drawdown": DrawdownControl(-0.01, -0.02, -0.01, 0.5)},
    )
    pd.testing.assert_series_equal(
        guarded["daily"]["equal_weight_equity"], plain["daily"]["equal_weight_equity"]
    )
    assert not np.allclose(
        guarded["daily"]["portfolio_equity"], guarded["daily"]["equal_weight_equity"]
    )


def test_multi_asset_ledger_reconciles_cash_positions_and_pnl():
    """Rebuild cash, shares and P&L from the fill records alone."""
    prices = _basket()
    index = prices["SPY"].index
    targets = pd.DataFrame(np.nan, index=index, columns=list(prices))
    targets.iloc[1] = [0.5, 0.3, 0.2]
    targets.iloc[50] = [0.0, 0.6, 0.4]
    targets.iloc[100] = [0.3, 0.0, 0.3]
    targets.iloc[200] = [0.0, 0.0, 0.0]
    targets.iloc[250] = [0.2, 0.2, 0.2]
    capital = 100_000.0
    result = evaluate_portfolio(
        prices, targets, market="United States", initial_capital=capital, fee_rate=0.001,
    )
    cash, realized, fees = capital, 0.0, 0.0
    shares = dict.fromkeys(prices, 0.0)
    basis = dict.fromkeys(prices, 0.0)
    for date, row in result["daily"].iterrows():
        for fill in row["execution_audit"]:
            name, quantity = fill["asset"], fill["simulated_fill_quantity"]
            if not quantity:
                continue
            value = quantity * fill["fill_price"]
            fees += fill["commission_cost"]
            if fill["side"] == "buy":
                cash -= value + fill["commission_cost"]
                basis[name] += value
                shares[name] += quantity
            else:
                average = basis[name] / shares[name]
                cash += value - fill["commission_cost"]
                realized += value - average * quantity
                basis[name] -= average * quantity
                shares[name] -= quantity
        invested = sum(shares[n] * prices[n].loc[date, "close"] for n in prices)
        unrealized = invested - sum(basis.values())
        assert cash >= -1e-6
        assert cash + invested == pytest.approx(row["equity"], rel=1e-10)
        assert capital + realized + unrealized - fees == pytest.approx(row["equity"], rel=1e-10)
        assert row["cash_weight"] == pytest.approx(cash / row["equity"], abs=1e-10)


@pytest.mark.parametrize("fill", ["next_open", "close"])
def test_single_asset_engine_matches_share_ledger_for_all_in_all_out(fill):
    frame = _basket()["SPY"]
    frame["signal"] = ([0] * 5 + [1] * 40 + [0] * 25 + [1] * 30) * 3 + [0] * 20
    capital, fee = 100_000.0, 0.001
    result = run_backtest(frame, capital, fee, fill=fill)
    cash, shares = capital, 0.0
    target = frame["signal"].shift(1).fillna(0)
    price_column = "open" if fill == "next_open" else "close"
    for i, (date, row) in enumerate(frame.iterrows()):
        if i:
            price = row[price_column]
            if target.iloc[i] == 1 and shares == 0:
                shares, cash = cash / price, -cash * fee
            elif target.iloc[i] == 0 and shares:
                cash += shares * price * (1 - fee)
                shares = 0.0
        # The engine charges the entry fee to equity while staying 100% long, so
        # cash is slightly negative and the two differ by fee * the later move.
        assert cash + shares * row["close"] == pytest.approx(
            result.loc[date, "equity"], rel=2e-3
        )
        assert result.loc[date, "position"] == target.iloc[i]
