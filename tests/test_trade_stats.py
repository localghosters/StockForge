import pandas as pd
import pytest

from backtesting.engine import run_backtest
from portfolio.diagnostics import trade_log, trade_stats


def test_trade_stats_reports_profit_factor_and_undefined_no_loss_case():
    portfolio = pd.DataFrame({
        "position": [1, 0],
        "trade": [1, 1],
        "borrow": [0.0, 0.0],
    })
    trades = pd.DataFrame({
        "return": [0.20, -0.10, 0.10, -0.05],
        "days": [2, 1, 3, 1],
    })

    stats = trade_stats(trades, portfolio, fee_rate=0.001)
    assert stats["profit_factor"] == pytest.approx(2.0)

    no_losses = trade_stats(trades[trades["return"] > 0], portfolio, fee_rate=0.001)
    assert no_losses["profit_factor"] is None
    assert trade_stats(trades.iloc[:0], portfolio, fee_rate=0.001)["profit_factor"] is None


def test_terminal_position_is_open_and_excluded_from_completed_trade_statistics():
    index = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.DataFrame({
        "open": [100.0] * 6,
        "close": [100.0] * 6,
        "signal": [1.0, 1.0, 0.0, 0.0, -1.0, -1.0],
    }, index=index)
    result = run_backtest(prices, 1000, 0.0, fill="next_open")
    trades = trade_log(result)
    stats = trade_stats(trades, result, fee_rate=0.0)

    assert trades["status"].tolist() == ["closed", "open"]
    assert trades["is_open"].tolist() == [False, True]
    assert stats["trades"] == 2
    assert stats["completed_trades"] == 1
    assert stats["open_trades"] == 1
    assert stats["profit_factor"] is None
