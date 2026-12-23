import pandas as pd
import pytest

from portfolio.diagnostics import trade_stats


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
