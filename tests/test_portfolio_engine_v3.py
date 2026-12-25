import numpy as np
import pandas as pd
import pytest

from portfolio.engine_v3 import (
    PortfolioEngineConfig,
    PortfolioEngineV3,
    historical_tail_risk,
)


def _asset_prices(seed_offset=0):
    index = pd.bdate_range("2024-01-02", periods=6)
    first = np.array([100, 101, 102, 103, 104, 105], dtype=float)
    second = np.array([50, 49, 51, 50, 52, 53], dtype=float) + seed_offset
    return {
        "A": pd.DataFrame(
            {
                "open": first,
                "high": first + 2,
                "low": first - 2,
                "close": first + np.array([0, 1, 0, 1, 0, 1]),
                "volume": np.full(6, 10000),
            },
            index=index,
        ),
        "B": pd.DataFrame(
            {
                "open": second,
                "high": second + 1,
                "low": second - 1,
                "close": second + np.array([0, -1, 1, 0, 1, 0]),
                "volume": np.full(6, 10000),
            },
            index=index,
        ),
    }


def _targets(prices):
    index = next(iter(prices.values())).index
    return pd.DataFrame(
        {
            "A": [np.nan, 0.6, 0.6, 0.5, 0.5, 0.5],
            "B": [np.nan, 0.4, 0.4, 0.5, 0.5, 0.5],
        },
        index=index,
    )


def test_v3_engine_returns_reconciled_portfolio_ledger():
    prices = _asset_prices()
    result = PortfolioEngineV3(
        PortfolioEngineConfig(
            market="United States",
            initial_capital=100000,
            fill="next_open",
            fee_rate=0.001,
            cash_rate=0.03,
        )
    ).evaluate(prices, _targets(prices))

    daily = result["daily"]
    reconciliation = result["reconciliation"]
    assert daily.index.equals(next(iter(prices.values())).index)
    assert reconciliation["initial_capital"] == pytest.approx(100000)
    assert reconciliation["final_equity"] == pytest.approx(daily["equity"].iloc[-1])
    assert reconciliation["gross_exposure_last"] == pytest.approx(
        daily["gross_exposure"].iloc[-1]
    )
    assert reconciliation["turnover_total"] == pytest.approx(daily["turnover"].sum())
    assert reconciliation["transaction_cost_total"] == pytest.approx(
        daily["transaction_cost"].sum()
    )
    assert result["report"]["schema_version"] == "3"
    assert result["report"]["engine"] == "PortfolioEngineV3"
    assert result["tail_risk"]["method"] == "historical"


def test_v3_engine_rejects_partial_or_invalid_target_rows():
    prices = _asset_prices()
    index = next(iter(prices.values())).index
    for targets in (
        pd.DataFrame({"A": [0.5] * 6}, index=index),
        pd.DataFrame({"A": [0.5] * 6, "B": [0.6] * 6}, index=index),
        pd.DataFrame(
            {"A": [0.5, np.nan, 0.5, 0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]},
            index=index,
        ),
    ):
        with pytest.raises(ValueError):
            PortfolioEngineV3().evaluate(prices, targets)


def test_historical_tail_risk_definitions_are_explicit():
    risk = historical_tail_risk(pd.Series([-0.03, -0.01, 0.01, 0.02]), 0.95)
    assert risk["method"] == "historical"
    assert risk["confidence"] == pytest.approx(0.95)
    assert risk["horizon"] == "one portfolio observation"
    assert risk["var"] == pytest.approx(-0.027)
    assert risk["cvar"] == pytest.approx(-0.03)
