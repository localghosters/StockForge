import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.costs import CostComponent, MarketCostSchedule
from data.benchmarks import BenchmarkDataset
from data.evaluation import BenchmarkDefinition
from data.universe import ConstituentRecord, PointInTimeUniverse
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
    assert reconciliation["cash_balance_last"] + reconciliation["positions_value_last"] == pytest.approx(
        reconciliation["final_equity"]
    )
    assert sum(reconciliation["position_market_values_last"].values()) == pytest.approx(
        reconciliation["positions_value_last"]
    )
    assert reconciliation["turnover_total"] == pytest.approx(daily["turnover"].sum())
    assert reconciliation["transaction_cost_total"] == pytest.approx(
        daily["transaction_cost"].sum()
    )
    assert np.allclose(
        daily["transaction_cost"],
        daily["execution_audit"].map(
            lambda records: sum(record["execution_cost"] for record in records)
        ),
    )
    assert result["report"]["schema_version"] == "3"
    assert result["report"]["engine"] == "PortfolioEngineV3"
    assert result["tail_risk"]["method"] == "historical"
    assert result["portfolio_risk"]["observations"] == len(daily) - 1
    assert result["parametric_tail_risk"]["method"] == "normal_parametric"
    assert result["rolling_risk"].index.equals(result["daily"].index[1:])
    json.dumps(result["report"], allow_nan=False)


def test_v3_engine_validates_point_in_time_membership_and_unifies_report():
    prices = _asset_prices()
    targets = _targets(prices)
    index = targets.index
    universe = PointInTimeUniverse(
        "historical fixture",
        (
            ConstituentRecord("A", "NYSE", index[0], index[2], "active"),
            ConstituentRecord("A", "NYSE", index[3], None, "active"),
            ConstituentRecord("B", "NASDAQ", index[0], index[2], "active"),
            ConstituentRecord("B", "NASDAQ", index[3], None, "suspended"),
        ),
        source="deterministic test records",
        verification_status="verified",
        coverage={"start": index[0], "end": index[-1]},
    )
    with pytest.raises(ValueError, match="violates point-in-time universe"):
        PortfolioEngineV3().evaluate(prices, targets, universe=universe)

    valid_targets = targets.copy()
    valid_targets.loc[index[3]:, "B"] = 0.0
    valid_result = PortfolioEngineV3().evaluate(
        prices,
        valid_targets,
        universe=universe,
    )
    assert valid_result["report"]["universe"]["valid"] is True
    assert valid_result["unified_report"]["schema_version"] == 1
    assert valid_result["unified_report"]["source_payload"] == valid_result["report"]

    unverified = PointInTimeUniverse(
        "unverified",
        (ConstituentRecord("A", "NYSE", index[0]),),
        source="incomplete sample",
    )
    with pytest.raises(ValueError, match="requires a verified"):
        PortfolioEngineV3().evaluate(
            prices,
            valid_targets,
            universe=unverified,
        )


def test_v3_universe_validation_is_limited_to_decisions_affecting_evaluation_window():
    prices = _asset_prices()
    targets = _targets(prices)
    index = targets.index
    targets.loc[index[4]:, "B"] = 0.5
    targets.loc[index[4]:, "A"] = 0.0
    universe = PointInTimeUniverse(
        "windowed history",
        (
            ConstituentRecord("A", "NYSE", index[0]),
            ConstituentRecord("B", "NASDAQ", index[0], index[3], "active"),
            ConstituentRecord("B", "NASDAQ", index[4], None, "suspended"),
        ),
        source="synthetic test history",
        verification_status="verified",
    )

    result = PortfolioEngineV3().evaluate(
        prices,
        targets,
        universe=universe,
        start=index[2],
        end=index[4],
    )

    assert result["report"]["universe"]["valid"] is True
    assert result["report"]["universe"]["checked_decision_dates"] == 3


def test_v3_engine_uses_registered_benchmark_returns_with_explicit_alignment():
    prices = _asset_prices()
    targets = _targets(prices)
    index = targets.index
    definition = BenchmarkDefinition(
        "test_total_return",
        "Test total-return series",
        "United States",
        "USD",
        None,
        "total_return_index",
        "user-supplied test data",
    )
    benchmark = BenchmarkDataset(
        definition,
        pd.Series(
            [100.0, 101.0, 100.0, 102.0, 103.0],
            index=index[[0, 1, 3, 4, 5]],
        ),
        "index_levels",
        source="deterministic fixture",
        verification_status="verified",
    )
    engine = PortfolioEngineV3()
    with pytest.raises(ValueError, match="strict benchmark alignment"):
        engine.evaluate(prices, targets, benchmark_data=benchmark)

    result = engine.evaluate(
        prices,
        targets,
        benchmark_data=benchmark,
        benchmark_alignment="intersection",
    )
    alignment = result["benchmark_report"]["alignment"]
    assert alignment["alignment_mode"] == "intersection"
    assert alignment["portfolio_observation_count"] == len(index) - 1
    assert alignment["matched_date_count"] < alignment["portfolio_observation_count"]
    assert result["portfolio_risk"]["benchmark_observations"] == alignment["matched_date_count"]
    assert result["report"]["benchmark_data"]["return_type"] == "total_return_index"
    assert result["unified_report"]["report_schema"] == "stockforge.research-report"


def test_v3_next_open_execution_is_lagged_and_audit_dates_reconcile():
    prices = _asset_prices()
    targets = _targets(prices)
    result = PortfolioEngineV3().evaluate(prices, targets)
    index = targets.index

    assert result["daily"].loc[index[1], "execution_audit"] == []
    records = result["daily"].loc[index[2], "execution_audit"]
    assert records
    assert all(record["signal_timestamp"] == index[1] for record in records)
    assert all(record["order_creation_timestamp"] == index[2] for record in records)


def test_v3_first_close_decision_executes_at_next_matched_open():
    prices = _asset_prices()
    targets = pd.DataFrame(
        {"A": [0.5] * 6, "B": [0.5] * 6},
        index=next(iter(prices.values())).index,
    )
    result = PortfolioEngineV3().evaluate(prices, targets)
    index = targets.index

    assert result["daily"].loc[index[0], "execution_audit"] == []
    records = result["daily"].loc[index[1], "execution_audit"]
    assert records
    assert all(record["signal_timestamp"] == index[0] for record in records)


def test_v3_close_decision_executes_at_next_matched_close():
    index = pd.bdate_range("2024-01-02", periods=3)
    prices = {
        "AAPL": pd.DataFrame(
            {
                "open": [100.0, 110.0, 121.0],
                "high": [101.0, 111.0, 122.0],
                "low": [99.0, 109.0, 120.0],
                "close": [100.0, 110.0, 121.0],
            },
            index=index,
        )
    }
    targets = pd.DataFrame({"AAPL": [1.0, 1.0, 1.0]}, index=index)
    result = PortfolioEngineV3(
        PortfolioEngineConfig(fill="close")
    ).evaluate(prices, targets)

    assert result["daily"]["portfolio_return"].tolist() == pytest.approx(
        [0.0, 0.0, 0.1]
    )
    fill_records = result["daily"].loc[index[1], "execution_audit"]
    assert all(record["signal_timestamp"] == index[0] for record in fill_records)
    assert result["report"]["target_timing"]["execution"] == "next available close"


def test_v3_fee_and_price_marking_reconcile_net_and_gross_equity():
    index = pd.bdate_range("2024-01-02", periods=3)
    closes = [100.0, 110.0, 121.0]
    prices = {
        "AAPL": pd.DataFrame(
            {
                "open": closes,
                "high": np.array(closes) * 1.01,
                "low": np.array(closes) * 0.99,
                "close": closes,
                "volume": [10000.0] * 3,
            },
            index=index,
        )
    }
    targets = pd.DataFrame({"AAPL": [1.0, 1.0, 1.0]}, index=index)
    result = PortfolioEngineV3(
        PortfolioEngineConfig(initial_capital=100000.0, fee_rate=0.01)
    ).evaluate(prices, targets)
    daily = result["daily"]
    first_fill_cost = daily["transaction_cost"].iloc[1]

    assert first_fill_cost > 0
    assert daily["equity"].iloc[1] == pytest.approx(100000.0 - first_fill_cost)
    assert daily["equity"].iloc[-1] == pytest.approx(
        (100000.0 - first_fill_cost) * 1.1
    )
    assert daily["gross_equity"].iloc[1] == pytest.approx(100000.0)
    assert daily["gross_equity"].iloc[-1] == pytest.approx(110000.0)
    assert result["report"]["metrics"]["net_total_return"] == pytest.approx(
        daily["equity"].iloc[-1] / 100000.0 - 1
    )
    assert result["report"]["metrics"]["gross_total_return"] == pytest.approx(0.10)


def test_v3_supports_minimum_period_and_all_cash_portfolio():
    prices = _asset_prices()
    prices = {asset: frame.iloc[:2] for asset, frame in prices.items()}
    targets = pd.DataFrame(
        {"A": [0.0, 0.0], "B": [0.0, 0.0]},
        index=next(iter(prices.values())).index,
    )

    result = PortfolioEngineV3().evaluate(prices, targets)

    assert result["reconciliation"]["positions_value_last"] == pytest.approx(0.0)
    assert result["reconciliation"]["cash_balance_last"] == pytest.approx(
        result["reconciliation"]["final_equity"]
    )
    assert result["portfolio_risk"]["risk_attribution"]["available"] is False
    assert result["portfolio_risk"]["observations"] == 1
    assert result["portfolio_risk"]["max_drawdown"] == pytest.approx(0.0)


def test_v3_rejects_misaligned_price_dates_and_unsorted_targets():
    prices = _asset_prices()
    missing_date = prices["B"].index[2]
    prices["B"] = prices["B"].drop(index=missing_date)
    result = PortfolioEngineV3().evaluate(prices, _targets(_asset_prices()))
    assert missing_date not in result["daily"].index

    prices = _asset_prices()
    targets = _targets(prices).iloc[::-1]
    with pytest.raises(ValueError, match="target weight dates"):
        PortfolioEngineV3().evaluate(prices, targets)

    prices = _asset_prices()
    targets = _targets(prices)
    targets.index = targets.index.tz_localize("UTC")
    with pytest.raises(ValueError, match="matching time zones"):
        PortfolioEngineV3().evaluate(prices, targets)


def test_v3_risk_report_includes_aligned_benchmark_relative_metrics():
    prices = _asset_prices()
    result = PortfolioEngineV3().evaluate(
        prices,
        _targets(prices),
        benchmark_prices=prices["A"],
        benchmark_name="A",
    )
    assert result["portfolio_risk"]["benchmark_observations"] == len(
        result["daily"]
    ) - 1
    assert "benchmark_beta" in result["report"]["portfolio_risk"]


def test_v3_evaluation_id_includes_risk_configuration():
    prices = _asset_prices()
    targets = _targets(prices)
    first = PortfolioEngineV3(PortfolioEngineConfig(var_confidence=0.90)).evaluate(
        prices, targets
    )
    second = PortfolioEngineV3(PortfolioEngineConfig(var_confidence=0.99)).evaluate(
        prices, targets
    )

    assert first["report"]["evaluation_id"] != second["report"]["evaluation_id"]


def test_v3_next_open_shifts_close_decisions_and_records_costs():
    prices = _asset_prices()
    targets = _targets(prices)
    schedule = MarketCostSchedule(
        market="United States",
        currency="USD",
        source="deterministic test costs",
        components=(CostComponent("commission", "brokerage", 0.001),),
    )
    result = PortfolioEngineV3().evaluate(prices, targets, costs=schedule)
    index = targets.index

    assert result["daily"].loc[index[1], "execution_audit"] == []
    records = result["daily"].loc[index[2], "execution_audit"]
    assert records
    assert all(record["signal_timestamp"] == index[1] for record in records)
    assert all(record["order_creation_timestamp"] == index[2] for record in records)
    assert result["report"]["target_timing"]["execution"] == "next available open"
    assert result["report"]["target_timing"]["decision_target_fingerprint"]


def test_public_v3_exports_do_not_break_backtesting_first_import_order():
    repo_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import backtesting.engine; from portfolio import PortfolioEngineV3; "
            "assert PortfolioEngineV3.__name__ == 'PortfolioEngineV3'",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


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

    prices = _asset_prices()
    targets = _targets(prices)
    targets.iloc[1] = [-5e-11, 1 + 5e-11]
    result = PortfolioEngineV3().evaluate(prices, targets)
    assert result["daily"]["gross_exposure"].max() <= 1 + 1e-10
    assert result["weights"][["A", "B"]].min().min() >= 0
    assert result["weights"]["cash"].min() >= -1e-10


def test_historical_tail_risk_definitions_are_explicit():
    risk = historical_tail_risk(pd.Series([-0.03, -0.01, 0.01, 0.02]), 0.95)
    assert risk["method"] == "historical"
    assert risk["confidence"] == pytest.approx(0.95)
    assert risk["horizon"] == "one portfolio observation"
    assert risk["observations"] == 4
    assert risk["var"] == pytest.approx(0.03)
    assert risk["cvar"] == pytest.approx(0.03)
    assert risk["sign_convention"].startswith("positive values denote losses")


def test_historical_tail_risk_fractional_tail_mass_and_edge_cases():
    fractional = historical_tail_risk(pd.Series([-0.10, 0.0, 0.0, 0.10]), 0.875)
    assert fractional["var"] == pytest.approx(0.10)
    assert fractional["cvar"] == pytest.approx(0.10)

    all_gains = historical_tail_risk(pd.Series([0.01, 0.02, 0.03]), 0.80)
    assert all_gains["var"] == pytest.approx(-0.01)
    assert all_gains["cvar"] == pytest.approx(-0.01)

    extreme = historical_tail_risk(pd.Series([-1.0, 1e308]), 0.95)
    assert extreme["var"] == pytest.approx(1.0)
    assert extreme["cvar"] == pytest.approx(1.0)

    for confidence in (0.5, 1.0, np.nan, np.inf, "bad"):
        with pytest.raises(ValueError, match="confidence"):
            historical_tail_risk(pd.Series([0.0, -0.1]), confidence)
    with pytest.raises(ValueError, match="below -100%"):
        historical_tail_risk(pd.Series([-1.01, 0.0]))
    with pytest.raises(ValueError, match="at least one"):
        historical_tail_risk(pd.Series([np.nan]))
    with pytest.raises(ValueError, match="finite"):
        historical_tail_risk(pd.Series([0.0, np.inf]))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fee_rate": -0.1}, "fee_rate"),
        ({"fee_rate": np.inf}, "fee_rate"),
        ({"periods_per_year": 0}, "periods_per_year"),
        ({"periods_per_year": 2.5}, "periods_per_year"),
        ({"var_confidence": 1.0}, "var_confidence"),
    ],
)
def test_v3_config_rejects_invalid_portfolio_assumptions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PortfolioEngineConfig(**kwargs)


def test_v3_config_rejects_boolean_and_string_numeric_settings():
    for kwargs in ({"fee_rate": True}, {"initial_capital": "1000"}):
        with pytest.raises(ValueError, match="numeric"):
            PortfolioEngineConfig(**kwargs)
