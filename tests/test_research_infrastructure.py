import numpy as np
import pandas as pd
import pytest

from data.benchmarks import (
    BenchmarkDataset,
    BenchmarkRegistry,
    align_benchmark_returns,
)
from data.evaluation import BenchmarkDefinition
from data.universe import ConstituentRecord, PointInTimeUniverse


def _universe(status="verified"):
    return PointInTimeUniverse(
        "sample",
        (
            ConstituentRecord("aaa", "nyse", "2024-01-01", "2024-01-03", "active"),
            ConstituentRecord("bbb", "nasdaq", "2024-01-02", None, "suspended"),
        ),
        source="licensed test fixture",
        coverage={"start": "2024-01-01", "end": "2024-12-31", "market": "US"},
        verification_status=status,
        provenance={"provider": "fixture", "license": "test-only"},
        dataset_id="sample-1",
    )


def _benchmark_definition(
    key="sp500_total_return",
    return_type="total_return_index",
    market="United States",
    currency="USD",
):
    return BenchmarkDefinition(
        key=key,
        name="Fixture S&P total return",
        market=market,
        currency=currency,
        symbol=None,
        return_type=return_type,
        source_status="user-supplied fixture",
    )


def test_constituent_dates_statuses_and_snapshot_are_point_in_time():
    universe = _universe()

    assert universe.tickers_at("2024-01-01") == ("AAA",)
    assert universe.tickers_at("2024-01-02") == ("AAA", "BBB")
    assert universe.eligible_tickers_at("2024-01-02") == ("AAA",)
    assert universe.tickers_at("2024-01-04") == ("BBB",)

    snapshot = universe.snapshot_at("2024-01-02")
    assert snapshot.eligible_tickers == ("AAA",)
    assert snapshot.excluded_by_status == {"suspended": ["BBB"]}
    assert len(snapshot.fingerprint_sha256) == 64
    assert snapshot.to_dict()["verification_status"] == "verified"


def test_constituent_intervals_and_statuses_reject_invalid_values():
    with pytest.raises(ValueError, match="cannot precede"):
        ConstituentRecord("AAA", "NYSE", "2024-02-01", "2024-01-31")
    with pytest.raises(ValueError, match="valid date"):
        ConstituentRecord("AAA", "NYSE", "not-a-date")
    with pytest.raises(ValueError, match="status must be one"):
        ConstituentRecord("AAA", "NYSE", "2024-01-01", status="maybe")
    with pytest.raises(ValueError, match="verification_status"):
        PointInTimeUniverse("sample", [], "source", verification_status="trusted")


def test_universe_csv_json_round_trip_preserves_provenance_and_coverage(tmp_path):
    csv_path = tmp_path / "members.csv"
    csv_path.write_text(
        "ticker,exchange,start,end,status\n"
        "aaa,nyse,2024-01-01,2024-06-30,active\n"
        "bbb,nasdaq,2024-07-01,,delisted\n",
        encoding="utf-8",
    )
    universe = PointInTimeUniverse.from_csv(
        csv_path,
        name="Fixture index",
        source="authoritative membership export",
        verification_status="verified",
        coverage={"start": "2024-01-01", "end": "2024-12-31"},
        dataset_id="fixture-index-2024",
        retrieved_at="2025-01-03T10:00:00Z",
        provenance={"citation": "fixture source document"},
    )
    json_path = universe.write_json(tmp_path / "membership.json")
    restored = PointInTimeUniverse.from_json(json_path)

    assert restored.to_dict() == universe.to_dict()
    assert restored.tickers_at("2024-06-30") == ("AAA",)
    assert restored.tickers_at("2024-07-01") == ("BBB",)
    assert restored.verification_status == "verified"
    assert restored.provenance["citation"] == "fixture source document"


def test_universe_import_requires_columns_and_rejects_bad_rows(tmp_path):
    missing_columns = tmp_path / "bad.csv"
    missing_columns.write_text("ticker,start\nAAA,2024-01-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        PointInTimeUniverse.from_csv(
            missing_columns, name="bad", source="fixture"
        )

    bad_row = tmp_path / "bad_row.csv"
    bad_row.write_text(
        "ticker,exchange,start,end,status\nAAA,NYSE,2024-01-05,2024-01-01,active\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot precede"):
        PointInTimeUniverse.from_csv(
            bad_row, name="bad", source="fixture"
        )


def test_universe_diagnostics_report_overlaps_missing_tickers_and_coverage():
    universe = PointInTimeUniverse(
        "overlap",
        (
            ConstituentRecord("AAA", "NYSE", "2024-01-01", "2024-06-30"),
            ConstituentRecord("AAA", "NYSE", "2024-06-30", "2024-12-31"),
        ),
        "unverified fixture",
        coverage={"start": "2024-01-01"},
    )
    report = universe.diagnostics(expected_tickers=("AAA", "MISSING"))

    assert report["valid"] is False
    assert len(report["overlaps"]) == 1
    assert report["missing_tickers"] == ["MISSING"]
    assert any("coverage" in warning for warning in report["warnings"])
    assert any("unverified" in warning for warning in report["warnings"])


def test_universe_availability_reports_uncovered_asset_and_requested_dates():
    universe = _universe()
    report = universe.asset_availability("ccc", "2024-01-01", "2024-12-31")

    assert report["has_membership_record"] is False
    assert report["coverage_complete"] is True
    assert report["requested_period"] == {
        "start": "2024-01-01",
        "end": "2024-12-31",
    }
    assert "no sourced membership record" in report["warnings"][0]


def test_universe_target_weights_require_active_members_at_decision_date():
    universe = _universe()
    targets = pd.DataFrame(
        {"AAA": [1.0, 0.0], "BBB": [0.0, 1.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-04"]),
    )
    report = universe.validate_assets_at(targets, require_verified=True)
    assert report["valid"] is False
    assert report["violations"] == [
        {
            "date": "2024-01-04",
            "ticker": "BBB",
            "reason": "not an active member at the target decision date",
        }
    ]

    unverified = _universe(status="unverified")
    with pytest.raises(ValueError, match="requires a verified"):
        unverified.validate_assets_at(targets, require_verified=True)
    assert unverified.validate_assets_at(targets)["warnings"]


@pytest.mark.parametrize(
    "values, message",
    [
        ({"AAA": ["not numeric"]}, "numeric"),
        ({"AAA": [float("inf")]}, "finite"),
        ({"AAA": [-0.1]}, "nonnegative"),
    ],
)
def test_universe_target_validation_rejects_invalid_weights(values, message):
    targets = pd.DataFrame(values, index=pd.to_datetime(["2024-01-02"]))
    with pytest.raises(ValueError, match=message):
        _universe().validate_assets_at(targets)


def test_benchmark_dataset_validates_return_convention_and_compatibility():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    data = BenchmarkDataset(
        _benchmark_definition(),
        pd.Series([100.0, 102.0, 101.0], index=index),
        "index_levels",
        source="fixture file",
        verification_status="verified",
        provenance={"citation": "test fixture"},
    )
    assert data.observations.iloc[0] == pytest.approx(0.02)
    compatible = data.compatibility_report(
        market="United States",
        currency="USD",
        return_convention="total_return",
        require_verified=True,
    )
    assert compatible["compatible"] is True
    incompatible = data.compatibility_report(
        market="India",
        currency="INR",
        return_convention="price_return",
        require_verified=True,
    )
    assert incompatible["compatible"] is False
    assert len(incompatible["errors"]) == 3


def test_benchmark_csv_manifest_round_trip_is_reproducible(tmp_path):
    csv_path = tmp_path / "benchmark.csv"
    csv_path.write_text(
        "date,close\n2024-01-01,100\n2024-01-02,101\n2024-01-03,99\n",
        encoding="utf-8",
    )
    data = BenchmarkDataset.from_csv(
        csv_path,
        definition=_benchmark_definition(),
        data_kind="index_levels",
        source="licensed benchmark export",
        verification_status="verified",
        provenance={"vendor": "fixture", "dataset_version": "v1"},
        retrieved_at="2024-01-04T00:00:00Z",
        dataset_id="sp500-tr-fixture",
    )
    _, manifest_path = data.write(tmp_path / "registered")
    restored = BenchmarkDataset.from_manifest(manifest_path)

    assert restored.definition == data.definition
    pd.testing.assert_series_equal(restored.values, data.values)
    assert restored.fingerprint_sha256 == data.fingerprint_sha256
    assert restored.provenance == data.provenance


def test_benchmark_registry_requires_explicit_data_and_rejects_conflicts():
    definition = _benchmark_definition()
    registry = BenchmarkRegistry([definition])
    assert registry.list_definitions()[0]["has_data"] is False
    dataset = BenchmarkDataset(
        definition,
        pd.Series([100.0, 101.0], index=pd.date_range("2024-01-01", periods=2)),
        "index_levels",
        source="verified fixture",
        verification_status="verified",
    )
    registry.register_dataset(dataset)
    assert registry.dataset(definition.key) is dataset
    with pytest.raises(ValueError, match="already registered"):
        registry.register_dataset(dataset)

    conflicting = BenchmarkDataset(
        _benchmark_definition(market="India", currency="INR"),
        pd.Series([100.0, 101.0], index=pd.date_range("2024-01-01", periods=2)),
        "index_levels",
        source="fixture",
    )
    with pytest.raises(ValueError, match="conflicts"):
        registry.register_dataset(conflicting, replace=True)


def test_benchmark_import_rejects_missing_dates_duplicate_dates_and_invalid_values(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "date,close\n2024-01-01,100\n2024-01-01,101\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique"):
        BenchmarkDataset.from_csv(
            path,
            definition=_benchmark_definition(),
            data_kind="index_levels",
            source="fixture",
        )

    path.write_text("date,close\nnot-a-date,100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or missing dates"):
        BenchmarkDataset.from_csv(
            path,
            definition=_benchmark_definition(),
            data_kind="index_levels",
            source="fixture",
        )

    path.write_text("date,close\n2024-01-01,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be positive"):
        BenchmarkDataset.from_csv(
            path,
            definition=_benchmark_definition(),
            data_kind="index_levels",
            source="fixture",
        )


def test_return_series_dataset_rejects_incompatible_kind_and_extreme_values():
    definition = _benchmark_definition(return_type="price_return")
    index = pd.date_range("2024-01-01", periods=2)
    returns = BenchmarkDataset(
        definition,
        pd.Series([0.01, -1.0], index=index),
        "returns",
        source="explicit periodic returns",
    )
    assert returns.observations.iloc[-1] == -1.0
    with pytest.raises(ValueError, match="below -100%"):
        BenchmarkDataset(
            definition,
            pd.Series([0.01, -1.01], index=index),
            "returns",
            source="bad",
        )
    with pytest.raises(ValueError, match="requires a benchmark return_type"):
        BenchmarkDataset(
            _benchmark_definition(return_type="total_return_index"),
            pd.Series([0.01, 0.02], index=index),
            "returns",
            source="incompatible",
        )


def _returns(dates, values, name):
    return pd.Series(values, index=pd.to_datetime(dates), name=name, dtype=float)


def test_benchmark_alignment_strict_requires_every_portfolio_observation():
    portfolio = _returns(["2024-01-01", "2024-01-02", "2024-01-03"], [0.01, 0.02, -0.01], "p")
    benchmark = _returns(["2024-01-01", "2024-01-03"], [0.005, -0.005], "b")

    with pytest.raises(ValueError, match="strict benchmark alignment.*missing 1"):
        align_benchmark_returns(portfolio, benchmark)


def test_benchmark_alignment_intersection_reports_exclusions_and_coverage():
    portfolio = _returns(
        ["2024-01-01", "2024-01-02", "2024-01-03"],
        [0.01, 0.02, -0.01],
        "portfolio",
    )
    benchmark = _returns(
        ["2023-12-31", "2024-01-01", "2024-01-03", "2024-01-04"],
        [0.0, 0.005, -0.005, 0.01],
        "benchmark",
    )
    aligned = align_benchmark_returns(portfolio, benchmark, mode="intersection")

    assert aligned.portfolio_returns.index.equals(
        pd.to_datetime(["2024-01-01", "2024-01-03"])
    )
    assert aligned.report["portfolio_observation_count"] == 3
    assert aligned.report["benchmark_observation_count"] == 4
    assert aligned.report["matched_date_count"] == 2
    assert aligned.report["excluded_portfolio_dates"] == ["2024-01-02T00:00:00"]
    assert aligned.report["excluded_benchmark_dates"] == [
        "2023-12-31T00:00:00",
        "2024-01-04T00:00:00",
    ]
    assert aligned.report["portfolio_coverage_pct"] == pytest.approx(200 / 3)
    assert aligned.report["benchmark_coverage_pct"] == pytest.approx(50.0)
    assert aligned.report["covers_full_portfolio_period"] is False
    assert aligned.report["alignment_mode"] == "intersection"


def test_benchmark_alignment_rejects_empty_intersection_and_missing_values():
    portfolio = _returns(["2024-01-01"], [0.01], "portfolio")
    benchmark = _returns(["2024-01-02"], [0.02], "benchmark")
    with pytest.raises(ValueError, match="no common observation dates"):
        align_benchmark_returns(portfolio, benchmark, mode="intersection")

    incomplete = _returns(["2024-01-01", "2024-01-02"], [0.01, np.nan], "benchmark")
    with pytest.raises(ValueError, match="missing observations"):
        align_benchmark_returns(
            _returns(["2024-01-01", "2024-01-02"], [0.01, 0.02], "portfolio"),
            incomplete,
            mode="intersection",
        )


def test_benchmark_alignment_rejects_unknown_mode_and_timezone_mismatch():
    portfolio = _returns(["2024-01-01"], [0.01], "portfolio")
    benchmark = _returns(["2024-01-01"], [0.02], "benchmark")
    with pytest.raises(ValueError, match="mode must be"):
        align_benchmark_returns(portfolio, benchmark, mode="fill")

    aware = pd.Series(
        [0.02],
        index=pd.DatetimeIndex(["2024-01-01"], tz="UTC"),
        name="benchmark",
    )
    with pytest.raises(ValueError, match="matching time zones"):
        align_benchmark_returns(portfolio, aware)
