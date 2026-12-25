import json

import numpy as np
import pandas as pd

from data.benchmarks import BenchmarkDataset
from data.evaluation import BenchmarkDefinition
from research.historical_validation import (
    HistoricalValidationConfig,
    ValidationScenario,
)
from research.infrastructure_cli import main
from research.validation_store import HistoricalValidationStore
from optimisation.chronology import ChronologySettings


def _definition():
    return BenchmarkDefinition(
        "cli_fixture",
        "CLI fixture",
        "United States",
        "USD",
        None,
        "total_return_index",
        "test fixture",
    )


def test_universe_cli_reads_csv_and_emits_snapshot_and_diagnostics(tmp_path, capsys):
    memberships = tmp_path / "members.csv"
    memberships.write_text(
        "ticker,exchange,start,end,status\n"
        "AAA,NYSE,2024-01-01,,active\n",
        encoding="utf-8",
    )
    result = main([
        "universe",
        "--csv", str(memberships),
        "--name", "fixture",
        "--source", "user-supplied fixture",
        "--verification-status", "verified",
        "--coverage-start", "2024-01-01",
        "--coverage-end", "2024-12-31",
        "--expected-ticker", "AAA",
        "--asof", "2024-06-01",
    ])
    payload = json.loads(capsys.readouterr().out)

    assert result == 0
    assert payload["diagnostics"]["valid"] is True
    assert payload["snapshot"]["eligible_tickers"] == ["AAA"]
    assert payload["universe"]["verification_status"] == "verified"


def test_benchmark_cli_validates_manifest_and_explicit_intersection(tmp_path, capsys):
    index = pd.date_range("2024-01-01", periods=4)
    dataset = BenchmarkDataset(
        _definition(),
        pd.Series([100.0, 101.0, 103.0, 102.0], index=index),
        "index_levels",
        "user fixture file",
        "verified",
    )
    _, manifest = dataset.write(tmp_path / "benchmarks")
    portfolio_path = tmp_path / "returns.csv"
    pd.Series([0.01, 0.02], index=index[[1, 2]], name="return").rename_axis(
        "date"
    ).to_frame().to_csv(portfolio_path)
    result = main([
        "benchmark",
        "--manifest", str(manifest),
        "--market", "United States",
        "--currency", "USD",
        "--require-verified",
        "--portfolio-returns", str(portfolio_path),
        "--alignment", "intersection",
    ])
    captured = capsys.readouterr()
    assert result == 0, captured.err
    payload = json.loads(captured.out)

    assert payload["compatibility"]["compatible"] is True
    assert payload["alignment"]["alignment_mode"] == "intersection"
    assert payload["alignment"]["portfolio_observation_count"] == 2
    assert payload["alignment"]["benchmark_observation_count"] == 3


def test_report_cli_validates_legacy_input_and_writes_migrated_json(tmp_path, capsys):
    report_path = tmp_path / "legacy.json"
    report_path.write_text(json.dumps({
        "schema_version": "1",
        "report_type": "StockForge Comprehensive Forecasting Evaluation",
        "dataset": {"fingerprint_sha256": "fixture"},
        "configuration": {"seed": 7},
        "results": {},
        "extra": {"must": "survive"},
    }), encoding="utf-8")
    output = tmp_path / "migrated.json"
    result = main([
        "report", "migrate", str(report_path), "--output", str(output)
    ])
    payload = json.loads(capsys.readouterr().out)
    migrated = json.loads(output.read_text(encoding="utf-8"))

    assert result == 0
    assert payload["diagnostics"]["source_family"] == "forecast_evaluation"
    assert migrated["source_payload"]["extra"] == {"must": "survive"}
    assert migrated["report_schema"] == "stockforge.research-report"


def test_historical_cli_runs_persists_and_exports_configured_validation(tmp_path, capsys):
    index = pd.bdate_range("2022-01-03", periods=72)
    close = 100 * np.cumprod(1 + 0.0002 + np.sin(np.arange(len(index)) / 5) * 0.002)
    prices = pd.DataFrame(
        {
            "date": index,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 100000,
        }
    )
    prices.to_csv(tmp_path / "SPY.csv", index=False)
    pd.DataFrame({"date": index, "SPY": 0.6}).to_csv(
        tmp_path / "targets.csv", index=False
    )
    config = HistoricalValidationConfig(
        market="United States",
        chronology=ChronologySettings(
            test_start=index[-12].date().isoformat(),
            n_validation_folds=3,
            validation_size=10,
            embargo=2,
        ),
        scenarios=(
            ValidationScenario("base", "Base", commission_rate=0.001),
            ValidationScenario("high-cost", "High cost", commission_rate=0.004),
        ),
        holdout_scenario_id="base",
    )
    config_path = tmp_path / "study.json"
    config_path.write_text(json.dumps({
        "validation": config.to_dict(),
        "prices": {"SPY": "SPY.csv"},
        "target_weights": "targets.csv",
    }), encoding="utf-8")
    database = tmp_path / "validation.sqlite"
    output = tmp_path / "result.json"
    result = main([
        "historical",
        "--config", str(config_path),
        "--db", str(database),
        "--output", str(output),
    ])
    payload = json.loads(capsys.readouterr().out)
    stored = HistoricalValidationStore(database).get(payload["report_id"])

    assert result == 0
    assert payload["stored_report_id"] == payload["report_id"]
    assert len(stored["sections"]["validation_results"]) == 6
    assert json.loads(output.read_text(encoding="utf-8"))["report_id"] == payload["report_id"]


def test_report_cli_reports_unsupported_schema_with_nonzero_exit(tmp_path, capsys):
    report = tmp_path / "unknown.json"
    report.write_text('{"schema_version": "99"}', encoding="utf-8")
    status = main(["report", "validate", str(report)])

    assert status == 2
    assert "unsupported legacy report schema" in capsys.readouterr().err
