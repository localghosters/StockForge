"""CLI for point-in-time universes, benchmark manifests, report migrations and validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from data.benchmarks import BenchmarkDataset, align_benchmark_returns
from data.universe import PointInTimeUniverse
from reporting.migrations import migrate_report
from reporting.serialization import export_report
from research.historical_validation import (
    HistoricalValidationConfig,
    run_historical_validation,
)
from research.validation_store import HistoricalValidationStore


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON input {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON input must contain an object")
    return payload


def _load_dates_csv(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    try:
        frame = pd.read_csv(source)
    except (OSError, pd.errors.ParserError) as exc:
        raise ValueError(f"cannot read CSV {source}: {exc}") from exc
    if "date" not in frame.columns:
        raise ValueError(f"{source}: CSV requires a 'date' column")
    dates = pd.to_datetime(frame.pop("date"), errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{source}: CSV contains invalid or missing dates")
    frame.index = pd.DatetimeIndex(dates, name="date")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{source}: dates must be unique and sorted")
    return frame


def _load_return_series(path: str | Path) -> pd.Series:
    frame = _load_dates_csv(path)
    if "return" not in frame.columns:
        raise ValueError(f"{path}: returns CSV requires a 'return' column")
    return pd.to_numeric(frame["return"], errors="coerce").rename("portfolio")


def _resolve_path(root: Path, raw: str | None) -> Path | None:
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _universe_from_args(args) -> PointInTimeUniverse:
    if args.json:
        return PointInTimeUniverse.from_json(args.json)
    if not args.csv:
        raise ValueError("supply --json or --csv")
    if not args.name or not args.source:
        raise ValueError("CSV import requires --name and --source")
    coverage = {
        "start": args.coverage_start,
        "end": args.coverage_end,
    }
    return PointInTimeUniverse.from_csv(
        args.csv,
        name=args.name,
        source=args.source,
        verification_status=args.verification_status,
        coverage=coverage,
        dataset_id=args.dataset_id,
    )


def _cmd_universe(args) -> dict[str, Any]:
    universe = _universe_from_args(args)
    report = universe.diagnostics(args.expected_ticker or ())
    output: dict[str, Any] = {
        "universe": universe.to_dict(),
        "diagnostics": report,
        "fingerprint_sha256": universe.fingerprint_sha256,
    }
    if args.asof:
        output["snapshot"] = universe.snapshot_at(args.asof).to_dict()
    return output


def _cmd_benchmark(args) -> dict[str, Any]:
    dataset = BenchmarkDataset.from_manifest(args.manifest)
    output: dict[str, Any] = {
        "manifest": dataset.to_manifest(),
        "fingerprint_sha256": dataset.fingerprint_sha256,
        "observation_count": int(len(dataset.observations)),
        "first_observation": dataset.observations.index[0].isoformat(),
        "last_observation": dataset.observations.index[-1].isoformat(),
    }
    if args.market or args.currency:
        if not args.market or not args.currency:
            raise ValueError("compatibility check requires both --market and --currency")
        output["compatibility"] = dataset.compatibility_report(
            market=args.market,
            currency=args.currency,
            return_convention=args.return_convention,
            require_verified=args.require_verified,
        )
    if args.portfolio_returns:
        portfolio = _load_return_series(args.portfolio_returns)
        aligned = align_benchmark_returns(
            portfolio,
            dataset.observations,
            mode=args.alignment,
        )
        output["alignment"] = dict(aligned.report)
    return output


def _cmd_report(args) -> dict[str, Any]:
    legacy = _read_json(args.input)
    migrated = migrate_report(legacy)
    result: dict[str, Any] = {
        "report": migrated.report,
        "diagnostics": dict(migrated.diagnostics),
    }
    if args.command == "migrate":
        if not args.output:
            raise ValueError("report migrate requires --output")
        output_path = export_report(migrated.report, args.output, format="json")
        result["output_path"] = str(output_path)
    return result


def _load_historical_inputs(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    payload = _read_json(config_path)
    required = {"validation", "prices", "target_weights"}
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"historical config missing fields: {', '.join(sorted(missing))}"
        )
    return payload, config_path.parent


def _cmd_historical(args) -> dict[str, Any]:
    payload, root = _load_historical_inputs(args.config)
    validation_config = HistoricalValidationConfig.from_dict(payload["validation"])
    prices_config = payload["prices"]
    if not isinstance(prices_config, dict) or not prices_config:
        raise ValueError("historical config prices must map asset names to CSV paths")
    prices = {
        str(asset): _load_dates_csv(_resolve_path(root, filename))
        for asset, filename in prices_config.items()
    }
    targets = _load_dates_csv(_resolve_path(root, payload["target_weights"]))
    benchmark_path = _resolve_path(root, payload.get("benchmark_manifest"))
    benchmark = (
        None if benchmark_path is None
        else BenchmarkDataset.from_manifest(benchmark_path)
    )
    universe_path = _resolve_path(root, payload.get("universe_json"))
    universe = (
        None if universe_path is None
        else PointInTimeUniverse.from_json(universe_path)
    )
    regime_path = _resolve_path(root, payload.get("regime_labels_csv"))
    regime_labels = None
    if regime_path is not None:
        frame = _load_dates_csv(regime_path)
        if "regime" not in frame.columns:
            raise ValueError("regime labels CSV requires a 'regime' column")
        regime_labels = frame["regime"]
    report = run_historical_validation(
        prices,
        targets,
        validation_config,
        benchmark=benchmark,
        universe=universe,
        regime_labels=regime_labels,
    )
    report_id = None
    if not args.no_save:
        store = HistoricalValidationStore(args.db)
        report_id = store.save(report)
    if args.output:
        export_report(report, args.output, format="json")
    return {
        "report_id": report["report_id"],
        "stored_report_id": report_id,
        "output_path": None if args.output is None else str(Path(args.output).resolve()),
        "report": report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockforge research-data",
        description="Validate historical universe, benchmark and report contracts.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    universe = commands.add_parser("universe", help="inspect and diagnose sourced membership")
    universe.add_argument("--json", help="existing universe JSON manifest")
    universe.add_argument("--csv", help="membership CSV with ticker, exchange, start, end, status")
    universe.add_argument("--name")
    universe.add_argument("--source")
    universe.add_argument(
        "--verification-status",
        choices=("verified", "unverified", "incomplete"),
        default="unverified",
    )
    universe.add_argument("--coverage-start")
    universe.add_argument("--coverage-end")
    universe.add_argument("--dataset-id")
    universe.add_argument("--expected-ticker", action="append")
    universe.add_argument("--asof", help="also emit a point-in-time snapshot")

    benchmark = commands.add_parser("benchmark", help="validate a benchmark data manifest")
    benchmark.add_argument("--manifest", required=True)
    benchmark.add_argument("--market")
    benchmark.add_argument("--currency")
    benchmark.add_argument("--return-convention", choices=("price_return", "total_return"))
    benchmark.add_argument("--require-verified", action="store_true")
    benchmark.add_argument("--portfolio-returns", help="CSV with date and return columns")
    benchmark.add_argument("--alignment", choices=("strict", "intersection"), default="strict")

    report = commands.add_parser("report", help="validate or migrate a report JSON file")
    report_commands = report.add_subparsers(dest="report_command", required=True)
    for action in ("validate", "migrate"):
        sub = report_commands.add_parser(action)
        sub.add_argument("input")
        sub.add_argument("--output")

    historical = commands.add_parser(
        "historical",
        help="run cost/slippage scenarios and one predeclared final holdout case",
    )
    historical.add_argument("--config", required=True)
    historical.add_argument("--output")
    historical.add_argument("--db")
    historical.add_argument("--no-save", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "universe":
            result = _cmd_universe(args)
        elif args.command == "benchmark":
            result = _cmd_benchmark(args)
        elif args.command == "report":
            args.command = args.report_command
            result = _cmd_report(args)
        else:
            result = _cmd_historical(args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"research-data: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
