"""Command-line interface for research experiments and optimisation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import pandas as pd

import config
from database.db import create_tables, load_prices, save_prices
from optimisation.chronology import ChronologySettings
from optimisation.comparison import rank_experiments
from optimisation.engine import reproduce_experiment, run_experiment
from optimisation.evaluation import BacktestSettings, available_strategies
from optimisation.experiment import (
    ALGORITHMS,
    ExperimentConfig,
    ExperimentResult,
    make_experiment_id,
)
from optimisation.objectives import METRIC_NAMES, ObjectiveSpec
from optimisation.space import (
    SearchSpace,
    SearchSpaceError,
    constraints_from_dicts,
    search_space_from_dict,
)
from optimisation.store import ExperimentStore


def _json_argument(value: str, label: str) -> Any:
    text = value.strip()
    if text.startswith("@"):
        path = Path(text[1:])
        if not path.exists():
            raise ValueError(f"{label} file not found: {path}")
        text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc


def _parse_objectives(value: str) -> tuple[ObjectiveSpec, ...]:
    data = _json_argument(value, "objectives")
    if not isinstance(data, list) or not data:
        raise ValueError("objectives must be a non-empty JSON list")
    objectives = []
    for entry in data:
        if isinstance(entry, str):
            parts = entry.split(":")
            if len(parts) == 1:
                objectives.append(ObjectiveSpec(metric=parts[0]))
            elif len(parts) == 2:
                objectives.append(ObjectiveSpec(metric=parts[0], direction=parts[1]))
            else:
                raise ValueError(f"invalid objective string: {entry}")
        elif isinstance(entry, Mapping):
            objectives.append(ObjectiveSpec(
                metric=str(entry.get("metric")),
                direction=str(entry.get("direction", "max")),
                weight=float(entry.get("weight", 1.0)),
                minimum=entry.get("minimum"),
                maximum=entry.get("maximum"),
                name=entry.get("name"),
            ))
        else:
            raise ValueError("objective entries must be strings or mappings")
    return tuple(objectives)


def _parse_constraints(value: str | None) -> tuple:
    if not value:
        return ()
    data = _json_argument(value, "constraints")
    if not isinstance(data, list):
        raise ValueError("constraints must be a JSON list")
    definitions = []
    for entry in data:
        if not isinstance(entry, Mapping):
            raise ValueError("constraint entries must be mappings")
        definition = dict(entry.get("definition", entry))
        if "type" not in definition:
            raise ValueError("each constraint needs a type (less_than or greater_than)")
        definitions.append({
            "name": entry.get("name", f"{definition.get('left')}_{definition['type']}_{definition.get('right')}"),
            "definition": definition,
        })
    return constraints_from_dicts(definitions)


def _build_config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    if args.spec:
        spec_path = Path(args.spec)
        if not spec_path.exists():
            raise ValueError(f"spec file not found: {spec_path}")
        data = json.loads(spec_path.read_text())
        if not isinstance(data, Mapping):
            raise ValueError("spec file must contain a JSON object")
        data = dict(data)
        if args.experiment_id:
            data["experiment_id"] = args.experiment_id
        if args.name:
            data["name"] = args.name
        if args.algorithm:
            data["algorithm"] = args.algorithm
        if args.budget is not None:
            data["budget"] = args.budget
        if args.seed is not None:
            data["seed"] = args.seed
        if args.assets:
            data["assets"] = [item.strip().upper() for item in args.assets.split(",") if item.strip()]
        return ExperimentConfig.from_dict(data)

    missing = []
    if not args.strategy:
        missing.append("--strategy")
    if not args.space:
        missing.append("--space")
    if missing:
        raise ValueError("missing required options: " + ", ".join(missing))
    try:
        strategy = args.strategy
        if strategy not in available_strategies():
            raise ValueError(f"unknown strategy {strategy!r}")
        space_data = _json_argument(args.space, "search space")
        space = search_space_from_dict(space_data)
        if args.csv:
            asset = (args.asset or "ASSET").strip().upper()
        else:
            if not args.assets:
                raise ValueError("provide --assets or --csv")
            assets = tuple(item.strip().upper() for item in args.assets.split(",") if item.strip())
            asset = None
        assets = (asset,) if asset else tuple(item.strip().upper() for item in args.assets.split(",") if item.strip())
        objectives = _parse_objectives(args.objectives) if args.objectives else (ObjectiveSpec("sharpe"),)
        constraints = _parse_constraints(args.constraints)
        chronology = ChronologySettings(
            test_fraction=args.test_fraction,
            test_start=args.test_start,
            test_end=args.test_end,
            n_validation_folds=args.folds,
            validation_size=args.validation_size,
            embargo=args.embargo,
            expanding=not args.rolling,
            train_size=args.train_size,
            outer_test_size=args.outer_test_size,
            outer_step_size=args.outer_step_size,
        )
        backtest = BacktestSettings(
            initial_capital=args.capital,
            fee_rate=args.fee,
            borrow_rate=args.borrow,
            cash_rate=args.cash_rate,
            fill=args.fill,
            allow_short=bool(args.short),
        )
        metadata = _json_argument(args.metadata, "metadata") if args.metadata else {}
        return ExperimentConfig(
            experiment_id=args.experiment_id or make_experiment_id(),
            name=args.name or f"{args.strategy} optimisation",
            strategy=strategy,
            search_space=space,
            assets=assets,
            start=args.start,
            end=args.end,
            backtest=backtest,
            chronology=chronology,
            objectives=objectives,
            algorithm=args.algorithm or "grid",
            budget=args.budget if args.budget is not None else 20,
            seed=args.seed if args.seed is not None else 42,
            constraints=constraints,
            early_stop_patience=args.patience,
            robustness=not args.no_robustness,
            metadata=metadata,
        )
    except (SearchSpaceError, ValueError, TypeError) as exc:
        raise ValueError(f"invalid experiment configuration: {exc}") from exc


def load_prices_for_cli(
    assets: tuple[str, ...],
    start: str,
    end: str | None,
    csv_path: str | None = None,
    asset_name: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load prices from an offline CSV or from the existing cache/download pipeline."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise ValueError(f"CSV file not found: {path}")
        frame = pd.read_csv(path)
        if "date" in frame.columns:
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.set_index("date")
        else:
            frame.index = pd.to_datetime(frame.index)
        frame.columns = [str(column).strip().lower() for column in frame.columns]
        if "close" not in frame.columns:
            raise ValueError("CSV must contain a close column")
        frame = frame.sort_index()
        if len(assets) != 1:
            raise ValueError("CSV input supports exactly one asset; use --asset to name it")
        return {assets[0] if not asset_name else asset_name.strip().upper(): frame}

    create_tables()
    prices = {}
    for asset in assets:
        cached = load_prices(asset, start)
        if end is not None:
            cached = cached.loc[cached.index <= pd.Timestamp(end)]
        if cached.empty:
            from data.fetch import download_prices

            raw = download_prices(asset, start, end)
            if raw.empty:
                raise ValueError(f"no price history available for {asset}")
            save_prices(asset, raw)
            cached = load_prices(asset, start)
            if end is not None:
                cached = cached.loc[cached.index <= pd.Timestamp(end)]
        if cached.empty:
            raise ValueError(f"no price history available for {asset}")
        prices[asset] = cached
    return prices


def _print_metrics(label: str, metrics: Mapping[str, Any] | None) -> None:
    if not metrics:
        print(f"  {label}: not available")
        return
    print(f"  {label}:")
    for key in ("sharpe", "sortino", "calmar", "annual_return", "total_return",
                "max_drawdown", "volatility", "turnover", "transaction_cost",
                "exposure", "concentration", "robustness"):
        if key in metrics and metrics[key] is not None:
            value = float(metrics[key])
            if key in {"sharpe", "sortino", "calmar"}:
                print(f"    {key}: {value:.4f}")
            elif key in {"turnover"}:
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value:.2%}" if key not in {"transaction_cost"} else f"    {key}: {value:.6f}")


def _render_result(result: ExperimentResult) -> None:
    print(f"Experiment: {result.config.experiment_id}")
    print(f"Name: {result.config.name}")
    print(f"Status: {result.status}")
    print(f"Strategy: {result.config.strategy}; assets: {', '.join(result.config.assets)}")
    print(f"Algorithm: {result.config.algorithm}; seed: {result.config.seed}; budget: {result.config.budget}")
    print(f"Trials: {len(result.trials)}; rejected configurations: {len(result.rejected_configurations)}")
    if result.early_stop_reason:
        print(f"Early stop: {result.early_stop_reason}")
    if result.selected_params is not None:
        print(f"Selected parameters (chosen on research validation folds): {json.dumps(result.selected_params, sort_keys=True)}")
    _print_metrics("Validation metrics (used for selection)", result.validation_metrics)
    _print_metrics("Final test metrics (held out, not used for selection)", result.test_metrics)
    if result.nested_walk_forward:
        print("Nested walk-forward folds (research period only):")
        for fold in result.nested_walk_forward:
            test_sharpe = (fold.get("test_metrics") or {}).get("sharpe")
            print(f"  fold {fold['fold']}: validation {fold['validation']['start'][:10]}..{fold['validation']['end'][:10]}, "
                  f"test {fold['test']['start'][:10]}..{fold['test']['end'][:10]}, "
                  f"params {json.dumps(fold.get('selected_params'), sort_keys=True)}, "
                  f"test Sharpe {test_sharpe if test_sharpe is None else round(float(test_sharpe), 4)}")
    sensitivity = result.robustness.get("parameter_sensitivity") or {}
    if sensitivity.get("ranking"):
        print("Parameter sensitivity ranking (validation folds, max absolute delta of "
              f"{sensitivity.get('primary_metric')}):")
        for name in sensitivity["ranking"]:
            print(f"  {name}: {sensitivity['max_abs_delta'][name]:.6g}")
    cost_rows = result.robustness.get("cost_sensitivity") or []
    if isinstance(cost_rows, list) and cost_rows:
        print("Transaction-cost sensitivity (final test period):")
        for row in cost_rows:
            if row.get("status") == "completed":
                print(f"  fee x{row['multiplier']:.2f} ({row['fee_rate']:.4f}): Sharpe {row['sharpe']:.4f}, "
                      f"return {row['total_return']:.2%}, max drawdown {row['max_drawdown']:.2%}")
            else:
                print(f"  fee x{row['multiplier']:.2f}: failed ({row.get('reason')})")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    if result.errors:
        print("Errors:")
        for error in result.errors:
            print(f"  - {error}")
    print("Research output only; not financial advice. Historical out-of-sample results do not guarantee future returns.")


def render_experiment_markdown(record: Mapping[str, Any]) -> str:
    lines = [
        f"# StockForge Optimisation Experiment: {record.get('name', '')}",
        "",
        f"- Experiment ID: `{record.get('experiment_id')}`",
        f"- Status: {record.get('status')}",
        f"- Strategy: `{record.get('strategy')}`",
        f"- Assets: {', '.join(record.get('assets') or [])}",
        f"- Algorithm: {record.get('algorithm')}; seed: {record.get('seed')}",
        f"- Dataset fingerprint: `{record.get('dataset_fingerprint')}`",
        f"- Config hash: `{record.get('config_hash')}`",
        f"- Created: {record.get('created_at')}; finished: {record.get('finished_at')}",
        "",
        "## Selected parameters (selected on validation folds only)",
        f"```json\n{json.dumps(record.get('selected_params'), indent=2, sort_keys=True)}\n```",
        "",
        "## Validation metrics (used for selection)",
    ]
    for key, value in (record.get("validation_metrics") or {}).items():
        if isinstance(value, (int, float)):
            lines.append(f"- {key}: {float(value):.6g}")
    lines += ["", "## Final test metrics (held out, not used for selection)"]
    for key, value in (record.get("test_metrics") or {}).items():
        if isinstance(value, (int, float)):
            lines.append(f"- {key}: {float(value):.6g}")
    lines += ["", "## Out-of-sample degradation (descriptive)"]
    degradation = ((record.get("robustness") or {}).get("out_of_sample_degradation") or {}).get("metrics") or {}
    for key, item in degradation.items():
        lines.append(
            f"- {key}: validation {item['validation']:.6g} -> test {item['test']:.6g} "
            f"(delta {item['delta']:.6g})"
        )
    lines += ["", "## Warnings"]
    for warning in record.get("warnings") or []:
        lines.append(f"- {warning}")
    lines += ["", "## Errors"]
    for error in record.get("errors") or []:
        lines.append(f"- {error}")
    lines += [
        "",
        "## Limitations",
        "",
        "- Results are historical simulations, not forecasts or investment advice.",
        "- Parameter selection can overfit research data even with held-out testing.",
        "- Test-period metrics are one sample; bootstrap intervals describe sampling uncertainty only.",
        "",
    ]
    return "\n".join(lines)


def _cmd_create(args: argparse.Namespace, store: ExperimentStore) -> int:
    experiment = _build_config_from_args(args)
    result = ExperimentResult(config=experiment, status="created", config_hash=experiment.config_hash)
    store.save_experiment(result, include_trials=False)
    print(f"Created experiment {experiment.experiment_id} (status: created)")
    return 0


def _cmd_run(args: argparse.Namespace, store: ExperimentStore) -> int:
    experiment = _build_config_from_args(args)
    assets = experiment.assets
    prices = load_prices_for_cli(
        assets, experiment.start, experiment.end,
        csv_path=args.csv, asset_name=assets[0] if args.csv else None,
    )
    if args.csv and assets[0] not in prices:
        # CSV asset naming: keep the experiment's asset key.
        prices = {assets[0]: next(iter(prices.values()))}

    def show_progress(trial, done, total):
        value = "" if trial.score is None else f" score={trial.score:.6g}"
        print(f"  [{done}/{total}] trial {trial.index}: {trial.status}{value} "
              f"params={json.dumps(trial.params, sort_keys=True)}")
        if trial.error:
            print(f"    error: {trial.error}")

    try:
        result = run_experiment(experiment, prices, store=store, progress=show_progress)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Optimisation failed: {exc}")
        return 1
    _render_result(result)
    return 0 if result.status in {"completed", "completed_with_errors"} else 1


def _cmd_status(args: argparse.Namespace, store: ExperimentStore) -> int:
    record = store.load_experiment(args.experiment_id)
    completed = sum(1 for trial in record["trials"] if trial["status"] == "completed")
    failed = sum(1 for trial in record["trials"] if trial["status"] == "failed")
    infeasible = sum(1 for trial in record["trials"] if trial["status"] == "infeasible")
    print(f"Experiment: {record['experiment_id']}")
    print(f"Status: {record['status']}")
    print(f"Progress: {len(record['trials'])} trials recorded "
          f"({completed} completed, {infeasible} infeasible, {failed} failed) of budget {record['budget']}")
    print(f"Started: {record['created_at']}; finished: {record['finished_at']}")
    if record.get("early_stop_reason"):
        print(f"Early stop: {record['early_stop_reason']}")
    for error in record.get("errors") or []:
        print(f"Error: {error}")
    for warning in record.get("warnings") or []:
        print(f"Warning: {warning}")
    return 0


def _cmd_show(args: argparse.Namespace, store: ExperimentStore) -> int:
    record = store.load_experiment(args.experiment_id)
    print(f"Experiment: {record['experiment_id']} | {record['name']}")
    print(f"Status: {record['status']}")
    print(f"Strategy: {record['strategy']}; assets: {', '.join(record['assets'])}")
    print(f"Algorithm: {record['algorithm']}; seed: {record['seed']}; budget: {record['budget']}")
    print(f"Dataset fingerprint: {record['dataset_fingerprint']}")
    print(f"Config hash: {record['config_hash']}")
    print(f"Chronology: {json.dumps(record.get('chronology'), sort_keys=True)}")
    print(f"Selected parameters: {json.dumps(record.get('selected_params'), sort_keys=True)}")
    _print_metrics("Validation metrics (selection)", record.get("validation_metrics"))
    _print_metrics("Final test metrics (held out)", record.get("test_metrics"))
    print("Trials:")
    for trial in record["trials"]:
        score = "" if trial["score"] is None else f" score={trial['score']:.6g}"
        print(f"  {trial['index']:>3} {trial['status']:<10}{score} "
              f"{json.dumps(trial['params'], sort_keys=True)}"
              + (f" error={trial['error']}" if trial.get("error") else ""))
    robustness = record.get("robustness") or {}
    if robustness.get("parameter_sensitivity") and "rows" in robustness["parameter_sensitivity"]:
        print("Parameter sensitivity:")
        for row in robustness["parameter_sensitivity"]["rows"]:
            if row.get("status") == "completed":
                print(f"  {row['parameter']}={row['value']}: {row['primary_metric']}="
                      f"{row['primary_value']:.6g} (delta {row['delta_primary']:+.6g})")
            else:
                print(f"  {row['parameter']}={row['value']}: {row['status']} ({row.get('reason')})")
    if robustness.get("out_of_sample_degradation"):
        print("Out-of-sample degradation:")
        for name, item in (robustness["out_of_sample_degradation"].get("metrics") or {}).items():
            print(f"  {name}: validation {item['validation']:.6g} -> test {item['test']:.6g}")
    if record.get("warnings"):
        print("Warnings:")
        for warning in record["warnings"]:
            print(f"  - {warning}")
    if record.get("errors"):
        print("Errors:")
        for error in record["errors"]:
            print(f"  - {error}")
    return 0


def _cmd_list(args: argparse.Namespace, store: ExperimentStore) -> int:
    rows = store.list_experiments(limit=args.limit)
    if not rows:
        print("No experiments recorded.")
        return 0
    print(f"{'experiment_id':<32} {'status':<20} {'strategy':<20} {'algorithm':<12} {'test_sharpe'}")
    for row in rows:
        test_sharpe = (row.get("test_metrics") or {}).get("sharpe")
        value = "" if test_sharpe is None else f"{float(test_sharpe):.4f}"
        print(f"{row['experiment_id']:<32} {row['status']:<20} {row['strategy']:<20} "
              f"{row['algorithm']:<12} {value}")
    return 0


def _cmd_compare(args: argparse.Namespace, store: ExperimentStore) -> int:
    rows = store.compare_experiments(args.experiment_ids, allow_mismatched=args.allow_mismatched)
    ranked = rank_experiments(
        rows,
        metric=args.metric,
        source=args.source,
        maximize=not args.minimize,
    )
    if args.json:
        print(json.dumps(ranked, indent=2, sort_keys=True, default=str))
        return 0
    print(f"Ranking by {args.metric} from {args.source} (higher is better: {not args.minimize})")
    print("Validation metrics are shown separately from final test metrics; they are not mixed.")
    for row in ranked:
        validation = row.get("validation_metrics") or {}
        test = row.get("test_metrics") or {}
        print(f"\n#{row['rank'] if row['rank'] is not None else '-'} {row['experiment_id']} "
              f"({row['strategy']}, {row['status']})")
        print(f"  selected params: {json.dumps(row.get('selected_params'), sort_keys=True)}")
        print(f"  validation {args.metric}: {validation.get(args.metric)}")
        print(f"  final test {args.metric}: {test.get(args.metric)}")
        print(f"  test metrics: " + ", ".join(
            f"{key}={float(value):.4g}" for key, value in test.items() if isinstance(value, (int, float))
        ))
        if row.get("comparison_warnings"):
            print(f"  comparison warnings: {row['comparison_warnings']}")
    return 0


def _cmd_export(args: argparse.Namespace, store: ExperimentStore) -> int:
    record = store.load_experiment(args.experiment_id)
    if args.format == "markdown":
        text = render_experiment_markdown(record)
    else:
        text = json.dumps(record, indent=2, sort_keys=True, default=str) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"Exported experiment {args.experiment_id} to {path}")
    else:
        print(text)
    return 0


def _cmd_reproduce(args: argparse.Namespace, store: ExperimentStore) -> int:
    record = store.load_experiment(args.experiment_id)
    experiment = ExperimentConfig.from_dict(record["config"])
    assets = experiment.assets if not args.csv else ((args.asset or experiment.assets[0]).strip().upper(),)
    prices = load_prices_for_cli(
        experiment.assets, experiment.start, experiment.end,
        csv_path=args.csv, asset_name=args.asset or (experiment.assets[0] if args.csv else None),
    )
    if args.csv:
        prices = {experiment.assets[0]: next(iter(prices.values()))}
    try:
        result = reproduce_experiment(experiment, prices)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Reproduction failed: {exc}")
        return 1
    same_params = result.selected_params == record.get("selected_params")
    same_validation = result.validation_metrics == record.get("validation_metrics")
    same_test = result.test_metrics == record.get("test_metrics")
    print(f"Reproduced experiment {args.experiment_id}: status {result.status}")
    print(f"Selected parameters match: {same_params}")
    print(f"Validation metrics match: {same_validation}")
    print(f"Final test metrics match: {same_test}")
    if not (same_params and same_validation and same_test):
        print(f"Stored selected params: {record.get('selected_params')}")
        print(f"New selected params: {result.selected_params}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python stockforge.py optimise",
        description="Create, run, inspect, compare and export strategy optimisation experiments. "
                    "Research only; no orders are placed.",
    )
    parser.add_argument("--db", help="SQLite database path (default: config.DB_PATH)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_db_option(sub):
        # SUPPRESS keeps a value supplied before the subcommand; a value after it wins.
        sub.add_argument("--db", default=argparse.SUPPRESS, help="SQLite database path")

    def add_config_options(sub):
        add_db_option(sub)
        sub.add_argument("--spec", help="JSON experiment configuration file")
        sub.add_argument("--experiment-id", help="Explicit experiment identifier")
        sub.add_argument("--name", help="Human-readable experiment name")
        sub.add_argument("--strategy", help="Strategy registry name, e.g. sma_crossover")
        sub.add_argument("--assets", help="Comma-separated ticker symbols")
        sub.add_argument("--csv", help="Offline OHLCV CSV for a single asset")
        sub.add_argument("--asset", help="Asset name when using --csv")
        sub.add_argument("--start", default=config.START_DATE, help="Data start date")
        sub.add_argument("--end", help="Data end date")
        sub.add_argument("--space", help="JSON search space, e.g. '{\"short_window\":[10,20]}' or @file.json")
        sub.add_argument("--objectives", help="JSON objectives list; default Sharpe maximisation")
        sub.add_argument("--constraints", help="JSON parameter constraints list")
        sub.add_argument("--algorithm", choices=ALGORITHMS, help="Search algorithm")
        sub.add_argument("--budget", type=int, help="Maximum evaluated configurations")
        sub.add_argument("--seed", type=int, help="Random seed")
        sub.add_argument("--patience", type=int, help="Early-stop patience in evaluations (non-grid)")
        sub.add_argument("--fee", type=float, default=0.001, help="Proportional fee per unit turnover")
        sub.add_argument("--capital", type=float, default=100000.0, help="Initial capital")
        sub.add_argument("--borrow", type=float, default=0.0, help="Annual short borrow rate")
        sub.add_argument("--cash-rate", type=float, default=0.0, help="Annual cash yield")
        sub.add_argument("--fill", choices=("close", "next_open"), default="next_open")
        sub.add_argument("--short", action="store_true", help="Allow short positions")
        sub.add_argument("--test-fraction", type=float, default=0.2, help="Held-out final test fraction")
        sub.add_argument("--test-start", help="Explicit final test start date (overrides fraction)")
        sub.add_argument("--test-end", help="Optional final test end date")
        sub.add_argument("--folds", type=int, default=3, help="Number of validation folds")
        sub.add_argument("--validation-size", type=int, default=63, help="Observations per validation fold")
        sub.add_argument("--embargo", type=int, default=0, help="Observations purged before a fold")
        sub.add_argument("--rolling", action="store_true", help="Use rolling instead of expanding history")
        sub.add_argument("--train-size", type=int, help="Rolling training history size")
        sub.add_argument("--outer-test-size", type=int, help="Nested walk-forward outer test size")
        sub.add_argument("--outer-step-size", type=int, help="Nested walk-forward outer step size")
        sub.add_argument("--no-robustness", action="store_true", help="Skip sensitivity/robustness analysis")
        sub.add_argument("--metadata", help="JSON metadata object")

    create = subparsers.add_parser("create", help="Create and persist an experiment without running it")
    add_config_options(create)
    create.set_defaults(handler=_cmd_create)

    run = subparsers.add_parser("run", help="Create/load and run an optimisation experiment")
    add_config_options(run)
    run.set_defaults(handler=_cmd_run)

    status = subparsers.add_parser("status", help="Show experiment status and progress")
    add_db_option(status)
    status.add_argument("experiment_id")
    status.set_defaults(handler=_cmd_status)

    show = subparsers.add_parser("show", help="Show experiment details, trials and robustness")
    add_db_option(show)
    show.add_argument("experiment_id")
    show.set_defaults(handler=_cmd_show)

    list_parser = subparsers.add_parser("list", help="List recent experiments")
    add_db_option(list_parser)
    list_parser.add_argument("--limit", type=int, default=20)
    list_parser.set_defaults(handler=_cmd_list)

    compare = subparsers.add_parser("compare", help="Compare experiments tested on the same data and period")
    add_db_option(compare)
    compare.add_argument("experiment_ids", nargs="+")
    compare.add_argument("--metric", default="sharpe", choices=METRIC_NAMES)
    compare.add_argument("--source", choices=("test_metrics", "validation_metrics"), default="test_metrics")
    compare.add_argument("--minimize", action="store_true", help="Rank lower values first")
    compare.add_argument("--allow-mismatched", action="store_true",
                         help="Compare despite different data/periods (warn explicitly)")
    compare.add_argument("--json", action="store_true")
    compare.set_defaults(handler=_cmd_compare)

    export = subparsers.add_parser("export", help="Export an experiment as JSON or Markdown")
    add_db_option(export)
    export.add_argument("experiment_id")
    export.add_argument("--format", choices=("json", "markdown"), default="json")
    export.add_argument("--output", help="Output path (default: print to stdout)")
    export.set_defaults(handler=_cmd_export)

    reproduce = subparsers.add_parser("reproduce", help="Re-run a stored experiment and compare results")
    add_db_option(reproduce)
    reproduce.add_argument("experiment_id")
    reproduce.add_argument("--csv", help="Offline OHLCV CSV for the first asset")
    reproduce.add_argument("--asset", help="Asset name when using --csv")
    reproduce.set_defaults(handler=_cmd_reproduce)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        store = ExperimentStore(getattr(args, "db", None))
        return int(args.handler(args, store))
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"Optimisation failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
