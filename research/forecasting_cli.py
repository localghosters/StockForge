"""CLI for transparent forecasting, model comparison, tracking and evaluation."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import config
from data.markets import infer_market
from data.universe import PointInTimeUniverse
from optimisation.cli import load_prices_for_cli
from research.baseline_comparison import (
    baseline_comparison_text,
    baselines_from_flat_metrics,
    compare_regression_baselines,
)
from research.forecast_store import ForecastStore
from portfolio.metric_formatting import format_metric
from research.forecasting import (
    TARGET_KINDS,
    generate_forecast,
    walk_forward_compare_models,
    walk_forward_ensemble_evaluate,
)
from research.forecasting_models import ALL_MODELS, CLASSIFICATION_MODELS, REGRESSION_MODELS
from research.forecasting_evaluation import (
    FORECASTING_HORIZONS,
    ForecastEvaluationConfig,
    evaluate_asset_forecasts,
    export_forecasting_report,
)
from research.predictive import FeatureConfig, WalkForwardConfig, make_features, make_targets


def _format_forecast_metric(name, value, target, asset):
    return format_metric(
        name,
        value,
        currency=infer_market(asset).currency if target == "price" else None,
        percentage=target in {"return", "volatility"},
    )


def _asset_and_prices(args):
    asset = (args.asset or getattr(args, "ticker", None) or ("SYN" if args.csv else "SPY")).strip().upper()
    start = getattr(args, "start", config.START_DATE)
    end = getattr(args, "end", None)
    prices_map = load_prices_for_cli((asset,), start, end, csv_path=args.csv, asset_name=asset)
    return asset, prices_map[asset]


def _add_data_options(parser, include_positional=True):
    if include_positional:
        parser.add_argument("ticker", nargs="?", help="Ticker symbol (or use --csv with --asset)")
    parser.add_argument("--asset", help="Explicit asset name")
    parser.add_argument("--csv", help="Offline OHLCV CSV file")
    parser.add_argument("--start", default=config.START_DATE)
    parser.add_argument("--end", default=None)


def _print_forecast(details: dict) -> None:
    record = details["prediction"]
    print(f"Forecast {record['prediction_id']} | asset {record['asset']} | model {record['model']}")
    print(f"Target: {record['target']} | horizon: {record['horizon']} trading days")
    print(f"Prediction timestamp / information cutoff: {record['information_cutoff']}")
    if record["target"] == "direction":
        print(f"Predicted upward probability: {record['predicted_probability']:.4f} "
              f"(direction: {record.get('predicted_direction')})")
    else:
        print(f"Predicted value ({record['target']}): {record['predicted_value']:.6g}")
    if record.get("predicted_price") is not None:
        print(f"Predicted price: {record['predicted_price']:.4f}")
    if record.get("lower_bound") is not None:
        print(f"Interval: [{record['lower_bound']:.6g}, {record['upper_bound']:.6g}]")
    conversion = details.get("price_conversion") or details.get("return_conversion")
    if conversion:
        print(f"Conversion: {conversion['formula']}")
    calibration = details.get("calibration")
    if calibration:
        print(f"Calibration: raw {calibration['raw_probability']:.4f} -> calibrated "
              f"{calibration['calibrated_probability']:.4f}")
    print("Chronological out-of-sample validation metrics (not a guarantee):")
    for name in ("mae", "rmse", "accuracy", "brier_score", "log_loss"):
        if name in details["aggregate"]:
            print(
                f"  {name}: "
                f"{_format_forecast_metric(name, details['aggregate'][name], record['target'], record['asset'])}"
            )
    print("Baseline metrics:")
    for name, value in details["aggregate"].items():
        if name.startswith("baseline_"):
            print(
                f"  {name}: "
                f"{_format_forecast_metric(name, value, record['target'], record['asset'])}"
            )
    if record["target"] != "direction":
        metrics = details["aggregate"]
        comparison = compare_regression_baselines(
            metrics, baselines_from_flat_metrics(metrics)
        )
        print(f"Baseline assessment: {baseline_comparison_text(comparison)}")
    print("Limitations:")
    for item in details.get("limitations", []):
        print(f"  - {item}")


def _cmd_generate(args) -> int:
    asset, prices = _asset_and_prices(args)
    model = args.model or ("logistic" if args.target == "direction" else "ridge")
    store = None if args.no_save else ForecastStore(args.db)
    details = generate_forecast(
        prices, asset, model, args.target, horizon=args.horizon,
        train_size=args.train, test_size=args.test,
        feature_config=FeatureConfig(), coverage=args.coverage,
        calibrate=not args.no_calibrate, store=store,
        config_metadata={"source": "forecast generate"},
    )
    if args.json:
        output = {key: value for key, value in details.items()
                  if key not in {"out_of_sample", "out_of_sample_intervals"}}
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
    else:
        _print_forecast(details)
    return 0


def _cmd_compare(args) -> int:
    asset, prices = _asset_and_prices(args)
    default_models = ",".join(CLASSIFICATION_MODELS if args.target == "direction" else REGRESSION_MODELS)
    models = [name.strip() for name in (args.models or default_models).split(",") if name.strip()]
    for model in models:
        if model not in ALL_MODELS:
            raise ValueError(f"unknown model {model!r}")
    if len(models) != len(set(models)):
        raise ValueError("models must be unique")
    if isinstance(args.horizon, bool) or args.horizon < 1:
        raise ValueError("horizon must be a positive integer")
    features = make_features(prices, FeatureConfig())
    target = make_targets(prices, horizon=args.horizon, kind=args.target)
    config_wf = WalkForwardConfig(
        train_size=args.train, test_size=args.test, expanding=True, embargo=args.horizon,
    )
    kind = "direction" if args.target == "direction" else args.target
    comparison = walk_forward_compare_models(
        features, target, config_wf, models, kind=kind, horizon=args.horizon,
    )
    ensemble = None
    if len(models) >= 2 and not args.no_ensemble:
        ensemble = walk_forward_ensemble_evaluate(
            features, target, config_wf, models, kind=kind, horizon=args.horizon,
            ensemble_method=args.ensemble_method, include_individual=False,
        )
    if args.json:
        payload = {
            "asset": asset,
            "target": args.target,
            "horizon": args.horizon,
            "ranking_metric": comparison["ranking_metric"],
            "ranking": comparison["ranking"],
            "models": {
                name: result["aggregate"] for name, result in comparison["models"].items()
            },
            "ensemble": None if ensemble is None else {
                "aggregate": ensemble["aggregate"],
                "models": ensemble["models"],
                "method": ensemble["ensemble_method"],
                "fold_weights": ensemble["fold_weights"],
                "disagreement": ensemble["disagreement"],
            },
            "note": comparison["note"],
        }
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        print(f"Asset: {asset} | target: {args.target} | horizon: {args.horizon}")
        print(f"Model ranking by {comparison['ranking_metric']} (lower is better):")
        for row in comparison["ranking"]:
            print(
                f"  {row['model']}: "
                f"{_format_forecast_metric(comparison['ranking_metric'], row['value'], args.target, asset)}"
            )
        print("Aggregate out-of-sample metrics (identical chronological folds):")
        for name, result in comparison["models"].items():
            aggregate = result["aggregate"]
            metrics = ", ".join(
                f"{key}={_format_forecast_metric(key, aggregate[key], args.target, asset)}"
                for key in ("mae", "rmse", "accuracy", "brier_score", "log_loss")
                if key in aggregate
            )
            print(f"  {name}: {metrics}")
            if args.target != "direction":
                baseline_result = compare_regression_baselines(
                    aggregate, baselines_from_flat_metrics(aggregate)
                )
                print(f"    Baseline assessment: {baseline_comparison_text(baseline_result)}")
        if ensemble is not None:
            print(f"Ensemble ({ensemble['ensemble_method']}) aggregate metrics:")
            print("  " + ", ".join(
                f"{key}={_format_forecast_metric(key, ensemble['aggregate'][key], args.target, asset)}"
                for key in ensemble["aggregate"]
                if key in {"mae", "rmse", "accuracy", "brier_score", "log_loss"}
            ))
            if args.target != "direction":
                baseline_result = compare_regression_baselines(
                    ensemble["aggregate"],
                    baselines_from_flat_metrics(ensemble["aggregate"]),
                )
                print(f"  Baseline assessment: {baseline_comparison_text(baseline_result)}")
            print("  Fold weights (inner validation only):")
            for fold in ensemble["fold_weights"]:
                print(f"    fold {fold['fold']}: "
                      + ", ".join(f"{name}={weight:.3f}" for name, weight in fold["weights"].items()))
            print(f"  Mean model disagreement (std): {ensemble['disagreement']['mean_fold_std']:.6f}")
        print(comparison["note"])
    return 0


def _cmd_study(args) -> int:
    asset, prices = _asset_and_prices(args)
    if args.start:
        prices = prices.loc[prices.index >= pd.Timestamp(args.start)]
    if args.end:
        prices = prices.loc[prices.index <= pd.Timestamp(args.end)]
    if prices.empty:
        raise ValueError("no price observations remain in the requested study period")
    models = None
    if args.models:
        models = tuple(name.strip() for name in args.models.split(",") if name.strip())
        if not models or len(models) != len(set(models)):
            raise ValueError("models must be a non-empty list of unique model names")
        unknown = set(models) - set(ALL_MODELS)
        if unknown:
            raise ValueError(f"unknown models: {', '.join(sorted(unknown))}")
    try:
        horizons = tuple(int(value.strip()) for value in args.horizons.split(",") if value.strip())
    except ValueError as exc:
        raise ValueError("horizons must be comma-separated positive trading-day integers") from exc
    if not horizons or any(value < 1 for value in horizons):
        raise ValueError("horizons must be comma-separated positive trading-day integers")
    targets = tuple(value.strip() for value in args.targets.split(",") if value.strip())
    if not targets or set(targets) - {"return", "direction"} or len(targets) != len(set(targets)):
        raise ValueError("targets must be unique values from return,direction")
    config_evaluation = ForecastEvaluationConfig(
        train_size=args.train,
        test_size=args.test,
        final_test_size=args.final_test,
        horizons=horizons,
        targets=targets,
        models=models,
        include_ensembles=not args.no_ensembles,
    )
    report = evaluate_asset_forecasts(
        prices,
        asset,
        args.market,
        config=config_evaluation,
        universe=(
            PointInTimeUniverse.from_json(args.universe_json)
            if args.universe_json else None
        ),
        provenance={
            "provider": "user-supplied CSV",
            "source_path": str(args.csv),
            "data_classification": "user-supplied CSV; provenance not independently verified",
        },
    )
    if args.report:
        path = export_forecasting_report(report, args.report)
        print(f"Forecasting report written to {path}", file=sys.stderr if args.json else sys.stdout)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(
            f"Forecasting study: {report['market']} | {asset} | "
            f"dataset {report['dataset']['fingerprint_sha256'][:16]}"
        )
        for target_name, horizons_result in report["results"].items():
            print(f"Target: {target_name}")
            for horizon, model_results in horizons_result.items():
                print(f"  Horizon {horizon} trading days")
                for model_name, result in model_results.items():
                    if result["status"] != "evaluated":
                        print(f"    {model_name}: {result['status']} ({result['reason']})")
                        continue
                    metrics = result["final_test"]["metrics"]
                    print(
                        f"    {model_name}: final test n={result['final_test']['sample_count']} "
                        + ", ".join(
                            f"{key}={_format_forecast_metric(key, metrics.get(key), target_name, asset)}"
                            for key in (
                                "mae", "rmse", "r2", "forecast_bias",
                                "directional_accuracy", "prediction_actual_correlation",
                                "accuracy", "precision", "recall", "f1",
                                "roc_auc", "brier_score", "calibration_ece",
                            )
                            if key in metrics
                        )
                    )
                    for baseline_name, baseline_metrics in result["final_test"]["baselines"].items():
                        print(
                            f"      baseline {baseline_name}: "
                            + ", ".join(
                                f"{key}={_format_forecast_metric(key, value, target_name, asset)}"
                                for key, value in baseline_metrics.items()
                                if key in {
                                    "mae", "rmse", "accuracy", "precision", "recall",
                                    "f1", "roc_auc", "brier_score",
                                }
                            )
                        )
                    if target_name == "return":
                        comparison = compare_regression_baselines(
                            metrics, result["final_test"]["baselines"]
                        )
                        print(
                            "      Baseline assessment: "
                            f"{baseline_comparison_text(comparison)}"
                        )
        print("Final test data was reserved from model fitting and walk-forward selection.")
        print("User-supplied data provenance is not independently verified; no profitability claim is made.")
    return 0


def _cmd_history(args) -> int:
    store = ForecastStore(args.db)
    records = store.list_predictions(
        asset=args.asset, model=args.model, status=args.status, limit=args.limit,
    )
    if args.json:
        print(json.dumps(records, indent=2, sort_keys=True, default=str))
        return 0
    if not records:
        print("No recorded predictions match the filter.")
        return 0
    frame = pd.DataFrame([
        {
            "prediction_id": record["prediction_id"],
            "asset": record["asset"],
            "model": record["model"],
            "target": record["target"],
            "horizon": record["horizon"],
            "cutoff": record["information_cutoff"],
            "predicted_value": record.get("predicted_value"),
            "predicted_probability": record.get("predicted_probability"),
            "actual_value": record.get("actual_value"),
            "status": record["status"],
        }
        for record in records
    ])
    print(frame.to_string(index=False))
    return 0


def _cmd_evaluate(args) -> int:
    asset = (args.asset or args.ticker or "SPY").strip().upper()
    store = ForecastStore(args.db)
    evaluation = None
    if args.asset or args.ticker or args.csv:
        start = getattr(args, "start", config.START_DATE)
        end = getattr(args, "end", None)
        prices_map = load_prices_for_cli((asset,), start, end, csv_path=args.csv, asset_name=asset)
        evaluation = store.evaluate_pending(asset, prices_map[asset])
        if not args.json:
            print(f"Evaluation for {asset}: {evaluation['evaluated']} newly evaluated, "
                  f"{evaluation['still_pending']} still pending, {len(evaluation['skipped'])} skipped")
            for skipped in evaluation["skipped"]:
                print(f"  skipped {skipped['prediction_id']}: {skipped['reason']}")
    summary = store.evaluation_summary(asset=args.asset, model=args.model, target=args.target)
    if args.json:
        payload = dict(summary)
        if evaluation is not None:
            payload["evaluation"] = evaluation
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0
    if not summary.get("available"):
        print("No evaluated predictions match the filter.")
        return 0
    print(f"Evaluated predictions: {summary['evaluated_predictions']}")
    for target_name, metrics in summary["by_target"].items():
        print(f"  target {target_name}:")
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and name != "confusion_matrix":
                print(f"    {name}: {value:.6f}" if isinstance(value, float) else f"    {name}: {value}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python stockforge.py forecast",
        description="Generate, compare, track and evaluate transparent forecasts. Research only; no orders.",
    )
    parser.add_argument("--db", help="Forecast SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_db(sub):
        sub.add_argument("--db", default=argparse.SUPPRESS, help="Forecast SQLite database path")

    generate = subparsers.add_parser("generate", help="Generate and record one forecast")
    add_db(generate)
    _add_data_options(generate)
    generate.add_argument("--model", choices=ALL_MODELS)
    generate.add_argument("--target", choices=TARGET_KINDS, default="return")
    generate.add_argument("--horizon", type=int, default=1)
    generate.add_argument("--train", type=int, default=252)
    generate.add_argument("--test", type=int, default=63)
    generate.add_argument("--coverage", type=float, default=0.8)
    generate.add_argument("--no-calibrate", action="store_true")
    generate.add_argument("--no-save", action="store_true")
    generate.add_argument("--json", action="store_true")
    generate.set_defaults(handler=_cmd_generate)

    compare = subparsers.add_parser("compare", help="Compare models and an ensemble on identical folds")
    add_db(compare)
    _add_data_options(compare)
    compare.add_argument("--models", help="Comma-separated models")
    compare.add_argument("--target", choices=TARGET_KINDS, default="return")
    compare.add_argument("--horizon", type=int, default=1)
    compare.add_argument("--train", type=int, default=252)
    compare.add_argument("--test", type=int, default=63)
    compare.add_argument("--no-ensemble", action="store_true")
    compare.add_argument("--ensemble-method", choices=("weighted_mean", "mean", "median"),
                         default="weighted_mean")
    compare.add_argument("--json", action="store_true")
    compare.set_defaults(handler=_cmd_compare)

    study = subparsers.add_parser(
        "study",
        help="Evaluate all applicable models across horizons with a reserved final test",
    )
    add_db(study)
    study.add_argument("--asset", required=True, help="Explicit ticker symbol")
    study.add_argument("--start", default=config.START_DATE)
    study.add_argument("--end")
    study.add_argument("--market", choices=("India", "United States"), required=True)
    study.add_argument("--csv", required=True, help="Local OHLCV CSV; study never downloads market data")
    study.add_argument("--models", help="Comma-separated model names; defaults to all applicable models")
    study.add_argument(
        "--horizons",
        default=",".join(str(value) for value in FORECASTING_HORIZONS),
        help="Comma-separated trading-day horizons",
    )
    study.add_argument(
        "--targets",
        default="return,direction",
        help="Comma-separated targets: return,direction",
    )
    study.add_argument("--train", type=int, default=252)
    study.add_argument("--test", type=int, default=63)
    study.add_argument("--final-test", type=int, default=63)
    study.add_argument("--no-ensembles", action="store_true")
    study.add_argument("--report", help="Write reproducible JSON or Markdown report")
    study.add_argument(
        "--universe-json",
        help="Verified point-in-time universe JSON; current membership lists are never inferred",
    )
    study.add_argument("--json", action="store_true")
    study.set_defaults(handler=_cmd_study)

    history = subparsers.add_parser("history", help="Show recorded forecast history")
    add_db(history)
    history.add_argument("--asset")
    history.add_argument("--model")
    history.add_argument("--status", choices=("pending", "evaluated"))
    history.add_argument("--limit", type=int, default=50)
    history.add_argument("--json", action="store_true")
    history.set_defaults(handler=_cmd_history)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate pending predictions and summarise accuracy")
    add_db(evaluate)
    evaluate.add_argument("ticker", nargs="?")
    evaluate.add_argument("--asset")
    evaluate.add_argument("--model")
    evaluate.add_argument("--target", choices=TARGET_KINDS)
    evaluate.add_argument("--csv")
    evaluate.add_argument("--start", default=config.START_DATE)
    evaluate.add_argument("--end")
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(handler=_cmd_evaluate)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"Forecast command failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
