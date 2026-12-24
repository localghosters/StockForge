"""CLI helpers for walk-forward predictive research."""

import argparse

import config
from portfolio.metric_formatting import format_metric
from research.baseline_comparison import (
    baseline_comparison_text,
    baselines_from_flat_metrics,
    compare_regression_baselines,
)
from data.fetch import download_prices
from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    make_features,
    make_targets,
    walk_forward_evaluate,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run chronological predictive-model evaluation")
    parser.add_argument("ticker", nargs="?", default="SPY")
    parser.add_argument("--target", choices=("return", "direction", "volatility"), default="return")
    parser.add_argument("--model", choices=("ridge", "logistic"), default="ridge")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train", type=int, default=252)
    parser.add_argument("--test", type=int, default=63)
    parser.add_argument("--start", default=config.START_DATE)
    args = parser.parse_args(argv)

    if args.horizon < 1 or args.train < 2 or args.test < 1:
        print("Predictive research failed: horizon, train and test sizes must be positive")
        return 1
    if (args.model == "logistic") != (args.target == "direction"):
        print("Predictive research failed: logistic requires --target direction; ridge requires return or volatility")
        return 1

    frame = download_prices(args.ticker, args.start, config.END_DATE)
    if frame.empty:
        print(f"Predictive research failed: no price history for {args.ticker}")
        return 1
    features = make_features(frame, FeatureConfig())
    target = make_targets(frame, horizon=args.horizon, kind=args.target)
    kind = "classification" if args.target == "direction" else "return"
    wf = WalkForwardConfig(
        train_size=args.train,
        test_size=args.test,
        expanding=True,
        embargo=args.horizon,
    )
    try:
        result = walk_forward_evaluate(
            features, target, wf, kind=kind, model=args.model, horizon=args.horizon
        )
    except ValueError as exc:
        print(f"Predictive research failed: {exc}")
        return 1
    print(f"Ticker: {args.ticker}")
    print(f"Model: {args.model}; target: {args.target}; horizon: {args.horizon}")
    print(f"Training labels purged by {args.horizon} observations before each scored fold.")
    print(f"Chronological folds: {len(result['folds'])}")
    print("Aggregate metrics:")
    for name, value in result["aggregate"].items():
        print(
            f"  {name}: "
            f"{format_metric(name, value, percentage=args.target in {'return', 'volatility'})}"
        )
    if kind == "return":
        comparison = compare_regression_baselines(
            result["aggregate"], baselines_from_flat_metrics(result["aggregate"])
        )
        print(f"Baseline assessment: {baseline_comparison_text(comparison)}")
    print("Fold results:")
    for fold in result["folds"]:
        print(
            f"  {fold['test_start'].date()} to {fold['test_end'].date()}: "
            + ", ".join(
                f"{name}={format_metric(name, value, percentage=args.target in {'return', 'volatility'})}"
                for name, value in fold["metrics"].items()
            )
        )
    print("Historical model output only; not a forecast or investment recommendation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
