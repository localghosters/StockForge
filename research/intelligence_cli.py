"""CLI for market intelligence, portfolio stress testing, monitoring and research reports."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import config
from optimisation.cli import load_prices_for_cli
from portfolio.intelligence import (
    risk_decomposition,
    scenario_analysis,
    stress_test,
    suggest_rebalance,
    worst_historical_window,
)
from research.explainability import feature_importance
from research.forecast_store import ForecastStore
from research.forecasting_models import fit_model
from portfolio.metric_formatting import format_metric
from research.market_intelligence import (
    align_returns,
    classify_market_regimes,
    correlation_matrix,
    forecast_volatility_ewma,
    market_condition_summary,
    realized_volatility,
    regime_summary,
    relative_performance,
    rolling_correlation,
    volatility_clustering,
    volatility_regime,
)
from research.model_monitoring import monitor_model
from research.predictive import FeatureConfig, make_features, make_targets
from research.reporting import export_research_report, generate_research_report, render_markdown_report


def _load(asset_list, args):
    assets = tuple(dict.fromkeys(item.strip().upper() for item in asset_list if item.strip()))
    if not assets:
        raise ValueError("at least one asset is required")
    prices = load_prices_for_cli(
        assets, args.start, args.end,
        csv_path=getattr(args, "csv", None),
        asset_name=assets[0] if getattr(args, "csv", None) else None,
    )
    if getattr(args, "csv", None):
        prices = {assets[0]: next(iter(prices.values()))}
    return assets, prices


def _asset_list(args, default="SPY"):
    if getattr(args, "assets", None):
        return [item.strip().upper() for item in args.assets.split(",") if item.strip()]
    if getattr(args, "ticker", None):
        return [args.ticker.strip().upper()]
    if getattr(args, "asset", None):
        return [args.asset.strip().upper()]
    return [default]


def _parse_weights(text):
    if text is None:
        return None
    value = text.strip()
    if value.startswith("{"):
        data = json.loads(value)
    elif value.startswith("@"):
        data = json.loads(open(value[1:]).read())
    else:
        data = {}
        for part in value.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError("weights must be JSON or comma-separated ASSET=WEIGHT pairs")
            name, weight = part.split("=", 1)
            data[name.strip().upper()] = float(weight)
    if not isinstance(data, dict):
        raise ValueError("weights must be a mapping")
    return data


def _cmd_regimes(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    asset = assets[0]
    regimes = classify_market_regimes(
        prices_map[asset], adx_trend=args.adx_trend, adx_range=args.adx_range,
        vol_cap=args.vol_cap, vol_window=args.vol_window,
    )
    summary = regime_summary(regimes)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        print(f"Asset: {asset}")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        tail = regimes.tail(args.last)
        print(tail[["close", "adx", "regime", "volatility_regime", "trend_direction",
                    "potential_transition"]].round(4).to_string())
    if args.output:
        regimes.to_csv(args.output)
        print(f"Wrote regime series to {args.output}")
    return 0


def _cmd_volatility(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    asset = assets[0]
    prices = prices_map[asset]
    returns = prices["close"].astype(float).pct_change().dropna()
    output = {
        "asset": asset,
        "annualized_realized_volatility": realized_volatility(returns),
        "volatility_regime_history": volatility_regime(
            returns, window=args.window, lookback=args.lookback,
        ).tail(1).reset_index(drop=False).to_dict(orient="records"),
        "clustering": volatility_clustering(returns),
        "ewma": forecast_volatility_ewma(returns),
        "note": "Historical volatility estimates are descriptive and not guarantees.",
    }
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
    else:
        print(f"Asset: {asset}")
        print(f"  annualized realised volatility: {output['annualized_realized_volatility']:.4%}")
        print(f"  latest volatility regime: {output['volatility_regime_history']}")
        print("  clustering:")
        for lag, values in output["clustering"]["lags"].items():
            print(f"    lag {lag}: {values}")
        print(f"  EWMA annualized: {output['ewma']['annualized_volatility']:.4%}")
    return 0


def _cmd_correlation(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    if len(assets) < 2:
        raise ValueError("correlation analysis requires at least two assets (use --assets A,B)")
    matrix = correlation_matrix(prices_map)
    output = {"assets": assets, "correlation_matrix": matrix.round(6).to_dict()}
    if args.window:
        rolling = rolling_correlation(prices_map, window=args.window)
        output["rolling_latest"] = {
            "window": args.window,
            "as_of": rolling.dropna(how="all").index[-1].isoformat() if rolling.dropna(how="all").any().any() else None,
            "values": rolling.dropna(how="all").tail(1).round(6).to_dict(orient="records"),
        }
    if args.benchmark:
        output["relative_performance"] = relative_performance(prices_map, args.benchmark)
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
    else:
        print(f"Correlation matrix (aligned observations):")
        print(matrix.round(4).to_string())
        if "rolling_latest" in output:
            print(f"Latest rolling {args.window}-day correlations:")
            print(output["rolling_latest"])
        if "relative_performance" in output:
            print(f"Relative performance vs {args.benchmark}:")
            for name, values in output["relative_performance"]["assets"].items():
                print(f"  {name}: relative {values['relative_return']:.2%}, beta {values['beta']:.3f}, "
                      f"correlation {values['correlation']:.3f}")
    return 0


def _cmd_summary(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    asset = (args.asset or assets[0]).strip().upper()
    forecast_summary = None
    if args.include_forecasts:
        store = ForecastStore(args.db)
        forecast_summary = store.evaluation_summary(asset=asset)
    summary = market_condition_summary(
        prices_map, asset, benchmark=args.benchmark, forecast_summary=forecast_summary,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        print(f"Market condition summary: {asset} (as of {summary['as_of']})")
        print(f"  data status: {summary['data_status']}")
        print(f"  recent returns: {summary['recent_returns']}")
        print(f"  trend: {summary['trend']}")
        print(f"  volatility: { {k: v for k, v in summary['volatility'].items() if k not in {'clustering', 'ewma'}} }")
        print(f"  regime summary: current={summary['regime']['current_regime']}, "
              f"transitions={summary['regime']['regime_transitions']}")
        if summary.get("benchmark_comparison"):
            print(f"  benchmark comparison: {summary['benchmark_comparison']}")
        if summary.get("correlation_context"):
            print(f"  correlation context: {summary['correlation_context']}")
        if summary.get("forecast_summary"):
            print(f"  forecast summary: {summary['forecast_summary']}")
        for warning in summary.get("warnings", []):
            print(f"  warning: {warning}")
        print(f"  {summary['disclaimer']}")
    return 0


def _weights_for_assets(weights, returns_assets):
    if weights is None:
        return {asset: 1.0 / len(returns_assets) for asset in returns_assets}
    return weights


def _cmd_stress(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    returns = align_returns(prices_map)
    weights = _weights_for_assets(_parse_weights(args.weights), list(returns.columns))
    scenarios = json.loads(args.scenarios) if args.scenarios else None
    result = stress_test(weights, returns, portfolio_value=args.portfolio_value, scenarios=scenarios)
    if args.historical_window:
        result["worst_historical_window"] = worst_historical_window(
            weights, returns, window=args.historical_window, portfolio_value=args.portfolio_value,
        )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print("Portfolio:", result["portfolio"])
        for scenario in result["scenarios"]:
            if scenario["status"] != "completed":
                print(f"  {scenario['name']} ({scenario['type']}): failed ({scenario.get('error')})")
                continue
            if scenario["type"] == "shock":
                print(f"  {scenario['name']} ({scenario['type']}): return {scenario['portfolio_return']:.2%}, "
                      f"estimated value change {scenario['estimated_value_change']:.2f}, "
                      f"drawdown {scenario['potential_drawdown']:.2%}")
            else:
                print(f"  {scenario['name']} ({scenario['type']}): volatility "
                      f"{scenario['portfolio_volatility_before']:.2%} -> {scenario['portfolio_volatility_after']:.2%}")
        if "worst_historical_window" in result:
            window = result["worst_historical_window"]
            print(f"Worst historical {window['window']}-day window: {window['start'][:10]} to "
                  f"{window['end'][:10]}, return {window['portfolio_return']:.2%}")
        print(result["note"])
    return 0


def _cmd_scenario(args) -> int:
    weights = _parse_weights(args.weights)
    if weights is None:
        raise ValueError("--weights is required")
    shocks = json.loads(args.shocks) if args.shocks else None
    if not isinstance(shocks, dict):
        raise ValueError("--shocks must be a JSON mapping of asset to fractional price change")
    result = scenario_analysis(weights, shocks, portfolio_value=args.portfolio_value)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(f"Portfolio value: {result['portfolio_value_before']:.2f} -> "
              f"{result['portfolio_value_after']:.2f} (change {result['estimated_value_change']:.2f}, "
              f"return {result['portfolio_return']:.2%})")
        for asset, contribution in result["asset_contributions"].items():
            print(f"  {asset}: weight {contribution['weight']:.2%}, shock {contribution['shock']:.2%}, "
                  f"value change {contribution['value_change']:.2f}")
        print(f"  exposure after: {result['exposure_after']}")
        print("Assumptions:", result["assumptions"])
    return 0


def _cmd_risk(args) -> int:
    assets, prices_map = _load(_asset_list(args), args)
    if len(assets) < 2:
        raise ValueError("risk decomposition requires at least two assets (use --assets A,B)")
    returns = align_returns(prices_map)
    weights = _weights_for_assets(_parse_weights(args.weights), list(returns.columns))
    result = risk_decomposition(returns, weights)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(f"Portfolio annualized volatility: {result['portfolio']['annualized_volatility']:.4%}")
        print(f"Concentration: {result['portfolio']['concentration']}")
        table = pd.DataFrame(result["risk_contributions"])
        print(table.to_string(index=False))
    return 0


def _cmd_rebalance(args) -> int:
    current = _parse_weights(args.current)
    target = _parse_weights(args.target)
    if current is None or target is None:
        raise ValueError("--current and --target weight mappings are required")
    returns = None
    if args.assets:
        assets, prices_map = _load([item.strip().upper() for item in args.assets.split(",")], args)
        returns = align_returns(prices_map)
    result = suggest_rebalance(
        current, target, fee_rate=args.fee, min_trade_fraction=args.min_trade,
        max_weight=args.max_weight, asset_returns=returns, portfolio_value=args.portfolio_value,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(f"Proposed weights: {result['proposed_weights']}")
        print(
            f"Turnover: {format_metric('turnover', result['turnover'])}; "
            f"estimated cost: {format_metric('transaction_costs', result['estimated_cost'])} "
            f"({result['estimated_cost_fraction']:.4%})"
        )
        print(f"Concentration: {result['concentration']}")
        if result.get("risk_comparison"):
            print(f"Risk comparison: {result['risk_comparison']}")
        for trade in result["trades"]:
            print(
                f"  {trade['asset']}: {trade['action']} "
                f"{format_metric('total_return', trade['trade_weight'])} "
                f"({format_metric('transaction_costs', trade['trade_value'])}) "
                f"cost {format_metric('transaction_costs', trade['estimated_cost'])}"
            )
        for note in result["notes"]:
            print(f"  note: {note}")
        print("Executed: False (research suggestion only)")
    return 0


def _cmd_monitor(args) -> int:
    store = ForecastStore(args.db)
    records = [record for record in store.list_predictions(
        asset=args.asset, model=args.model, limit=100000,
    ) if record["status"] == "evaluated"]
    if args.target:
        records = [record for record in records if record["target"] == args.target]
    kind = args.kind
    if kind is None:
        kind = "classification" if records and records[0]["target"] == "direction" else "regression"
    feature_reference = feature_current = None
    if records and args.include_feature_drift:
        feature_rows = [record.get("features") or {} for record in records]
        if feature_rows and all(feature_rows):
            frame = pd.DataFrame(feature_rows)
            midpoint = len(frame) // 2
            if midpoint >= 10:
                feature_reference = frame.iloc[:midpoint]
                feature_current = frame.iloc[midpoint:]
    result = monitor_model(
        records, kind=kind, window=args.window, alpha=args.alpha,
        relative_increase=args.relative_increase,
        feature_reference=feature_reference, feature_current=feature_current,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        if not result.get("available"):
            print(f"Monitoring unavailable: {result.get('reason')}")
            return 0
        print(f"Observations: {result['observations']}; latest rolling metrics: {result['latest_rolling_metrics']}")
        degradation = result["performance_degradation"]
        if degradation.get("available"):
            print(f"Performance degradation: degraded={degradation['degraded']}, "
                  f"baseline={degradation['baseline_mean_error']:.6f}, "
                  f"recent={degradation['recent_mean_error']:.6f}, p={degradation['p_value']:.4f}")
        if result.get("calibration_degradation", {}).get("available"):
            print(f"Calibration change: {result['calibration_degradation']['change']}")
        if result.get("feature_drift"):
            print(f"Feature drift alerts: {result['feature_drift']['alerts']}")
        if result["alerts"]:
            for alert in result["alerts"]:
                print(f"  ALERT {alert['severity']}: {alert['description']} ({alert})")
        else:
            print("No statistically and materially significant degradation alerts.")
        print(result["note"])
    return 0


def _cmd_report(args) -> int:
    assets = _asset_list(args)
    prices_map = _load(assets, args)[1]
    asset = (args.asset or assets[0]).strip().upper()
    store = ForecastStore(args.db)
    forecast_records = store.list_predictions(asset=asset, limit=200)
    evaluated = [record for record in forecast_records if record["status"] == "evaluated"]
    prediction_rows = [
        {
            "prediction_id": record["prediction_id"],
            "model": record["model"],
            "target": record["target"],
            "horizon": record["horizon"],
            "timestamp": record["prediction_timestamp"],
            "predicted_value": record.get("predicted_value"),
            "predicted_probability": record.get("predicted_probability"),
            "actual_value": record.get("actual_value"),
            "status": record["status"],
        }
        for record in evaluated
    ]
    evaluation_summary = store.evaluation_summary(asset=asset)
    market_summary = market_condition_summary(
        prices_map, asset, benchmark=args.benchmark, forecast_summary=evaluation_summary,
    )
    sections: dict = {}
    model_comparison = None
    importance = None
    if args.models:
        from research.forecasting import walk_forward_compare_models
        from research.predictive import WalkForwardConfig

        prices = prices_map[asset]
        features = make_features(prices, FeatureConfig())
        target = make_targets(prices, horizon=args.horizon, kind=args.target)
        config_wf = WalkForwardConfig(
            train_size=args.train, test_size=args.test, expanding=True, embargo=args.horizon,
        )
        models = [name.strip() for name in args.models.split(",") if name.strip()]
        comparison = walk_forward_compare_models(
            features, target, config_wf, models,
            kind="direction" if args.target == "direction" else args.target,
            horizon=args.horizon,
        )
        model_comparison = {
            "ranking_metric": comparison["ranking_metric"],
            "ranking": comparison["ranking"],
            "models": {name: result["aggregate"] for name, result in comparison["models"].items()},
        }
        if args.model:
            if args.model not in models:
                raise ValueError("--model for feature importance should be in --models")
            model_params = {}
            classification = args.target == "direction"
            common = features.join(target.rename("target"), how="inner").dropna()
            cutoff = int(len(common) * 0.75)
            validation_start = int(len(common) * 0.60)
            if cutoff - validation_start < 10:
                raise ValueError("not enough observations for train/validation importance split")
            fitted = fit_model(
                args.model, common[features.columns].iloc[:validation_start],
                common["target"].iloc[:validation_start], classification=classification, **model_params,
            )
            importance = feature_importance(
                fitted, common[features.columns].iloc[validation_start:cutoff],
                common["target"].iloc[validation_start:cutoff],
                kind="classification" if classification else "regression",
                method=args.importance_method,
            )
            importance["split_note"] = (
                "Model fit on the first 60% of complete rows; importance evaluated on the next 15%; "
                "the final 25% was not used for importance."
            )
    portfolio_risk = None
    stress_results = None
    if args.risk_assets:
        risk_assets, risk_prices = _load(
            [item.strip().upper() for item in args.risk_assets.split(",")], args,
        )
        returns = align_returns(risk_prices)
        weights = _weights_for_assets(_parse_weights(args.weights), list(returns.columns))
        stock_summary = risk_decomposition(returns, weights)
        stock_summary.pop("assets", None)
        portfolio_risk = stock_summary
        stress_results = stress_test(weights, returns, portfolio_value=args.portfolio_value)
    report = generate_research_report(
        asset=asset,
        data_status=market_summary.get("data_status"),
        market_summary=market_summary,
        forecasts={
            "evaluation_summary": evaluation_summary,
            "recorded_predictions": len(forecast_records),
        },
        prediction_vs_actual=prediction_rows,
        model_comparison=model_comparison,
        feature_importance=importance,
        portfolio_risk=portfolio_risk,
        stress_results=stress_results,
        warnings=market_summary.get("warnings"),
    )
    if args.output:
        written = export_research_report(report, args.output, fmt=args.format)
        print(f"Wrote research report to {written}")
    elif args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(render_markdown_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python stockforge.py intelligence",
        description="Market intelligence, portfolio stress testing, monitoring and research reports. "
                    "Analytical output only; no orders.",
    )
    parser.add_argument("--db", help="SQLite database path")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub, assets=True):
        if assets:
            sub.add_argument("--assets", help="Comma-separated assets")
        sub.add_argument("--asset", help="Primary asset")
        sub.add_argument("ticker", nargs="?", help="Ticker symbol")
        sub.add_argument("--csv", help="Offline OHLCV CSV for a single asset")
        sub.add_argument("--start", default=config.START_DATE)
        sub.add_argument("--end")
        sub.add_argument("--db", default=argparse.SUPPRESS)

    regimes = subparsers.add_parser("regimes", help="Classify historical market regimes")
    add_common(regimes)
    regimes.add_argument("--adx-trend", type=float, default=config.ADX_TREND)
    regimes.add_argument("--adx-range", type=float, default=config.ADX_RANGE)
    regimes.add_argument("--vol-cap", type=float, default=config.VOL_CAP)
    regimes.add_argument("--vol-window", type=int, default=20)
    regimes.add_argument("--last", type=int, default=10)
    regimes.add_argument("--output", help="CSV output for the regime series")
    regimes.add_argument("--json", action="store_true")
    regimes.set_defaults(handler=_cmd_regimes)

    volatility = subparsers.add_parser("volatility", help="Volatility intelligence")
    add_common(volatility)
    volatility.add_argument("--window", type=int, default=20)
    volatility.add_argument("--lookback", type=int, default=252)
    volatility.add_argument("--json", action="store_true")
    volatility.set_defaults(handler=_cmd_volatility)

    correlation = subparsers.add_parser("correlation", help="Aligned cross-asset correlations")
    add_common(correlation)
    correlation.add_argument("--window", type=int, help="Rolling correlation window")
    correlation.add_argument("--benchmark", help="Benchmark for relative performance")
    correlation.add_argument("--json", action="store_true")
    correlation.set_defaults(handler=_cmd_correlation)

    summary = subparsers.add_parser("summary", help="Structured market condition summary")
    add_common(summary)
    summary.add_argument("--benchmark")
    summary.add_argument("--include-forecasts", action="store_true")
    summary.add_argument("--json", action="store_true")
    summary.set_defaults(handler=_cmd_summary)

    stress = subparsers.add_parser("stress", help="Portfolio stress testing")
    add_common(stress)
    stress.add_argument("--weights", help="JSON mapping or ASSET=WEIGHT list; default equal weight")
    stress.add_argument("--scenarios", help="JSON scenario definitions")
    stress.add_argument("--portfolio-value", type=float, default=100000.0)
    stress.add_argument("--historical-window", type=int, help="Also find the worst historical window")
    stress.add_argument("--json", action="store_true")
    stress.set_defaults(handler=_cmd_stress)

    scenario = subparsers.add_parser("scenario", help="Hypothetical scenario analysis")
    add_common(scenario, assets=False)
    scenario.add_argument("--weights", required=True)
    scenario.add_argument("--shocks", required=True, help="JSON mapping of asset to fractional price shock")
    scenario.add_argument("--portfolio-value", type=float, default=100000.0)
    scenario.add_argument("--json", action="store_true")
    scenario.set_defaults(handler=_cmd_scenario)

    risk = subparsers.add_parser("risk", help="Portfolio risk decomposition")
    add_common(risk)
    risk.add_argument("--weights")
    risk.add_argument("--json", action="store_true")
    risk.set_defaults(handler=_cmd_risk)

    rebalance = subparsers.add_parser("rebalance", help="Research rebalancing suggestion with costs")
    add_common(rebalance)
    rebalance.add_argument("--current", required=True)
    rebalance.add_argument("--target", required=True)
    rebalance.add_argument("--fee", type=float, default=0.001)
    rebalance.add_argument("--min-trade", type=float, default=0.005)
    rebalance.add_argument("--max-weight", type=float, default=1.0)
    rebalance.add_argument("--portfolio-value", type=float, default=100000.0)
    rebalance.add_argument("--json", action="store_true")
    rebalance.set_defaults(handler=_cmd_rebalance)

    monitor = subparsers.add_parser("monitor", help="Model degradation monitoring from forecast history")
    monitor.add_argument("--asset")
    monitor.add_argument("--model")
    monitor.add_argument("--target")
    monitor.add_argument("--kind", choices=("regression", "classification", "direction"))
    monitor.add_argument("--window", type=int, default=20)
    monitor.add_argument("--alpha", type=float, default=0.05)
    monitor.add_argument("--relative-increase", type=float, default=0.25)
    monitor.add_argument("--include-feature-drift", action="store_true")
    monitor.add_argument("--db", default=argparse.SUPPRESS)
    monitor.add_argument("--json", action="store_true")
    monitor.set_defaults(handler=_cmd_monitor)

    report = subparsers.add_parser("report", help="Generate and export a research report")
    add_common(report)
    report.add_argument("--benchmark")
    report.add_argument("--models", help="Comma-separated models for walk-forward comparison")
    report.add_argument("--model", help="Model for feature importance (must be in --models)")
    report.add_argument("--target", choices=("return", "direction", "price", "volatility"), default="return")
    report.add_argument("--horizon", type=int, default=1)
    report.add_argument("--train", type=int, default=252)
    report.add_argument("--test", type=int, default=63)
    report.add_argument("--importance-method", default="auto")
    report.add_argument("--risk-assets", help="Comma-separated assets for portfolio risk/stress sections")
    report.add_argument("--weights")
    report.add_argument("--portfolio-value", type=float, default=100000.0)
    report.add_argument("--output", default=None)
    report.add_argument("--format", choices=("json", "markdown"))
    report.add_argument("--json", action="store_true")
    report.set_defaults(handler=_cmd_report)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"Intelligence command failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
