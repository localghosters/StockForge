"""End-to-end StockForge research workflow using existing shared interfaces."""

from data.validate import data_quality_report
from backtesting.pipeline import run_pipeline
from research.predictive import (
    FeatureConfig,
    WalkForwardConfig,
    make_features,
    make_targets,
    walk_forward_evaluate,
)
from research.validation import make_research_report, export_research_report


def run_research_workflow(
    prices,
    eval_start,
    capital=100000,
    fee_rate=0.001,
    fill="next_open",
    strategy_params=None,
    execution_assumptions=None,
    asset="selected_asset",
    market=None,
    benchmark_prices=None,
):
    """Connect data quality, features, predictive evaluation, backtest, and reporting."""
    if prices is None or getattr(prices, "empty", True):
        raise ValueError("prices must be a non-empty DataFrame")
    quality = data_quality_report(
        prices,
        requested_start=str(prices.index.min()),
        requested_end=str(prices.index.max()),
        adjusted="auto-adjusted",
    )
    features = make_features(prices, FeatureConfig())
    target = make_targets(prices, horizon=1, kind="return")
    predictive = walk_forward_evaluate(
        features,
        target,
        WalkForwardConfig(train_size=120, test_size=20, expanding=True, embargo=1),
        kind="return",
        model="ridge",
        alpha=1.0,
        horizon=1,
    )
    backtest = run_pipeline(
        prices,
        eval_start,
        capital,
        fee_rate,
        allow_short=False,
        strategy_params=strategy_params,
        fill=fill,
        gated=False,
        asset=asset,
        market=market,
        benchmark_prices=benchmark_prices,
    )
    report = make_research_report(
        strategy_config={"strategy_params": strategy_params or {}, "allow_short": False},
        data_period={"start": str(prices.index.min()), "end": str(prices.index.max()),
                     "backtest_start": str(eval_start)},
        assets=[str(getattr(prices, "ticker", "selected_asset"))],
        execution_assumptions=execution_assumptions or {"fill": fill},
        costs={"fee_rate": fee_rate},
        benchmark={"name": "buy_hold"},
        performance=backtest["summary"],
        risk={
            "max_drawdown": backtest["summary"]["max_drawdown"],
            "sharpe": backtest["summary"]["sharpe"],
        },
        validation={
            "predictive_walk_forward": predictive["aggregate"],
            "fold_count": len(predictive["folds"]),
        },
        robustness={"status": "not promoted automatically"},
        warnings=[
            "Historical predictive and strategy results are not evidence of future profitability.",
            *quality["warnings"],
        ],
    )
    return {
        "data_quality": quality,
        "features": features,
        "target": target,
        "predictive": predictive,
        "backtest": backtest,
        "report": report,
    }


def export_workflow_report(workflow_result, json_path):
    """Export a workflow report to JSON with all retained assumptions."""
    return export_research_report(workflow_result["report"], json_path)
