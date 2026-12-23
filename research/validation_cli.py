"""CLI entry point for chronological strategy validation and research reports."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from backtesting.pipeline import run_pipeline
from data.fetch import download_prices
from research.validation import (
    WalkForwardStrategyConfig,
    make_research_report,
    render_research_report_markdown,
    walk_forward_strategy_validation,
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Chronologically validate a trend-breakout parameter grid and export a research report."
    )
    parser.add_argument("tickers", nargs="*", default=["SPY"])
    parser.add_argument("--train-size", type=int, default=252)
    parser.add_argument("--validation-size", type=int, default=63)
    parser.add_argument("--test-size", type=int, default=63)
    parser.add_argument("--step-size", type=int, default=63)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--entry-windows", default="10,20,30")
    parser.add_argument("--exit-window", type=int, default=10)
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--start", default=(date.today() - timedelta(days=365 * 8)).isoformat())
    parser.add_argument("--end", default=None)
    parser.add_argument("--json", default="results/research_validation.json")
    parser.add_argument("--markdown", default="results/research_validation.md")
    args = parser.parse_args(argv)

    try:
        entry_windows = [int(value.strip()) for value in args.entry_windows.split(",") if value.strip()]
    except ValueError:
        parser.error("--entry-windows must be a comma-separated list of integers")
    if not entry_windows:
        parser.error("--entry-windows must contain at least one integer")

    reports = []
    for ticker in args.tickers:
        prices = download_prices(ticker, args.start, args.end)
        if prices.empty:
            print(f"[validation] {ticker}: no usable price data")
            continue
        config = WalkForwardStrategyConfig(
            train_size=args.train_size,
            validation_size=args.validation_size,
            test_size=args.test_size,
            step_size=args.step_size,
            expanding=not args.rolling,
        )
        parameter_grid = [
            {"trend_breakout": {"entry_window": window, "exit_window": args.exit_window}}
            for window in entry_windows
        ]

        def evaluate(period, params):
            frame = prices.loc[:period[-1]]
            if len(period):
                frame = frame.loc[period[0]:period[-1]]
            if len(frame) < 2:
                return {"sharpe": float("-inf"), "return": 0.0}
            out = run_pipeline(
                frame,
                frame.index[0].isoformat(),
                100000,
                args.fee_rate,
                allow_short=False,
                strategy_params=params,
                gated=False,
            )
            summary = out["summary"]
            return {"sharpe": summary["sharpe"], "return": summary["total_return"],
                    "max_drawdown": summary["max_drawdown"]}

        def benchmark(period):
            frame = prices.loc[period[0]:period[-1]]
            out = run_pipeline(
                frame,
                frame.index[0].isoformat(),
                100000,
                args.fee_rate,
                allow_short=False,
                strategy_params={"trend_breakout": {"entry_window": 200, "exit_window": args.exit_window}},
                gated=False,
            )
            return {"return": out["summary"]["total_return"], "sharpe": out["summary"]["sharpe"]}

        validation = walk_forward_strategy_validation(
            prices.index,
            config,
            parameter_grid,
            evaluate,
            evaluate,
            benchmark,
        )
        report = make_research_report(
            strategy_config={"strategy": "trend_breakout", "entry_windows": entry_windows,
                             "exit_window": args.exit_window},
            data_period={"start": str(prices.index[0].date()), "end": str(prices.index[-1].date())},
            assets=[ticker],
            execution_assumptions={"fill": "close", "liquidity": "not explicitly constrained"},
            costs={"fee_rate": args.fee_rate},
            benchmark={"name": "fixed 200/exit breakout"},
            performance={"aggregate": validation["aggregate"]},
            risk={"fold_results": [fold["risk_metrics"] for fold in validation["folds"]]},
            validation=validation,
            robustness={"parameter_sensitivity": entry_windows},
            warnings=["Historical validation can overstate robustness; this report does not establish profitability."],
        )
        reports.append(report)

    if not reports:
        print("[validation] no report generated")
        return 1

    combined = reports[0] if len(reports) == 1 else {
        "assets": [report["assets"][0] for report in reports],
        "reports": reports,
        "limitations": ["Historical and simulated results are not evidence of future profitability."],
    }
    json_path = Path(args.json)
    markdown_path = Path(args.markdown)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(combined, indent=2, sort_keys=True, default=str) + "\n")
    markdown_path.write_text(
        "\n\n".join(render_research_report_markdown(report) for report in reports)
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
