import secretshield

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import config
from data import anomalies
from data.fetch import download_prices
from data.validate import validate_prices
from database.db import create_tables, save_prices, load_current
from backtesting.pipeline import run_pipeline
from portfolio.metric_formatting import format_metric, format_metric_frame
from research.crosscheck import OptionalDependencyError, check_metrics
from visualisation.plots import plot_overview, plot_detail
from strategies import trend_breakout

RESULTS_DIR = config.BASE_DIR / "results"


def parse_args(argv):
    parser = argparse.ArgumentParser(description="StockForge daily backtest")
    parser.add_argument("--data-dir", type=Path,
                        help="read <TICKER>.csv files (date,open,high,low,close,volume) "
                             "instead of downloading; the database is not touched")
    parser.add_argument("--save-charts", type=Path,
                        help="write overview.png and summary.csv to this folder, open no windows")
    parser.add_argument("--short", action="store_true", help="allow short positions")
    parser.add_argument("--verify-metrics", action="store_true",
                        help="cross-check Sharpe and drawdown with empyrical-reloaded")
    return parser.parse_args(argv)


def load_ticker(ticker, data_dir):
    if data_dir is None:
        raw = download_prices(ticker, config.START_DATE, config.END_DATE)
        if raw.empty:
            return raw
        save_prices(ticker, raw)
        return load_current(ticker, raw)
    path = data_dir / f"{ticker}.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    frame, issues = validate_prices(frame, ticker, provider="csv")
    for message in issues:
        print(f"[data] {ticker}: {message}")
    return frame.loc[config.START_DATE:config.END_DATE]


def print_settings(allow_short):
    print("Settings")
    print(f"  data from {config.START_DATE}, scored from {config.EVAL_START}")
    print(f"  ADX trend {config.ADX_TREND}, ADX range {config.ADX_RANGE}, volatility cap {config.VOL_CAP}")
    print(f"  fee rate {config.FEE_RATE}, starting capital {config.INITIAL_CAPITAL}")
    print(f"  shorting {allow_short}, borrow rate {config.SHORT_BORROW_RATE}")
    print(f"  cash yield {config.CASH_RATE}")


def main(argv=()):
    args = parse_args(list(argv))
    allow_short = args.short or config.ALLOW_SHORT
    show_charts = config.SHOW_CHARTS and args.save_charts is None
    print("StockForge started")
    print("Tickers:", config.TICKERS)
    print_settings(allow_short)
    if args.data_dir is None:
        create_tables()
    if config.SAVE_FILES:
        RESULTS_DIR.mkdir(exist_ok=True)

    results = {}

    for ticker in config.TICKERS:
        print(f"\n=== {ticker} ===")

        prices = load_ticker(ticker, args.data_dir)
        if prices.empty:
            print("No data found, skipping.")
            continue

        out = run_pipeline(prices, config.EVAL_START, config.INITIAL_CAPITAL,
                           config.FEE_RATE, config.SHORT_BORROW_RATE,
                           allow_short=allow_short,
                           strategy_params={"trend_breakout": {
                               "entry_window": 20,
                               "exit_window": 10,
                           }},
                           fill="next_open", strategies=[trend_breakout], gated=False,
                           cash_rate=config.CASH_RATE, asset=ticker)
        result, trades, actions = out["result"], out["trades"], out["actions"]
        results[ticker] = result
        if args.verify_metrics:
            try:
                print(check_metrics(result["equity"]).to_string())
            except OptionalDependencyError as exc:
                print(exc)

        print("\nRegime table (stock = what the stock did on those days)")
        currency = out["summary"]["canonical_report"]["currency"]
        print(format_metric_frame(
            out["regimes"],
            {
                "in_market": "average_exposure",
                "strategy": "total_return",
                "stock": "total_return",
                "fees": "fees_drag",
            },
            currency,
        ))

        print("\nReturn of each strategy before fees")
        for name, value in out["contrib"].items():
            print(f"  {name}: {value:.2%}")

        print("\nTrade statistics")
        print(pd.Series({
            name: format_metric(name, value, currency)
            for name, value in out["stats"].items()
        }).to_string())

        print("\nResults by side (return is per trade)")
        if len(trades):
            side_results = trades.groupby("side")["return"].agg(
                trades="count", avg="mean", best="max", worst="min"
            )
            print(format_metric_frame(
                side_results, {
                    "avg": "total_return",
                    "best": "total_return",
                    "worst": "total_return",
                }, currency,
            ))

        print("\nLast 8 actions")
        print(actions.tail(8).to_string(index=False))

        print("\nYear by year")
        print(format_metric_frame(
            out["yearly"], {"strategy": "total_return", "buy_hold": "total_return"},
            currency,
        ))

        print("\nSummary")
        for name, value in out["summary"].items():
            if name == "canonical_report":
                continue
            print(f"  {name}: {format_metric(name, value, currency)}")

        if show_charts:
            plot_detail(result, ticker, actions)

        if config.SAVE_FILES:
            trades.to_csv(RESULTS_DIR / f"{ticker}_trades.csv", index=False)
            result.to_csv(RESULTS_DIR / f"{ticker}_daily.csv")

    if show_charts and results:
        save_path = RESULTS_DIR / "overview.png" if config.SAVE_FILES else None
        plot_overview(results, save_path)

    if args.save_charts and results:
        args.save_charts.mkdir(parents=True, exist_ok=True)
        plt.close(plot_overview(results, args.save_charts / "overview.png"))
        pd.DataFrame([
            {"ticker": name, "first": frame.index[0].date(), "last": frame.index[-1].date(),
             "strategy_end": round(frame["equity"].iloc[-1], 2),
             "buy_hold_end": round(frame["buy_hold"].iloc[-1], 2)}
            for name, frame in results.items()
        ]).to_csv(args.save_charts / "summary.csv", index=False)

    print(f"\n{anomalies.summary()}")
    if args.save_charts:
        args.save_charts.mkdir(parents=True, exist_ok=True)
        anomalies.to_frame().to_csv(args.save_charts / "data_anomalies.csv", index=False)

    print("\nDone")

    if show_charts and results:
        print("Charts are open. Close the chart windows to end the program.")
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
