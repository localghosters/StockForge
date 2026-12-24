import secretshield

import matplotlib.pyplot as plt
import pandas as pd
import config
from data.fetch import download_prices
from database.db import create_tables, save_prices, load_prices
from backtesting.pipeline import run_pipeline
from portfolio.metric_formatting import format_metric, format_metric_frame
from visualisation.plots import plot_overview, plot_detail
from strategies import trend_filter

RESULTS_DIR = config.BASE_DIR / "results"


def print_settings():
    print("Settings")
    print(f"  data from {config.START_DATE}, scored from {config.EVAL_START}")
    print(f"  ADX trend {config.ADX_TREND}, ADX range {config.ADX_RANGE}, volatility cap {config.VOL_CAP}")
    print(f"  fee rate {config.FEE_RATE}, starting capital {config.INITIAL_CAPITAL}")
    print(f"  shorting {config.ALLOW_SHORT}, borrow rate {config.SHORT_BORROW_RATE}")
    print(f"  cash yield {config.CASH_RATE}")


def main():
    print("StockForge started")
    print("Tickers:", config.TICKERS)
    print_settings()
    create_tables()
    if config.SAVE_FILES:
        RESULTS_DIR.mkdir(exist_ok=True)

    results = {}

    for ticker in config.TICKERS:
        print(f"\n=== {ticker} ===")

        raw = download_prices(ticker, config.START_DATE, config.END_DATE)
        if raw.empty:
            print("No data found, skipping.")
            continue
        save_prices(ticker, raw)

        prices = load_prices(ticker)
        out = run_pipeline(prices, config.EVAL_START, config.INITIAL_CAPITAL,
                           config.FEE_RATE, config.SHORT_BORROW_RATE, allow_short=False,
                           strategy_params={"trend_filter": {
                               "lookbacks": config.LIVE_LOOKBACKS,
                               "target_vol": config.LIVE_VOL_TARGET or None,
                               "band": config.LIVE_BAND,
                           }},
                           fill="next_open", strategies=[trend_filter], gated=False,
                           cash_rate=config.CASH_RATE, asset=ticker)
        result, trades, actions = out["result"], out["trades"], out["actions"]
        results[ticker] = result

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

        if config.SHOW_CHARTS and ticker in config.DETAIL_TICKERS:
            plot_detail(result, ticker, actions)

        if config.SAVE_FILES:
            trades.to_csv(RESULTS_DIR / f"{ticker}_trades.csv", index=False)
            result.to_csv(RESULTS_DIR / f"{ticker}_daily.csv")

    if config.SHOW_CHARTS and results:
        save_path = RESULTS_DIR / "overview.png" if config.SAVE_FILES else None
        plot_overview(results, save_path)

    print("\nDone")

    if config.SHOW_CHARTS and results:
        print("Charts are open. Close the chart windows to end the program.")
        plt.show()


if __name__ == "__main__":
    main()
