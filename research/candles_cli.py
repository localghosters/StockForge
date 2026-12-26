"""Backtest candles from Alpaca or a CSV file.

    python -m research.candles_cli SPY --timeframe 1h --start 2026-01-01
"""

import argparse

import pandas as pd

from backtesting.intraday import backtest_candles
from data.alpaca import FEEDS, AlpacaProvider
from data.providers import DataProviderError
from data.timeframes import TIMEFRAMES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("symbol")
    parser.add_argument("--timeframe", choices=tuple(TIMEFRAMES), default="1h")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--start", help="first date to request from Alpaca")
    source.add_argument("--csv", help="file with timestamp,open,high,low,close,volume "
                                      "already at --timeframe")
    parser.add_argument("--feed", choices=FEEDS, default="iex")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--allow-gaps", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.csv:
            frame = pd.read_csv(args.csv, parse_dates=["timestamp"], index_col="timestamp")
        else:
            response = AlpacaProvider(feed=args.feed).fetch_bars(
                args.symbol, args.timeframe, args.start)
            dropped = response.metadata["dropped_candles"]
            if dropped and not args.allow_gaps:
                parser.error(f"{dropped} candles were dropped; add --allow-gaps to run anyway")
            frame = response.frame
        result, summary, matched = backtest_candles(
            frame, args.timeframe, args.symbol.upper(), allow_short=args.short)
    except (DataProviderError, OSError, ValueError) as exc:
        parser.error(str(exc))
    for name, equity in (("Strategy", result["equity"]), ("Buy & Hold", result["buy_hold"]),
                         ("Exposure-matched", matched)):
        print(f"{name}: {equity.iloc[-1] / equity.iloc[0] - 1:.2%}")
    print(f"Sharpe {summary['sharpe_ratio']}, trades {summary['completed_trade_count']}")


if __name__ == "__main__":
    main()
