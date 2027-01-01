import secretshield

import argparse
import pandas as pd
import config
from data.fetch import download_prices
from data.universe import UNIVERSES
from database.db import create_tables, load_prices, save_prices
from backtesting.engine import run_backtest
from strategies.registry import STRATEGIES
from portfolio.scorecard import grade, print_report, count_entries


def get_prices(ticker):
    df = load_prices(ticker)
    if df.empty:
        raw = download_prices(ticker, config.START_DATE, config.END_DATE)
        if raw.empty:
            return raw
        save_prices(ticker, raw)
        df = load_prices(ticker)
    return df


def tickers_for(universe):
    return config.TICKERS if universe == "config" else UNIVERSES[universe]


def run_scorecard(strategy, universe="us_small", start=None, fee=None, borrow=None, progress=None, cash_rate=0.0):
    """Grade one strategy. Returns a dict, or None if no stock could be tested.

    progress is an optional function that receives short status messages. cash_rate is an annual yield on
    uninvested capital; when set, every Sharpe in the result is in excess of it (buy and hold included).
    """
    start = start or config.EVAL_START
    fee = config.FEE_RATE if fee is None else fee
    borrow = config.SHORT_BORROW_RATE if borrow is None else borrow
    make_signal = STRATEGIES[strategy]
    create_tables()

    nets, stressed, bench, parts = [], [], [], []
    entries = 0

    for ticker in tickers_for(universe):
        prices = get_prices(ticker)
        if prices.empty:
            if progress:
                progress(f"  {ticker}: no data, skipped")
            continue
        sig = make_signal(prices).loc[start:]
        if len(sig) < 120:
            if progress:
                progress(f"  {ticker}: too little data in this period, skipped")
            continue

        base = run_backtest(sig, config.INITIAL_CAPITAL, fee, borrow, fill="next_open", cash_rate=cash_rate)
        double = run_backtest(sig, config.INITIAL_CAPITAL, fee * 2, borrow, fill="next_open", cash_rate=cash_rate)
        asset_return = sig["close"].pct_change()

        nets.append(base["strategy_return"].fillna(0))
        stressed.append(double["strategy_return"].fillna(0))
        bench.append(asset_return.fillna(0))
        # Pass the prices so the random-timing baseline uses the same next-open timing
        # and costs as the real backtest.
        parts.append((base["position"], sig[["open", "close"]].reindex(base.index)))
        entries += count_entries(base["position"])

    if not nets:
        return None

    net = pd.concat(nets, axis=1).mean(axis=1)
    stress = pd.concat(stressed, axis=1).mean(axis=1)
    buy_hold = pd.concat(bench, axis=1).mean(axis=1)

    checks, info, passed, values = grade(net, buy_hold, entries, stress, parts, fee, cash_rate)
    if cash_rate:
        info.insert(0, ("Cash yield", f"{cash_rate:.2%} (Sharpe is in excess of it)"))
    return {
        "strategy": strategy,
        "universe": universe,
        "start": start,
        "fee": fee,
        "cash_rate": cash_rate,
        "stocks": len(nets),
        "checks": checks,
        "info": info,
        "values": values,
        "passed": passed,
        "total": len(checks),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Grade a strategy with the scorecard")
    parser.add_argument("--strategy", default="regime_long", choices=list(STRATEGIES))
    parser.add_argument("--universe", default="us_small",
                        choices=list(UNIVERSES) + ["config"])
    parser.add_argument("--start", default=config.EVAL_START,
                        help="first day of the out of sample period")
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE,
                        help="annual yield on uninvested cash; Sharpe is then in excess of it")
    args = parser.parse_args(argv)

    result = run_scorecard(args.strategy, args.universe, args.start, cash_rate=args.cash_rate, progress=print)
    if result is None:
        print("No stocks could be tested.")
        return 1

    print(f"\nScorecard: {result['strategy']}")
    print(f"Stocks tested: {result['stocks']}, from {result['start']}, "
          f"next open fills, fee {result['fee']}")
    print("Out of sample only counts if you chose the settings before looking at this period.")
    print_report(result["checks"], result["info"], result["passed"])
    print("\nHow to read this:")
    print("  - The scorecard asks whether a strategy has an absolute edge (Sharpe, luck, consistency). "
          "A trend filter's value is mostly smaller drawdowns; they show above as 'worst fall' but are not graded.")
    print("  - The us_* stock lists are today's large companies, picked with hindsight, which flatters every "
          "strategy and buy and hold. Use --universe etf_assets for diversified asset classes.")
    print("  - Passing means worth paper trading, not will make money. Not financial advice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())