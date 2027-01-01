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


def tickers_for(universe="etf_assets", extra_tickers=None):
    if universe not in UNIVERSES:
        raise ValueError(f"unknown scorecard universe {universe!r}")
    return list(dict.fromkeys(
        [*UNIVERSES[universe], *(str(t).strip().upper() for t in (extra_tickers or ()) if str(t).strip())]
    ))


def run_scorecard(strategy, universe="etf_assets", start=None, fee=None, borrow=None,
                  progress=None, cash_rate=0.0, extra_tickers=None, strategy_params=None,
                  end=None):
    """Grade one strategy. Returns a dict, or None if no stock could be tested.

    progress is an optional function that receives short status messages. cash_rate is an annual yield on
    uninvested capital; when set, every Sharpe in the result is in excess of it (buy and hold included).
    """
    start = start or config.EVAL_START
    fee = config.FEE_RATE if fee is None else fee
    borrow = config.SHORT_BORROW_RATE if borrow is None else borrow
    make_signal = STRATEGIES[strategy]
    strategy_params = dict(strategy_params or {})
    create_tables()

    nets, stressed, bench, parts = [], [], [], []
    entries = 0

    tested_tickers = tickers_for(universe, extra_tickers)
    for ticker in tested_tickers:
        prices = get_prices(ticker)
        if prices.empty:
            if progress:
                progress(f"  {ticker}: no data, skipped")
            continue
        if strategy_params:
            from optimisation.evaluation import build_signal_series

            signal = build_signal_series(strategy, prices, strategy_params)
            sig = prices.assign(signal=signal)
        else:
            sig = make_signal(prices)
        sig = sig.loc[start:end]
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
    extras = [ticker for ticker in tested_tickers if ticker not in UNIVERSES[universe]]
    universe_label = universe if not extras else f"{universe} + {', '.join(extras)}"
    return {
        "strategy": strategy,
        "universe": universe_label,
        "tickers": tested_tickers,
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
    parser.add_argument("--strategy", default="live_rule", choices=list(STRATEGIES))
    parser.add_argument("--universe", default="etf_assets", choices=list(UNIVERSES))
    parser.add_argument("--ticker", action="append", default=[],
                        help="additional ticker to append to the default nine-ETF basket")
    parser.add_argument("--start", default=config.EVAL_START,
                        help="first day of the out of sample period")
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE,
                        help="annual yield on uninvested cash; Sharpe is then in excess of it")
    args = parser.parse_args(argv)

    result = run_scorecard(args.strategy, args.universe, args.start, cash_rate=args.cash_rate,
                           progress=print, extra_tickers=args.ticker)
    if result is None:
        print("No stocks could be tested.")
        return 1

    print(f"\nScorecard: {result['strategy']}")
    print(f"Assets tested: {result['stocks']}, from {result['start']}, "
          f"next open fills, fee {result['fee']}")
    print("Out of sample only counts if you chose the settings before looking at this period.")
    print_report(result["checks"], result["info"], result["passed"])
    print("\nHow to read this:")
    print("  - The scorecard asks whether a strategy has an absolute edge (Sharpe, luck, consistency). "
          "A trend filter's value is mostly smaller drawdowns; they show above as 'worst fall' but are not graded.")
    print("  - The scorecard uses the default nine-ETF basket; repeat --ticker to add assets.")
    print("  - Passing means worth paper trading, not will make money. Not financial advice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())