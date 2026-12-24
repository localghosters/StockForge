"""CLI for historical profit-activated stop simulations."""

import argparse

from data.fetch import download_prices
from backtesting.engine import run_backtest
from portfolio.stops import ProfitActivatedStopConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate a profit-activated trailing stop")
    parser.add_argument("ticker", nargs="?", default="SPY")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--activation", type=float, default=0.05)
    parser.add_argument("--trail", type=float, default=0.03)
    parser.add_argument("--min-distance", type=float, default=0.01)
    parser.add_argument("--max-distance", type=float, default=0.20)
    parser.add_argument("--method", choices=("fixed", "atr", "rolling_volatility"), default="fixed")
    parser.add_argument("--execution", choices=("close", "ohlc"), default="close")
    parser.add_argument("--fee-rate", type=float, default=0.001)
    parser.add_argument("--capital", type=float, default=100_000)
    args = parser.parse_args(argv)

    try:
        config = ProfitActivatedStopConfig(
            activation_threshold=args.activation,
            trail_method=args.method,
            trail_percent=args.trail,
            minimum_distance=args.min_distance,
            maximum_distance=args.max_distance,
            execution=args.execution,
        )
    except ValueError as exc:
        print(f"Risk research failed: {exc}")
        return 1
    prices = download_prices(args.ticker, args.start)
    if prices.empty:
        print(f"Risk research failed: no price history for {args.ticker}")
        return 1
    fill = "next_open" if args.execution == "ohlc" else "close"
    try:
        result = run_backtest(
            prices.assign(signal=1.0),
            initial_capital=args.capital,
            fee_rate=args.fee_rate,
            fill=fill,
            profit_stop=config,
        )
    except ValueError as exc:
        print(f"Risk research failed: {exc}")
        return 1

    exit_rows = result.loc[result["stop_exit"]]
    drawdown = result["equity"] / result["equity"].cummax() - 1
    print(f"Ticker: {args.ticker}")
    print(f"Period: {result.index[0].date()} to {result.index[-1].date()}")
    fill_label = "next close" if fill == "close" else "next open"
    print(f"Execution: {args.execution}; fill model: {fill_label}; fee: {args.fee_rate:.3%}")
    print(f"Activation: {config.activation_threshold:.2%}; distance method: {config.trail_method}")
    print(f"Ending equity: {result['equity'].iloc[-1]:.2f}")
    print(f"Total return: {result['equity'].iloc[-1] / args.capital - 1:.2%}")
    print(f"Maximum drawdown: {drawdown.min():.2%}")
    print(f"Stop exits: {len(exit_rows)}; ambiguous OHLC bars: {int(result['stop_ambiguous'].sum())}")
    if len(exit_rows):
        print(exit_rows[["stop_exit_price", "stop_level", "stop_event"]].to_string())
    print("Historical simulation only; stops do not eliminate loss or guarantee execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
