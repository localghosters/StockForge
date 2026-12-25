"""Per-ticker walk-forward comparison of registered strategies.

    python -m research.strategy_selection [TICKERS...]
    python stockforge.py select [TICKERS...] --train-years 8

Each ticker is selected independently. Annual choices use only prior data and must
match or beat that ticker's buy-and-hold maximum drawdown on the training window.
"""

import argparse

import numpy as np
import pandas as pd

import config
from backtesting.engine import run_backtest
from portfolio.walkforward import summarize, walk_forward
from strategies.registry import STRATEGIES


def evaluate_ticker(prices, initial_capital, fee_rate, borrow_rate, fill, cash_rate,
                    min_train_years, step_years, rolling=False, strategies=None):
    strategies = STRATEGIES if strategies is None else strategies
    if "buy_and_hold" not in strategies:
        raise ValueError("strategy candidates must include 'buy_and_hold' as the drawdown benchmark")

    streams, positions = {}, {}
    for name, builder in strategies.items():
        result = run_backtest(
            builder(prices), initial_capital, fee_rate, borrow_rate, fill, cash_rate,
        )
        returns = result["strategy_return"].fillna(0.0).astype(float)
        if not np.isfinite(returns.to_numpy()).all():
            raise ValueError(f"{name}: backtest returns contain non-finite values")
        streams[name] = returns
        positions[name] = result["position"].astype(float)

    selection = walk_forward(
        streams,
        min_train_years=min_train_years,
        step_years=step_years,
        rolling=rolling,
        rf=cash_rate,
        drawdown_guardrail="buy_and_hold",
    )
    return {"selection": selection, "streams": streams, "positions": positions}


def _performance_table(evaluation, cash_rate):
    selection = evaluation["selection"]
    oos = selection["oos"]
    frame = selection["frame"]
    positions = evaluation["positions"]
    selected_exposure = np.mean([
        abs(float(positions[name].loc[date]))
        for date, name in oos["chosen"].items()
    ])
    rows = [{
        "strategy": "walk-forward selection",
        **summarize(oos["wf_return"], cash_rate),
        "exposure": selected_exposure,
    }]
    for name in frame.columns:
        rows.append({
            "strategy": name,
            **summarize(frame[name], cash_rate),
            "exposure": float(positions[name].reindex(frame.index).abs().mean()),
        })
    return pd.DataFrame(rows).set_index("strategy")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Select a strategy independently for each ticker using walk-forward tests."
    )
    parser.add_argument("tickers", nargs="*", default=config.TICKERS)
    parser.add_argument("--start", default=config.START_DATE)
    parser.add_argument("--end", default=config.END_DATE)
    parser.add_argument("--train-years", type=int, default=8)
    parser.add_argument("--step-years", type=int, default=1)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--fee-rate", type=float, default=config.FEE_RATE)
    parser.add_argument("--borrow-rate", type=float, default=config.SHORT_BORROW_RATE)
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE)
    parser.add_argument("--fill", choices=["next_open", "close"], default="next_open")
    args = parser.parse_args(argv)

    from data.fetch import download_prices

    results = 0
    mode = f"rolling {args.train_years}-year" if args.rolling else "expanding"
    print(
        "Per-ticker annual walk-forward selection; "
        f"{mode} training, Sharpe ranking with a buy-and-hold drawdown guardrail."
    )
    print(
        f"Fill: {args.fill}; fee: {args.fee_rate:.3%}; borrow: {args.borrow_rate:.2%}; "
        f"cash yield: {args.cash_rate:.2%}."
    )

    for ticker in args.tickers:
        prices = download_prices(ticker, args.start, args.end)
        if prices.empty:
            print(f"\n[{ticker}] no usable price data; skipped")
            continue
        if prices.index[0].year + args.train_years > prices.index[-1].year:
            print(
                f"\n[{ticker}] not enough history for {args.train_years} training years "
                "and an out-of-sample period; skipped"
            )
            continue

        evaluation = evaluate_ticker(
            prices,
            config.INITIAL_CAPITAL,
            args.fee_rate,
            args.borrow_rate,
            args.fill,
            args.cash_rate,
            args.train_years,
            args.step_years,
            rolling=args.rolling,
        )
        selection = evaluation["selection"]
        print(f"\n[{ticker}] {prices.index[0].date()} to {prices.index[-1].date()}")
        print("Annual rule choices (each choice uses only earlier data):")
        print(selection["choices"].round(3).to_string(index=False))
        print("Out-of-sample performance (annual return, Sharpe, max drawdown, exposure):")
        print(_performance_table(evaluation, args.cash_rate).round(3).to_string())
        results += 1

    if not results:
        print("\nNo ticker had enough usable data to evaluate.")
        return 1
    print(
        "\nThe drawdown guardrail is evaluated on training data only; it cannot guarantee "
        "future drawdowns. These historical results are research, not a trading recommendation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
