"""Is the 200-day filter a lucky parameter? Sweep the moving-average window.

    python -m research.lookback_sensitivity                       # asset-class ETFs
    python -m research.lookback_sensitivity SPY QQQ ^NSEI         # your own tickers
    python -m research.lookback_sensitivity --cash-rate 0.03      # strategy earns 3%/yr on cash

Runs "close > N-day moving average" for several N with next-open fills and 10 bps costs,
over the same two periods as research.robustness. Nothing is tuned.

How to read it: look for a broad PLATEAU, where neighbouring windows give similar results.
If only one window (say 200) looks good and its neighbours don't, the result is fragile
and probably luck. Needs network.
"""

import secretshield

import sys

import numpy as np
import pandas as pd

from data.fetch import download_prices
from portfolio.metrics import max_drawdown, sharpe_ratio
from research.robustness import ASSET_ETFS, HISTORY_START, PERIODS, row, run

WINDOWS = [50, 75, 100, 125, 150, 175, 200, 250, 300]
FEE = 0.001


def sma_builder(n):
    return lambda p: p.assign(signal=(p["close"] > p["close"].rolling(n).mean()).astype(float))


def main(tickers, cash_rate=0.0):
    print(f"Cash yield assumed for the strategy: {cash_rate:.2%} a year; Sharpe is in excess of it. "
          "Next-open fills, 10 bps costs.")
    data = {}
    for t in tickers:
        df = download_prices(t, HISTORY_START, None)
        if len(df) > 1000:
            data[t] = df
            print(f"[data] {t}: {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} bars)")
        else:
            print(f"skipping {t}: not enough data")
    if not data:
        print("no usable tickers")
        return

    per_ticker, streams = [], {}
    for n in WINDOWS:
        for pname, (start, end) in PERIODS.items():
            for t, prices in data.items():
                res = run(prices, sma_builder(n), start, end, FEE, "next_open", cash_rate)
                if not np.isfinite(res["equity"]).all():
                    print(f"warning: {t} / {n}-day / {pname}: equity curve is not finite; skipped")
                    continue
                per_ticker.append({"window": n, "period": pname, "ticker": t, **row(res, cash_rate)})
                streams.setdefault((n, pname), []).append((res["strategy_return"], res["return"]))
    table = pd.DataFrame(per_ticker)

    pd.set_option("display.width", 200)
    print("\nAVERAGE ACROSS TICKERS by moving-average window")
    cols = ["annual", "sharpe", "max_dd", "exposure", "turnover/yr", "bh_annual", "bh_sharpe", "bh_dd"]
    print(table.groupby(["period", "window"], sort=False)[cols].mean().round(3).to_string())

    print("\nEQUAL-WEIGHT PORTFOLIO by window (strategy vs buy & hold)")
    out = []
    for (n, pname), parts in streams.items():
        strat = pd.concat([p[0] for p in parts], axis=1, sort=True).mean(axis=1).fillna(0)
        bh = pd.concat([p[1] for p in parts], axis=1, sort=True).mean(axis=1).fillna(0)
        for label, r in (("strategy", strat), ("buy&hold", bh)):
            eq = (1 + r).cumprod()
            out.append({"period": pname, "window": n, "what": label,
                        "annual": eq.iloc[-1] ** (252 / len(eq)) - 1,
                        "sharpe": sharpe_ratio(r, cash_rate), "max_dd": max_drawdown(eq)})
    port = pd.DataFrame(out)
    strat_rows = port[port["what"] == "strategy"].drop(columns="what")
    print(strat_rows.round(3).to_string(index=False))
    bh_rows = port[port["what"] == "buy&hold"].drop_duplicates(subset="period").drop(columns=["what", "window"])
    print("\nbuy & hold for comparison:")
    print(bh_rows.round(3).to_string(index=False))

    print("\nRead it like this: a trustworthy setting sits on a plateau. Compare the sharpe and max_dd "
          "columns across neighbouring windows (e.g. 150, 175, 200, 250). If 200 is much better than "
          "its neighbours, treat it as luck. Short windows trade more (see turnover/yr), so costs "
          "matter more there.")


if __name__ == "__main__":
    args = sys.argv[1:]
    cash = 0.0
    if "--cash-rate" in args:
        i = args.index("--cash-rate")
        cash = float(args[i + 1])
        del args[i:i + 2]
    main(args or ASSET_ETFS, cash)
