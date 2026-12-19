"""Does a rebalance band help? Sweep the band width for the live rule.

    python -m research.band_study                          # asset-class ETFs
    python -m research.band_study SPY QQQ ^NSEI --cash-rate 0.03

The live rule is the 50/100/200 trend vote with a 10% volatility target. With the target
drifting a little every day, "rebalance daily" (band 0, as in every earlier backtest) means
tiny trades every day, which nobody does. A band holds the position until the target has
moved by more than the band. This study runs bands from 0 to 0.30 at 10 and 30 bps costs
(next-open fills, same two periods as research.robustness) and reports the equal-weight
portfolio next to buy & hold.

How to read it: pick the smallest band after which turnover and trade days stop falling
meaningfully, and check that Sharpe and max_dd have not got worse. A bigger band always
trades less but reacts later. Needs network.
"""

import secretshield

import argparse

import numpy as np
import pandas as pd

from data.fetch import download_prices
from portfolio.walkforward import summarize
from research.robustness import ASSET_ETFS, HISTORY_START, PERIODS, run
from strategies import trend_filter
from strategies.selector import build_signal

BANDS = [0.0, 0.05, 0.10, 0.20, 0.30]
COSTS = {"10 bps": 0.001, "30 bps": 0.003}
TARGET_VOL = 0.10


def live_rule(band):
    return lambda p: build_signal(p, strategies=[trend_filter],
                                  params={"trend_filter": {"target_vol": TARGET_VOL, "band": band}})


def main(tickers, cash_rate=0.0):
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
        return 1
    print(f"\nLive rule: 50/100/200 vote, {TARGET_VOL:.0%} vol target; cash yield {cash_rate:.2%}; "
          "next-open fills; Sharpe in excess of cash.")

    rows, bh_rows = [], {}
    for pname, (start, end) in PERIODS.items():
        for cname, fee in COSTS.items():
            for band in BANDS:
                strat, expo, turn, tdays = {}, [], [], []
                for t, prices in data.items():
                    res = run(prices, live_rule(band), start, end, fee, "next_open", cash_rate)
                    if not np.isfinite(res["equity"]).all():
                        print(f"warning: {t} / band {band} / {pname}: equity curve is not finite; skipped")
                        continue
                    years = len(res) / 252
                    strat[t] = res["strategy_return"]
                    bh_rows.setdefault(pname, {})[t] = res["return"]
                    expo.append(res["position"].abs().mean())
                    turn.append(res["trade"].sum() / years)
                    tdays.append((res["trade"] > 1e-9).sum() / years)
                port = pd.DataFrame(strat).mean(axis=1).fillna(0.0)
                s = summarize(port, cash_rate)
                rows.append({"period": pname, "costs": cname, "band": band, **s,
                             "exposure": float(np.mean(expo)), "turnover/yr": float(np.mean(turn)),
                             "trade_days/yr": float(np.mean(tdays))})
    pd.set_option("display.width", 200)
    print("\nEQUAL-WEIGHT PORTFOLIO by band (turnover and trade days are per-ticker averages)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nbuy & hold (equal weight) for comparison:")
    bh = {p: summarize(pd.DataFrame(c).mean(axis=1).fillna(0.0), cash_rate) for p, c in bh_rows.items()}
    print(pd.DataFrame(bh).T.round(3).to_string())
    print("\nRead it like this: choose the smallest band after which turnover and trade_days/yr stop "
          "falling meaningfully, and confirm sharpe and max_dd have not got worse, especially at 30 bps. "
          "Then set LIVE_BAND in config.py to that value. A bigger band always trades less but reacts later.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Does a rebalance band help the live rule?")
    ap.add_argument("tickers", nargs="*", default=ASSET_ETFS)
    ap.add_argument("--cash-rate", type=float, default=0.0)
    a = ap.parse_args()
    raise SystemExit(main(a.tickers, a.cash_rate))
