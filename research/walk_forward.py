"""Walk-forward test of the moving-average trend filter.

    python -m research.walk_forward                        # asset-class ETFs
    python -m research.walk_forward SPY QQQ ^NSEI --cash-rate 0.03
    python -m research.walk_forward --train-years 10 --rolling --step-years 2

Every year the window N (50 to 300 days) is re-chosen using ONLY the data before that year
(best Sharpe, in excess of cash, of an equal-weight portfolio over the training period). That
choice is then applied to the year itself, which it has never seen. Stitching the
out-of-sample years together shows what "re-tune every year" would really have delivered,
next to fixed windows and buy & hold over exactly the same dates.

How to read it: if walk-forward is no better than the fixed 200-day window, re-tuning adds
nothing and the benefit comes from the trend filter itself. If it is worse, tuning to the
past is hurting you (noise chasing). Next-open fills and 10 bps costs throughout. Needs network.
"""
import argparse

import numpy as np
import pandas as pd

import config
from backtesting.engine import run_backtest
from data.fetch import download_prices
from portfolio.robustness import sharpe_diff_ci
from portfolio.walkforward import summarize, walk_forward
from research.lookback_sensitivity import WINDOWS, sma_builder
from research.robustness import ASSET_ETFS, HISTORY_START

FEE = 0.001
FIXED_FOR_COMPARISON = [100, 150, 200, 250]


def portfolio_streams(data, windows, fee, cash_rate):
    """Equal-weight daily returns of the strategy for each window, and of buy & hold.

    Signals are computed on the full history (causal indicators), so nothing here looks ahead.
    The first max(windows) days are dropped so that long windows are not penalised for warm-up.
    """
    per_window, bh_cols = {}, {}
    for n in windows:
        cols = {}
        for t, prices in data.items():
            res = run_backtest(sma_builder(n)(prices), config.INITIAL_CAPITAL, fee,
                               config.SHORT_BORROW_RATE, "next_open", cash_rate)
            if not np.isfinite(res["equity"]).all():
                print(f"warning: {t} / {n}-day: equity curve is not finite (bad price data?); skipped")
                continue
            cols[t] = res["strategy_return"]
            bh_cols[t] = res["return"]
        per_window[n] = pd.DataFrame(cols).mean(axis=1)
    bh = pd.DataFrame(bh_cols).mean(axis=1)
    idx = bh.index[max(windows):]
    return ({n: s.reindex(idx).fillna(0.0) for n, s in per_window.items()}, bh.reindex(idx).fillna(0.0))


def main(tickers, cash_rate=0.0, min_train_years=8, step_years=1, rolling=False):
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

    streams, bh = portfolio_streams(data, WINDOWS, FEE, cash_rate)
    kind = f"rolling {min_train_years}-year" if rolling else f"expanding (at least {min_train_years} years)"
    print(f"\nCash yield {cash_rate:.2%} a year (Sharpe in excess of it); next-open fills, 10 bps costs.")
    print(f"Training window: {kind}; re-chosen every {step_years} year(s); windows tried: {WINDOWS}")
    try:
        wf = walk_forward(streams, min_train_years, step_years, rolling, rf=cash_rate)
    except ValueError as e:
        print(f"\ncannot run: {e}")
        return 1

    pd.set_option("display.width", 200)
    print("\nWINDOW CHOSEN EACH PERIOD (using only earlier data)")
    print(wf["choices"].round(3).to_string(index=False))
    counts = wf["choices"]["chosen"].value_counts().sort_index()
    print("\ntimes chosen:", ", ".join(f"{n}d x{c}" for n, c in counts.items()))

    oos = wf["oos"]
    idx = oos.index
    rows = [("walk-forward (re-chosen)", summarize(oos["wf_return"], cash_rate))]
    rows += [(f"fixed {n}-day", summarize(streams[n].reindex(idx), cash_rate)) for n in FIXED_FOR_COMPARISON if n in streams]
    rows.append(("buy & hold", summarize(bh.reindex(idx), cash_rate)))
    table = pd.DataFrame({name: s for name, s in rows}).T
    print(f"\nOUT-OF-SAMPLE COMPARISON, {idx[0].date()} to {idx[-1].date()} (same dates for every row)")
    print(table.round(3).to_string())

    d = cash_rate / 252
    print("\nPAIRED BOOTSTRAP OF THE SHARPE DIFFERENCE (an interval containing 0 means: cannot tell)")
    out = []
    wf_ret = oos["wf_return"] - d
    for name, other in (("fixed 200-day", streams.get(200)), ("buy & hold", bh)):
        if other is None:
            continue
        point, lo, hi = sharpe_diff_ci(wf_ret, other.reindex(idx).fillna(0.0) - d)
        out.append({"walk-forward minus": name, "difference": point, "95% interval": f"[{lo:.2f}, {hi:.2f}]"})
    print(pd.DataFrame(out).round(3).to_string(index=False))

    print("\nRead it like this: if walk-forward is not clearly better than the fixed 200-day window, "
          "re-tuning adds nothing and the benefit is the trend filter itself; if it is worse, tuning "
          "to the past is chasing noise. Compare max_dd with buy & hold: that is the part the "
          "earlier studies found to be real. One history, so treat the result as evidence, not proof.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Walk-forward test of the moving-average trend filter.")
    ap.add_argument("tickers", nargs="*", default=ASSET_ETFS)
    ap.add_argument("--cash-rate", type=float, default=0.0, help="annual yield on uninvested cash")
    ap.add_argument("--train-years", type=int, default=8, help="years of history before the first test year")
    ap.add_argument("--step-years", type=int, default=1, help="re-choose the window every this many years")
    ap.add_argument("--rolling", action="store_true", help="use a rolling training window instead of an expanding one")
    a = ap.parse_args()
    raise SystemExit(main(a.tickers, a.cash_rate, a.train_years, a.step_years, a.rolling))
