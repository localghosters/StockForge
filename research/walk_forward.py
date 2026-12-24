"""Walk-forward test of the trend filter.

    python -m research.walk_forward                              # moving-average window, asset-class ETFs
    python -m research.walk_forward SPY QQQ ^NSEI --cash-rate 0.03
    python -m research.walk_forward --rule vote                  # the rule `signals` actually uses
    python -m research.walk_forward --train-years 10 --rolling --step-years 2

Every year the rule is re-chosen using ONLY the data before that year (best Sharpe, in excess of
cash, of an equal-weight portfolio over the training period). That choice is then applied to the
year itself, which it has never seen. Stitching the out-of-sample years together shows what
"re-tune every year" would really have delivered, next to fixed rules and buy & hold over exactly
the same dates.

--rule sma   chooses the window of "close above the N-day average" (N from 50 to 300 days).
--rule vote  chooses among 12 trend-vote rules: 4 lookback sets x {no, 10%, 15%} volatility target,
             including the live rule (50/100/200 vote with the configured LIVE_VOL_TARGET).

How to read it: if walk-forward is no better than the fixed reference rule, re-tuning adds
nothing and the benefit comes from the trend filter itself. If it is worse, tuning to the past is
chasing noise. Next-open fills and 10 bps costs throughout. Needs network.
"""

import secretshield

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
from strategies import trend_filter
from strategies.selector import build_signal

FEE = 0.001
SMA_FIXED = [100, 150, 200, 250]
SMA_REFERENCE = 200

LOOKBACK_SETS = {"30/60/120": (30, 60, 120), "50/100/200": (50, 100, 200),
                 "100/150/200": (100, 150, 200), "50/100/150/200/250": (50, 100, 150, 200, 250)}
VOL_TARGETS = {"no vt": None, "vt10": 0.10, "vt15": 0.15}
LIVE_VOL_LABEL = "no vt" if not config.LIVE_VOL_TARGET else f"vt{int(round(config.LIVE_VOL_TARGET * 100))}"
LIVE_LABEL = f"50/100/200 {LIVE_VOL_LABEL}"
VOTE_FIXED = [LIVE_LABEL, "50/100/200 no vt", "100/150/200 vt10"]


def sma_candidates():
    """{label: (builder, warm-up days)} for every moving-average window."""
    return {n: (sma_builder(n), n) for n in WINDOWS}


def vote_candidates():
    """{label: (builder, warm-up days)} for every lookback set x volatility target."""
    out = {}
    for lname, lookbacks in LOOKBACK_SETS.items():
        for vname, vt in VOL_TARGETS.items():
            def builder(p, lookbacks=lookbacks, vt=vt):
                return build_signal(p, strategies=[trend_filter],
                                    params={"trend_filter": {"lookbacks": lookbacks, "target_vol": vt}})
            out[f"{lname} {vname}"] = (builder, max(lookbacks))
    return out


def portfolio_streams(data, candidates, fee, cash_rate):
    """Equal-weight daily returns of every candidate rule, and of buy & hold.

    Signals are computed on the full history (causal indicators), so nothing here looks ahead.
    The first max(warm-up) days are dropped so that long lookbacks are not penalised for warm-up.
    """
    per_rule, bh_cols = {}, {}
    for label, (builder, _) in candidates.items():
        cols = {}
        for t, prices in data.items():
            res = run_backtest(builder(prices), config.INITIAL_CAPITAL, fee,
                               config.SHORT_BORROW_RATE, "next_open", cash_rate)
            if not np.isfinite(res["equity"]).all():
                print(f"warning: {t} / {label}: equity curve is not finite (bad price data?); skipped")
                continue
            cols[t] = res["strategy_return"]
            bh_cols[t] = res["return"]
        per_rule[label] = pd.DataFrame(cols).mean(axis=1)
    bh = pd.DataFrame(bh_cols).mean(axis=1)
    idx = bh.index[max(w for _, w in candidates.values()):]
    return ({k: s.reindex(idx).fillna(0.0) for k, s in per_rule.items()}, bh.reindex(idx).fillna(0.0))


def main(tickers, cash_rate=0.0, min_train_years=8, step_years=1, rolling=False, rule="sma"):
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

    candidates = sma_candidates() if rule == "sma" else vote_candidates()
    fixed = SMA_FIXED if rule == "sma" else VOTE_FIXED
    reference = SMA_REFERENCE if rule == "sma" else LIVE_LABEL
    show = (lambda x: f"{x}-day") if rule == "sma" else (lambda x: str(x))

    streams, bh = portfolio_streams(data, candidates, FEE, cash_rate)
    kind = f"rolling {min_train_years}-year" if rolling else f"expanding (at least {min_train_years} years)"
    print(f"\nCash yield {cash_rate:.2%} a year (Sharpe in excess of it); next-open fills, 10 bps costs.")
    print(f"Training window: {kind}; re-chosen every {step_years} year(s); rule family: {rule}; "
          f"{len(candidates)} candidates: {list(candidates)}")
    try:
        wf = walk_forward(streams, min_train_years, step_years, rolling, rf=cash_rate)
    except ValueError as e:
        print(f"\ncannot run: {e}")
        return 1

    pd.set_option("display.width", 200)
    print("\nRULE CHOSEN EACH PERIOD (using only earlier data)")
    print(wf["choices"].round(3).to_string(index=False))
    counts = wf["choices"]["chosen"].value_counts().sort_index()
    print("\ntimes chosen:", ", ".join(f"{show(n)} x{c}" for n, c in counts.items()))

    oos = wf["oos"]
    idx = oos.index
    rows = [("walk-forward (re-chosen)", summarize(oos["wf_return"], cash_rate))]
    rows += [(f"fixed {show(n)}", summarize(streams[n].reindex(idx), cash_rate)) for n in fixed if n in streams]
    rows.append(("buy & hold", summarize(bh.reindex(idx), cash_rate)))
    table = pd.DataFrame({name: s for name, s in rows}).T
    print(f"\nOUT-OF-SAMPLE COMPARISON, {idx[0].date()} to {idx[-1].date()} (same dates for every row)")
    print(table.round(3).to_string())

    d = cash_rate / 252
    print("\nPAIRED BOOTSTRAP OF THE SHARPE DIFFERENCE (an interval containing 0 means: cannot tell)")
    out = []
    wf_ret = oos["wf_return"] - d
    for name, other in ((f"fixed {show(reference)}", streams.get(reference)), ("buy & hold", bh)):
        if other is None:
            continue
        point, lo, hi = sharpe_diff_ci(wf_ret, other.reindex(idx).fillna(0.0) - d)
        out.append({"walk-forward minus": name, "difference": point, "95% interval": f"[{lo:.2f}, {hi:.2f}]"})
    print(pd.DataFrame(out).round(3).to_string(index=False))

    print("\nRead it like this: if walk-forward is not clearly better than the fixed reference rule, "
          "re-tuning adds nothing and the benefit is the trend filter itself; if it is worse, tuning "
          "to the past is chasing noise. Compare max_dd with buy & hold: that is the part the "
          "earlier studies found to be real. One history, so treat the result as evidence, not proof.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Walk-forward test of the trend filter.")
    ap.add_argument("tickers", nargs="*", default=ASSET_ETFS)
    ap.add_argument("--rule", choices=["sma", "vote"], default="sma",
                    help="sma: choose the moving-average window; vote: choose among the 50/100/200-style vote rules")
    ap.add_argument("--cash-rate", type=float, default=0.0, help="annual yield on uninvested cash")
    ap.add_argument("--train-years", type=int, default=8, help="years of history before the first test year")
    ap.add_argument("--step-years", type=int, default=1, help="re-choose the rule every this many years")
    ap.add_argument("--rolling", action="store_true", help="use a rolling training window instead of an expanding one")
    a = ap.parse_args()
    raise SystemExit(main(a.tickers, a.cash_rate, a.train_years, a.step_years, a.rolling, a.rule))
