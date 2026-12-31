"""Paper-trading tracker: how would following your logged signals have done vs buy & hold?

    python -m live.track                      # reads results/signals_log.csv
    python -m live.track --cash-rate 0.03

Timing is realistic: weights decided from the close on a logged `last_date` take effect at
the NEXT session's open (the overnight move is earned by the old weights, open-to-close by
the new ones), and every change in weights pays the fee. Days you did not run the script keep
the previous weights. The benchmark is an equal-weight, daily-rebalanced buy & hold of the
same tickers over the same days.

Not financial advice. A few weeks of results say almost nothing; judge over months.
"""

import secretshield

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

import config
from live.log import read_log
from strategies import trend_filter

LOG = config.BASE_DIR / "results" / "signals_log.csv"
MIN_DAYS_TO_JUDGE = 60


def target_schedule(log_df):
    """Target weights by signal date (rows) and ticker (columns).

    If a (ticker, date) pair was logged more than once the latest run wins. A ticker missing on
    a later date keeps its previous weight.
    """
    df = log_df.sort_values("run_date").drop_duplicates(["ticker", "last_date"], keep="last")
    wide = df.pivot(index="last_date", columns="ticker", values="weight").sort_index()
    return wide.ffill().fillna(0.0)


def simulate(targets, prices, fee_rate=0.001, cash_rate=0.0):
    """Daily results of following `targets`, plus the buy & hold benchmark.

    targets: DataFrame from target_schedule. prices: {ticker: DataFrame with open and close}.
    Returns a DataFrame indexed by trading day.
    """
    tickers = [t for t in targets.columns if t in prices]
    if not tickers:
        raise ValueError("none of the logged tickers has price data")
    targets = targets[tickers]
    opens = pd.DataFrame({t: prices[t]["open"] for t in tickers}).sort_index()
    closes = pd.DataFrame({t: prices[t]["close"] for t in tickers}).sort_index()
    closes_ff = closes.ffill()                       # a ticker's holiday leaves its price flat

    days = closes.dropna(how="all").index
    days = days[days > targets.index[0]]
    if len(days) == 0:
        raise ValueError("no price data after the first logged signal yet; try again after the next session")

    # A signal made at the close of day s takes effect on the first trading day after s.
    eff = pd.DataFrame(np.nan, index=days, columns=tickers)
    for s, row in targets.iterrows():
        pos = days.searchsorted(s, side="right")
        if pos < len(days):
            eff.iloc[pos] = row.values
    w_new = eff.ffill().fillna(0.0)
    w_old = w_new.shift(1).fillna(0.0)

    overnight = (opens.reindex(days) / closes_ff.shift(1).reindex(days) - 1).fillna(0.0)
    intraday = (closes.reindex(days) / opens.reindex(days) - 1).fillna(0.0)
    gross = (1 + (w_old * overnight).sum(axis=1)) * (1 + (w_new * intraday).sum(axis=1)) - 1
    turnover = (w_new - w_old).abs().sum(axis=1)
    old_cash = (1 - w_old.sum(axis=1)).clip(lower=0)
    new_cash = (1 - w_new.sum(axis=1)).clip(lower=0)
    cash = (old_cash + new_cash) * 0.5 * cash_rate / 252
    paper = gross - turnover * fee_rate + cash

    bh = closes_ff.pct_change().reindex(days).mean(axis=1).fillna(0.0)
    out = pd.DataFrame({"paper_return": paper, "bh_return": bh,
                        "invested": w_new.sum(axis=1), "turnover": turnover})
    out["paper_equity"] = (1 + out["paper_return"]).cumprod()
    out["bh_equity"] = (1 + out["bh_return"]).cumprod()
    return out


def _max_dd(equity):
    return float((equity / equity.cummax() - 1).min())


def summarize(sim):
    n = len(sim)
    paper_total = float(sim["paper_equity"].iloc[-1] - 1)
    bh_total = float(sim["bh_equity"].iloc[-1] - 1)
    enough = n >= MIN_DAYS_TO_JUDGE
    annual = lambda total: (1 + total) ** (252 / n) - 1 if enough else float("nan")
    return {
        "days": n, "start": sim.index[0].date(), "end": sim.index[-1].date(), "enough_data": enough,
        "paper_total": paper_total, "bh_total": bh_total,
        "paper_annual": annual(paper_total), "bh_annual": annual(bh_total),
        "paper_max_dd": _max_dd(sim["paper_equity"]), "bh_max_dd": _max_dd(sim["bh_equity"]),
        "avg_invested": float(sim["invested"].mean()), "turnover_per_year": float(sim["turnover"].sum() * 252 / n),
    }


def _reconstruct_targets(prices):
    """Build daily historical targets from the configured live trend rule."""
    if not prices:
        return pd.DataFrame()
    max_lookback = max(config.LIVE_LOOKBACKS)
    signals = {}
    for ticker, frame in prices.items():
        signal = trend_filter.signal(
            frame,
            lookbacks=config.LIVE_LOOKBACKS,
            target_vol=config.LIVE_VOL_TARGET or None,
            band=config.LIVE_BAND,
        )
        warmed_up = frame["close"].rolling(max_lookback, min_periods=max_lookback).count()
        signals[ticker] = signal.where(warmed_up >= max_lookback)
    targets = pd.concat(signals, axis=1).sort_index()
    targets = targets.loc[targets.notna().any(axis=1)].ffill().fillna(0.0)
    return targets / len(signals)


def run_tracker(log_path=None, fee_rate=None, cash_rate=0.0, loader=None,
                reconstruct_history=False):
    """Read the log, fetch prices, simulate. Returns a dict (sim, summary, weights, warnings).

    When requested by the dashboard, reconstruct daily live-rule targets for three years of
    prices before the first logged signal. The reconstructed segment is hypothetical, not a
    record of signals actually issued.
    """
    log_path = log_path or LOG
    fee_rate = config.LIVE_FEE_RATE if fee_rate is None else fee_rate
    if not log_path.exists():
        raise FileNotFoundError(f"no signal log at {log_path}. Run `python stockforge.py signals` after a market close first.")
    log_df = read_log(log_path)
    if log_df.empty:
        raise ValueError("the signal log has no usable rows yet")
    targets = target_schedule(log_df)
    start = (
        (targets.index[0] - timedelta(days=3 * 365)).date().isoformat()
        if reconstruct_history else
        (targets.index[0] - timedelta(days=10)).date().isoformat()
    )
    if loader is None:                      # imported late so a missing log is reported before anything else
        from data.fetch import download_prices as loader

    prices, warnings = {}, []
    for t in targets.columns:
        df = loader(t, start, None)
        if reconstruct_history and df is not None:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if len(df) < 2:
            warnings.append(f"{t}: no price data, left out of the simulation")
        else:
            prices[t] = df
    reconstructed_dates = 0
    if reconstruct_history:
        historical = _reconstruct_targets(prices)
        if not historical.empty:
            historical = historical.loc[historical.index < targets.index[0]]
        reconstructed_dates = len(historical)
        if reconstructed_dates:
            targets = pd.concat([historical, targets]).sort_index()
            warnings.append(
                "Before the first logged signal, results reconstruct daily targets from the configured "
                "live trend rule; this historical segment is hypothetical, not actual paper-trading "
                "performance. Historical drawdown-guard adjustments cannot be recovered from the log."
            )
        else:
            warnings.append("No historical signals could be reconstructed before the first logged signal.")
    sim = simulate(targets, prices, fee_rate, cash_rate)
    if not summarize(sim)["enough_data"]:
        warnings.append(f"only {len(sim)} trading days so far; results below are far too early to judge "
                        f"(wait for at least {MIN_DAYS_TO_JUDGE}, ideally several months)")
    weights = targets.iloc[-1].rename("target_weight").to_frame()
    return {"sim": sim, "summary": summarize(sim), "weights": weights,
            "signal_dates": len(target_schedule(log_df)),
            "reconstructed_signal_dates": reconstructed_dates,
            "warnings": warnings}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paper-trading tracker vs buy & hold.")
    ap.add_argument("--fee-rate", type=float, default=None, help="cost per unit traded (default: config.LIVE_FEE_RATE)")
    ap.add_argument("--cash-rate", type=float, default=config.CASH_RATE, help="annual yield on uninvested cash")
    ap.add_argument("--log", default=None, help="path to the signal log (default results/signals_log.csv)")
    args = ap.parse_args(argv)

    from pathlib import Path
    try:
        result = run_tracker(Path(args.log) if args.log else None, args.fee_rate, args.cash_rate)
    except (FileNotFoundError, ValueError) as e:
        print(f"Cannot track yet: {e}")
        return 1
    s = result["summary"]
    pct = lambda x: "n/a" if x != x else f"{x:.1%}"
    print(f"Paper portfolio vs equal-weight buy & hold, {s['start']} to {s['end']} "
          f"({s['days']} trading days, {result['signal_dates']} logged signal dates)\n")
    print(f"{'':22s}{'paper':>10s}{'buy & hold':>14s}")
    print(f"{'total return':22s}{pct(s['paper_total']):>10s}{pct(s['bh_total']):>14s}")
    print(f"{'annualised':22s}{pct(s['paper_annual']):>10s}{pct(s['bh_annual']):>14s}")
    print(f"{'max drawdown':22s}{pct(s['paper_max_dd']):>10s}{pct(s['bh_max_dd']):>14s}")
    print(f"\nAverage invested: {s['avg_invested']:.0%} | turnover: {s['turnover_per_year']:.1f} units/yr")
    print("\nCurrent target weights:")
    print(result["weights"].round(4).to_string())
    for w in result["warnings"]:
        print(f"\nNote: {w}")
    print("\nWhat the backtests led to expect: smaller drawdowns than buy & hold and a similar or lower "
          "return. Not financial advice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
