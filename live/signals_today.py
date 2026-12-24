"""Daily paper-trading signals for the trend-following basket.

    python -m live.signals_today                      # basket and vol target from config.py
    python -m live.signals_today SPY QQQ GLD --vol-target 0.10
    python -m live.signals_today --vol-target 0       # no volatility targeting
    python -m live.signals_today --no-log             # look, but don't append to the log

Run it once per day AFTER the market closes. It prints the target weights for the next
session and logs them to results/signals_log.csv so you can see what changed (and so
`python -m live.track` can follow them). It places no orders. Paper trade it for months
before real money. Not financial advice; backtests do not guarantee future results.
"""

import secretshield

import argparse
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
from live.log import LOG_COLUMNS, read_previous_signals, read_previous_weights
from live.track import MIN_DAYS_TO_JUDGE, run_tracker
from portfolio.risk_controls import DrawdownControl
from strategies import trend_filter

LOG = config.BASE_DIR / "results" / "signals_log.csv"


def apply_live_drawdown_guard(out, equity, control=None):
    """Scale paper targets after a sustained portfolio drawdown, using logged history."""
    if not isinstance(out, pd.DataFrame) or "weight" not in out.columns:
        raise ValueError("out must be a DataFrame with a weight column")
    control = control or DrawdownControl(
        warning_threshold=config.LIVE_DRAWDOWN_REDUCTION / 2,
        reduction_threshold=config.LIVE_DRAWDOWN_REDUCTION,
        reactivation_threshold=config.LIVE_DRAWDOWN_REACTIVATION,
        reduced_multiplier=config.LIVE_DRAWDOWN_REDUCED_EXPOSURE,
    )
    if not isinstance(control, DrawdownControl):
        raise ValueError("control must be a DrawdownControl")
    weights = pd.to_numeric(out["weight"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("target weights must be finite and nonnegative")
    equity = pd.Series(equity, dtype=float)
    if equity.empty:
        out = out.copy()
        out["portfolio_drawdown"] = np.nan
        out["drawdown_scale"] = 1.0
        out["drawdown_guard_active"] = False
        return out
    values = equity.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("paper equity must contain finite positive values")

    equity_with_initial = np.insert(values, 0, 1.0)
    peaks = np.maximum.accumulate(equity_with_initial)
    drawdowns = equity_with_initial / peaks - 1
    reduced = False
    for drawdown in drawdowns[1:]:
        if reduced:
            if drawdown >= control.reactivation_threshold:
                reduced = False
        elif drawdown <= control.reduction_threshold:
            reduced = True

    latest_drawdown = float(drawdowns[-1])
    ready = len(equity) >= MIN_DAYS_TO_JUDGE
    scale = control.reduced_multiplier if ready and reduced else 1.0
    out = out.copy()
    out["weight"] = out["weight"].astype(float) * scale
    out["portfolio_drawdown"] = latest_drawdown
    out["drawdown_scale"] = scale
    out["drawdown_guard_active"] = bool(ready and reduced)
    return out


def target_weights(prices_by_ticker, vol_target=None):
    """Equal weight across assets; each asset's share scales with its trend votes."""
    if vol_target is not None and (not math.isfinite(vol_target) or vol_target < 0):
        raise ValueError("vol_target must be non-negative")
    n = len(prices_by_ticker)
    if n == 0:
        raise ValueError("no price frames supplied")
    rows = []
    for t, df in prices_by_ticker.items():
        if df.empty:
            continue
        if "close" not in df.columns:
            raise ValueError(f"{t}: price frame is missing the close column")
        close = df["close"].dropna()
        if close.empty or not (close.map(lambda x: math.isfinite(float(x)) and float(x) > 0)).all():
            raise ValueError(f"{t}: close prices must be finite and positive")
        sma200 = df["close"].rolling(200).mean().iloc[-1]
        last_close = float(df["close"].iloc[-1])
        if not math.isfinite(sma200) or sma200 <= 0:
            raise ValueError(f"{t}: not enough valid history to calculate the 200-day gap")
        sig = trend_filter.signal(df, lookbacks=config.LIVE_LOOKBACKS, target_vol=vol_target).iloc[-1]
        if not math.isfinite(float(sig)):
            raise ValueError(f"{t}: trend signal is not finite")
        rows.append({"ticker": t, "last_date": df.index[-1].date(), "close": last_close,
                     "sma200_gap": last_close / sma200 - 1,
                     "signal": sig, "weight": sig / n})
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("no ticker had usable price data")
    out["weight"] = out["weight"].fillna(0.0)
    return out


def build_signals(tickers, vol_target=None, loader=None, today=None):
    """Download recent prices for `tickers` and return today's target weights."""
    if loader is None:
        from data.fetch import download_prices as loader
    today = today or date.today()
    start = (today - timedelta(days=700)).isoformat()
    data = {}
    for t in tickers:
        try:
            df = loader(t, start, None)
            if df is not None and len(df) >= 250:
                data[t] = df
            else:
                print(f"skipping {t}: not enough data")
        except Exception as exc:
            print(f"skipping {t}: download failed: {exc}")
    if not data:
        raise ValueError("no ticker had enough price data (need about a year)")
    return target_weights(data, vol_target)


def apply_live_band(out, band=0.0, log_path=None):
    """Hold last time's logged signal unless the new one has moved by more than `band`.

    Works from the signal log, so it follows what you were told to hold, not a recomputation.
    A new signal of exactly 0 (a full exit) always goes through. With band 0 (or no log yet)
    nothing changes. Adds a `band_held` column when a band is in use.
    """
    out = out.copy()
    if not math.isfinite(float(band)) or float(band) < 0:
        raise ValueError("band must be finite and non-negative")
    band = float(band)
    if not band or band <= 0:
        return out
    log_path = log_path or LOG
    prev = read_previous_signals(log_path) if log_path.exists() else {}
    n = len(out)
    held = []
    for i, row in out.iterrows():
        p = prev.get(row["ticker"])
        keep = p is not None and p == p and row["signal"] != 0.0 and abs(row["signal"] - p) <= band
        if keep:
            out.at[i, "signal"] = p
            out.at[i, "weight"] = p / n
        held.append(bool(keep))
    out["band_held"] = held
    return out


def log_signals(out, log_path=None, min_change=0.01, run_date=None):
    """Append `out` to the signal log. Returns a copy with prev_weight / changed for display."""
    log_path = log_path or LOG
    if not math.isfinite(float(min_change)) or float(min_change) < 0:
        raise ValueError("min_change must be finite and non-negative")
    required = {"ticker", "last_date", "close", "sma200_gap", "signal", "weight"}
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"signal frame is missing required columns: {', '.join(sorted(missing))}")
    if out["ticker"].isna().any() or (out["ticker"].astype(str).str.strip() == "").any():
        raise ValueError("signal tickers cannot be empty")
    if out["ticker"].duplicated().any():
        raise ValueError("signal tickers must be unique")
    numeric = ["close", "sma200_gap", "signal", "weight"]
    for column in numeric:
        values = pd.to_numeric(out[column], errors="coerce")
        if not values.map(math.isfinite).all():
            raise ValueError(f"{column} must contain only finite numbers")
    if not out["weight"].between(0, 1).all():
        raise ValueError("weights must be between 0 and 1")
    if float(out["weight"].sum()) > 1.0 + 1e-12:
        raise ValueError("target weights cannot sum to more than 1")
    shown = out.copy()
    if log_path.exists():
        shown["prev_weight"] = shown["ticker"].map(read_previous_weights(log_path))
        shown["changed"] = (shown["weight"] - shown["prev_weight"]).abs() > min_change
    log_path.parent.mkdir(exist_ok=True)
    stamp = out.assign(run_date=(run_date or date.today()).isoformat())[LOG_COLUMNS]
    stamp.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    return shown


def main(argv=None):
    ap = argparse.ArgumentParser(description="Today's target weights for the trend-following basket.")
    ap.add_argument("tickers", nargs="*", default=list(config.LIVE_TICKERS),
                    help="default: LIVE_TICKERS from config.py")
    ap.add_argument("--vol-target", type=float, default=config.LIVE_VOL_TARGET,
                    help="e.g. 0.10 for 10%% annual vol; 0 turns it off (default: LIVE_VOL_TARGET from config.py)")
    ap.add_argument("--min-change", type=float, default=0.01,
                    help="flag a weight as changed only if it moved by more than this (default 0.01 = 1 point)")
    ap.add_argument("--band", type=float, default=config.LIVE_BAND,
                    help="rebalance band: keep last time's signal unless it moved by more than this "
                         "(default: LIVE_BAND from config.py; 0 = off)")
    ap.add_argument("--no-log", action="store_true", help="do not append this run to the signal log")
    args = ap.parse_args(argv)

    out = apply_live_band(build_signals(args.tickers, args.vol_target or None), args.band)
    if LOG.exists():
        tracker = run_tracker(LOG, fee_rate=config.LIVE_FEE_RATE, cash_rate=config.CASH_RATE)
        out = apply_live_drawdown_guard(out, tracker["sim"]["paper_equity"])
    else:
        out = apply_live_drawdown_guard(out, pd.Series(dtype=float))
    shown = out if args.no_log else log_signals(out, min_change=args.min_change)

    pd.set_option("display.width", 200)
    print(shown.round(4).to_string(index=False))
    print(f"\nInvested: {out['weight'].sum():.1%}  |  Cash: {1 - out['weight'].sum():.1%}")


if __name__ == "__main__":
    main()
