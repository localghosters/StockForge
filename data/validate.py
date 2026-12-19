"""Sanity checks for downloaded price data.

Yahoo Finance occasionally returns impossible rows: zero opens, NaNs, or one-day price
spikes (up to a few days long) that snap back. One bad row can wreck a whole study (infinite
returns, fake -90% drawdowns, NaN Sharpe ratios), so we repair what is unambiguous and
only *report* the rest. Real events (crashes, splits) are never removed.
"""

import secretshield

import numpy as np
import pandas as pd

MAX_MOVE = 0.35      # a one-day close-to-close move bigger than this is suspicious
REVERT_TOL = 0.05    # ...and a bad tick if the price is back to within 5% of its old level...
MAX_BAD_DAYS = 5     # ...within this many trading days


def _fmt(dates, limit=5):
    shown = ", ".join(str(getattr(d, "date", lambda: d)()) for d in list(dates)[:limit])
    return shown + (", ..." if len(dates) > limit else "")


def _bad_windows(close):
    """Boolean mask of rows inside a price spike that reverts within MAX_BAD_DAYS rows.

    A spike starts with a move bigger than MAX_MOVE. If the price returns to within
    REVERT_TOL of its pre-spike level within MAX_BAD_DAYS rows, every row from the start of
    the spike up to (not including) the row where it recovers is a bad print. A move that
    never reverts (a real crash, an unadjusted split) is left alone.
    """
    c = close.to_numpy(dtype=float)
    n = len(c)
    drop = np.zeros(n, dtype=bool)
    i = 1
    while i < n:
        if abs(c[i] / c[i - 1] - 1) > MAX_MOVE:
            base = c[i - 1]
            for j in range(i + 1, min(n, i + 1 + MAX_BAD_DAYS)):
                if abs(c[j] / base - 1) < REVERT_TOL:
                    drop[i:j] = True
                    i = j
                    break
        i += 1
    return drop


def validate_prices(df, name=""):
    """Return (clean_df, issues). `issues` is a list of human-readable messages."""
    issues = []
    out = df.copy()

    if out.index.has_duplicates:
        n = int(out.index.duplicated(keep="last").sum())
        out = out[~out.index.duplicated(keep="last")]
        issues.append(f"dropped {n} duplicate dates")
    out = out.sort_index()

    # 1. rows with unusable high / low / close
    core = out[["high", "low", "close"]]
    bad = core.isna().any(axis=1) | (core <= 0).any(axis=1)
    if bad.any():
        issues.append(f"dropped {int(bad.sum())} rows with missing or non-positive high/low/close "
                      f"({_fmt(out.index[bad])})")
        out = out[~bad]

    # 2. unusable open: use that day's close so a next-open fill still works
    bad_open = out["open"].isna() | (out["open"] <= 0)
    if bad_open.any():
        out.loc[bad_open, "open"] = out.loc[bad_open, "close"]
        issues.append(f"replaced {int(bad_open.sum())} missing or zero opens with that day's close "
                      f"({_fmt(out.index[bad_open])})")

    # 3. price spikes that snap back within a few days are bad prints, not market events
    spike = pd.Series(_bad_windows(out["close"]), index=out.index)
    if spike.any():
        runs = int((spike & ~spike.shift(1, fill_value=False)).sum())
        issues.append(f"dropped {int(spike.sum())} rows in {runs} price spike(s) that reverted within "
                      f"{MAX_BAD_DAYS} days ({_fmt(out.index[spike])})")
        out = out[~spike]

    # 4. report only: persistent large moves (often an unadjusted split) and odd ranges
    r = out["close"].pct_change()
    big = r.abs() > MAX_MOVE
    if big.any():
        issues.append(f"{int(big.sum())} daily moves larger than {MAX_MOVE:.0%} remain "
                      f"({_fmt(out.index[big])}); kept. Check for unadjusted splits or bad data")
    odd = ((out["close"] > out["high"] * 1.01) | (out["close"] < out["low"] * 0.99)
           | (out["high"] / out["close"] > 1 + MAX_MOVE) | (out["low"] / out["close"] < 1 - MAX_MOVE))
    if odd.any():
        issues.append(f"{int(odd.sum())} rows have a close outside the day's range or an intraday "
                      f"range wider than {MAX_MOVE:.0%} ({_fmt(out.index[odd])}); kept")
    return out, issues
