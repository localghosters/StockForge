"""Sanity checks for downloaded price data.

Yahoo Finance occasionally returns impossible rows: zero opens, NaNs, or one-day price
spikes that snap back the next day. One bad row can wreck a whole study (infinite
returns, fake -90% drawdowns, NaN Sharpe ratios), so we repair what is unambiguous and
only *report* the rest. Real events (crashes, splits) are never removed.
"""
import pandas as pd

MAX_MOVE = 0.35      # a one-day close-to-close move bigger than this is suspicious
REVERT_TOL = 0.05    # ...and a bad tick if the next day brings the price back to within 5%


def _fmt(dates, limit=5):
    shown = ", ".join(str(getattr(d, "date", lambda: d)()) for d in list(dates)[:limit])
    return shown + (", ..." if len(dates) > limit else "")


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

    # 3. one-day spikes that snap back next day are bad ticks, not market events
    r = out["close"].pct_change()
    spike = (r.abs() > MAX_MOVE) & (((1 + r) * (1 + r.shift(-1)) - 1).abs() < REVERT_TOL)
    if spike.any():
        issues.append(f"dropped {int(spike.sum())} one-day price spikes that reverted the next day "
                      f"({_fmt(out.index[spike])})")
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
