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


def data_quality_report(df, ticker="", asof=None, provider=None, requested_start=None,
                        requested_end=None, adjusted=None, market=None, holidays=None):
    """Create a non-mutating data-quality and provenance report."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {
            "ticker": ticker,
            "observation_count": 0,
            "date_range": None,
            "missing_observations": 0,
            "duplicate_rows": 0,
            "invalid_ohlc_rows": 0,
            "negative_or_nonfinite_values": 0,
            "missing_volume": 0,
            "gaps": [],
            "stale": True,
            "warnings": ["empty dataset"],
            "provider": provider,
            "retrieval_timestamp": asof,
            "requested_period": {"start": requested_start, "end": requested_end},
            "adjustment": adjusted,
        }
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("price data must use a DatetimeIndex")
    numeric = df.apply(pd.to_numeric, errors="coerce")
    duplicate_count = int(df.index.duplicated().sum())
    nonfinite = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
    negative = int((numeric.select_dtypes(include=[np.number]) < 0).sum().sum()) if numeric.size else 0
    invalid_ohlc = 0
    for column in ("open", "high", "low", "close"):
        if column not in numeric:
            invalid_ohlc += len(numeric)
    if {"open", "high", "low", "close"} <= set(numeric.columns):
        values = numeric[["open", "high", "low", "close"]]
        invalid_ohlc = int((
            (values["high"] < values[["open", "close"]].max(axis=1))
            | (values["low"] > values[["open", "close"]].min(axis=1))
            | (values["high"] < values["low"])
        ).sum())
    unique = df[~df.index.duplicated()].sort_index()
    if market:
        from data.trading_calendar import detect_missing_sessions
        missing_dates = pd.DatetimeIndex(detect_missing_sessions(
            unique, market=market, holidays=holidays
        ))
    else:
        bdays = pd.bdate_range(unique.index.min(), unique.index.max())
        missing_dates = bdays.difference(unique.index)
    missing_volume = int(df["volume"].isna().sum()) if "volume" in df else int(len(df))
    asof_date = pd.Timestamp(asof).tz_localize(None) if asof is not None else unique.index.max().tz_localize(None) if getattr(unique.index, "tz", None) is not None else unique.index.max()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    stale_days = int(max(0, (now.normalize() - pd.Timestamp(asof_date).normalize()).days))
    stale = stale_days > 5
    warnings = []
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate rows")
    if invalid_ohlc:
        warnings.append(f"{invalid_ohlc} invalid OHLC rows")
    if negative or nonfinite:
        warnings.append(f"{negative + nonfinite} negative or non-finite values")
    if len(missing_dates):
        warnings.append(f"{len(missing_dates)} missing business-date observations")
    if missing_volume:
        warnings.append(f"{missing_volume} missing volume observations")
    if stale:
        warnings.append(f"latest observation is stale by {stale_days} days")
    return {
        "ticker": ticker,
        "observation_count": int(len(unique)),
        "date_range": {
            "start": str(unique.index.min()),
            "end": str(unique.index.max()),
        },
        "missing_observations": int(len(missing_dates)),
        "missing_dates": [str(date) for date in missing_dates[:100]],
        "duplicate_rows": duplicate_count,
        "invalid_ohlc_rows": invalid_ohlc,
        "negative_or_nonfinite_values": int(negative + nonfinite),
        "missing_volume": missing_volume,
        "gaps": [str(date) for date in missing_dates[:100]],
        "staleness_days": stale_days,
        "stale": stale,
        "warnings": warnings,
        "provider": provider,
        "retrieval_timestamp": str(asof) if asof is not None else None,
        "requested_period": {"start": requested_start, "end": requested_end},
        "adjustment": adjusted,
    }
