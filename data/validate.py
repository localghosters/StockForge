"""Sanity checks for downloaded price data.

Invalid price rows are quarantined (logged in data.anomalies) and suspicious moves are reported, not corrected from future
observations. This keeps historical next-open prices observable at the simulated fill time.
"""

import secretshield

import numpy as np
import pandas as pd

from data import anomalies

MAX_MOVE = 0.35      # a one-day close-to-close move bigger than this is suspicious
REVERT_TOL = 0.05    # ...and a bad tick if the price is back to within 5% of its old level...
MAX_BAD_DAYS = 5     # ...within this many trading days
# Relative error treated as arithmetic noise. Dividend adjustment multiplies each
# field separately, so a high equal to the close can come out a few ulps below it.
# 1e-6 is about $0.0001 on a $100 price, far below one tick.
ROUNDING_TOL = 1e-6


def _log(frame, mask, ticker, provider, category, status, reason):
    columns = ("open", "high", "low", "close", "volume")
    anomalies.record([
        {"ticker": ticker, "date": str(stamp), "provider": provider, "category": category,
         "status": status, "reason": reason,
         **{c: row.get(c) for c in columns}}
        for stamp, row in zip(frame.index[mask], frame[mask].to_dict("records"))])


def _snap_rounding(out, ticker, provider, tolerance):
    """Fix high/low that miss open/close only by rounding. Returns the count."""
    values = out[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    top = values[["open", "high", "close"]].max(axis=1)
    bottom = values[["open", "low", "close"]].min(axis=1)
    usable = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
    high = usable & (top > values["high"]) & (top - values["high"] <= tolerance * top)
    low = usable & (values["low"] > bottom) & (values["low"] - bottom <= tolerance * bottom)
    changed = (high | low).to_numpy()
    if changed.any():
        _log(out, changed, ticker, provider, "rounding", "corrected",
             "high/low differed from open/close only by rounding; original values shown")
        out.loc[high, "high"] = top[high]
        out.loc[low, "low"] = bottom[low]
    return int(changed.sum())


def _fmt(dates, limit=5):
    shown = ", ".join(str(getattr(d, "date", lambda: d)()) for d in list(dates)[:limit])
    return shown + (", ..." if len(dates) > limit else "")


def _reverted_windows(close):
    """Identify large moves that later revert, for diagnostics only.

    Reversion is only knowable from future observations, so callers must not use this mask
    to change historical prices or backtest inputs.
    """
    c = close.to_numpy(dtype=float)
    n = len(c)
    reverted = np.zeros(n, dtype=bool)
    i = 1
    while i < n:
        if abs(c[i] / c[i - 1] - 1) > MAX_MOVE:
            base = c[i - 1]
            for j in range(i + 1, min(n, i + 1 + MAX_BAD_DAYS)):
                if abs(c[j] / base - 1) < REVERT_TOL:
                    reverted[i:j] = True
                    i = j
                    break
        i += 1
    return reverted


def validate_prices(df, name="", provider="unknown", tolerance=ROUNDING_TOL):
    """Return (clean_df, issues). `issues` is a list of human-readable messages."""
    issues = []
    out = df.copy()

    if out.index.has_duplicates:
        n = int(out.index.duplicated(keep="last").sum())
        _log(out, out.index.duplicated(keep="last"), name, provider, "duplicate_date",
             "rejected", "an earlier row for a date that appears again; the last row is kept")
        out = out[~out.index.duplicated(keep="last")]
        issues.append(f"dropped {n} duplicate dates")
    out = out.sort_index()

    # 1. rows with unusable high / low / close
    core = out[["high", "low", "close"]].apply(
        pd.to_numeric, errors="coerce"
    ).astype(float)
    bad = (
        ~np.isfinite(core.to_numpy()).all(axis=1)
        | (core <= 0).any(axis=1).to_numpy()
    )
    if bad.any():
        issues.append(f"dropped {int(bad.sum())} rows with missing, non-finite or non-positive "
                      f"high/low/close "
                      f"({_fmt(out.index[bad])})")
        _log(out, bad, name, provider, "invalid_value", "quarantined",
             "missing, non-finite or non-positive high/low/close")
        out = out[~bad]

    # Do not substitute the same day's close for an unknown next-open execution price.
    open_values = pd.to_numeric(out["open"], errors="coerce")
    bad_open = ~np.isfinite(open_values.to_numpy(dtype=float)) | (open_values <= 0).to_numpy()
    if bad_open.any():
        issues.append(
            f"dropped {int(bad_open.sum())} rows with missing, non-finite or non-positive open "
            f"({_fmt(out.index[bad_open])})"
        )
        _log(out, bad_open, name, provider, "invalid_value", "quarantined",
             "missing, non-finite or non-positive open")
        out = out.loc[~bad_open]

    # 3. Drop rows whose intraday range is internally inconsistent.
    if {"open", "high", "low", "close"} <= set(out.columns):
        snapped = _snap_rounding(out, name, provider, tolerance) if tolerance else 0
        if snapped:
            issues.append(f"corrected rounding-level high/low differences on {snapped} rows")
        intraday = out[["open", "high", "low", "close"]].apply(
            pd.to_numeric, errors="coerce"
        ).astype(float)
        bad_ohlc = (
            ~np.isfinite(intraday.to_numpy()).all(axis=1)
            | (intraday["high"] < intraday[["open", "close"]].max(axis=1)).to_numpy()
            | (intraday["low"] > intraday[["open", "close"]].min(axis=1)).to_numpy()
            | (intraday["high"] < intraday["low"]).to_numpy()
        )
        if bad_ohlc.any():
            issues.append(
                f"dropped {int(bad_ohlc.sum())} rows with internally inconsistent OHLC "
                f"({_fmt(out.index[bad_ohlc])})"
            )
            _log(out, bad_ohlc, name, provider, "ohlc_inconsistent", "quarantined",
                 "open or close lies outside high/low by more than rounding")
            out = out.loc[~bad_ohlc]

    # 3. Flag possible reverted price spikes, but never delete rows based on future prices.
    spike = pd.Series(_reverted_windows(out["close"]), index=out.index)
    if spike.any():
        runs = int((spike & ~spike.shift(1, fill_value=False)).sum())
        issues.append(
            f"found {runs} price spike candidate(s) covering {int(spike.sum())} rows that "
            f"reverted within {MAX_BAD_DAYS} days; retained all rows for point-in-time "
            f"consistency ({_fmt(out.index[spike])})"
        )

    # 4. report only: persistent large moves (often an unadjusted split) and odd ranges
    r = out["close"].pct_change()
    big = r.abs() > MAX_MOVE
    if big.any():
        issues.append(f"{int(big.sum())} daily moves larger than {MAX_MOVE:.0%} remain "
                      f"({_fmt(out.index[big])}); kept. Check for unadjusted splits or bad data")
    if big.any():
        _log(out, big.to_numpy(), name, provider, "extreme_close_move", "retained",
             f"close moved more than {MAX_MOVE:.0%} from the previous row; kept, not verified")
    wide = ((out["high"] / out["close"] > 1 + MAX_MOVE)
            | (out["low"] / out["close"] < 1 - MAX_MOVE))
    if wide.any():
        issues.append(f"{int(wide.sum())} rows have an intraday range wider than {MAX_MOVE:.0%} "
                      f"of the close ({_fmt(out.index[wide])}); OHLC is consistent; kept")
        _log(out, wide.to_numpy(), name, provider, "wide_intraday_range", "retained",
             "high or low is far from the close; OHLC is consistent")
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
