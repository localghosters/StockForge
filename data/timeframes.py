"""Research timeframes and session-aware aggregation for US regular trading hours."""

from datetime import date, timedelta

import pandas as pd

NY = "America/New_York"
TIMEFRAMES = {"15m": 15, "1h": 60, "4h": 240, "1d": None}
OHLCV = ["open", "high", "low", "close", "volume"]


def is_early_close(day: date) -> bool:
    """Regular NYSE 13:00 closes. Unscheduled closures are not modelled."""
    thanksgiving = date(day.year, 11, 1)
    thanksgiving += timedelta(days=(3 - thanksgiving.weekday()) % 7 + 21)
    if day == thanksgiving + timedelta(days=1):
        return True
    if (day.month, day.day) == (12, 24):
        return day.weekday() < 4
    if (day.month, day.day) == (7, 3):
        return day.weekday() < 4
    return False


def resample_session(bars: pd.DataFrame, timeframe: str, now=None):
    """Build 15m/1h/4h candles from 15-minute bars, anchored at the 09:30 open.

    `bars` is indexed by tz-aware bar *start* times. Returns (candles, dropped), where
    dropped counts candles left out of a session with data because source bars are
    missing (some or all) or the candle has not finished. Days with no bars at all are
    not counted. The last candle of a session may be shorter than the timeframe.
    Each row's `end` is the earliest time its values were knowable.
    """
    if timeframe not in ("15m", "1h", "4h"):
        raise ValueError(f"cannot build {timeframe!r} from 15-minute bars")
    if bars.index.tz is None:
        raise ValueError("bar timestamps must be timezone-aware")
    if not bars.index.is_unique:
        raise ValueError("duplicate bar timestamps")
    minutes = TIMEFRAMES[timeframe]
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    local = bars[OHLCV].sort_index().tz_convert(NY)
    rows, dropped = [], 0
    for day, session in local.groupby(local.index.date):
        if day.weekday() >= 5:
            continue
        midnight = pd.Timestamp(day).tz_localize(NY)
        opening = midnight + pd.Timedelta(hours=9, minutes=30)
        close = midnight + pd.Timedelta(hours=13 if is_early_close(day) else 16)
        start = opening
        while start < close:
            end = min(start + pd.Timedelta(minutes=minutes), close)
            chunk = session[(session.index >= start) & (session.index < end)]
            expected = pd.date_range(start, end, freq="15min", inclusive="left")
            if len(session[(session.index >= opening) & (session.index < close)]):
                if end <= now and chunk.index.equals(expected):
                    rows.append((start, chunk["open"].iloc[0], chunk["high"].max(),
                                 chunk["low"].min(), chunk["close"].iloc[-1],
                                 chunk["volume"].sum(), end))
                else:
                    dropped += 1
            start = end
    frame = pd.DataFrame(rows, columns=["start", *OHLCV, "end"]).set_index("start")
    if len(frame):
        frame.index = frame.index.tz_convert("UTC")
        frame["end"] = frame["end"].dt.tz_convert("UTC")
    return frame, dropped
