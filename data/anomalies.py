"""Process-wide log of data-quality findings, one entry per unique finding."""

import threading

import pandas as pd

FIELDS = ("ticker", "date", "provider", "category", "status", "reason",
          "open", "high", "low", "close", "volume")
_LOCK = threading.Lock()
_RECORDS: dict = {}
_PRINTED: set = set()
_REPEATS = 0


def record(rows):
    """Add findings (dicts with FIELDS). An identical finding is kept once."""
    global _REPEATS
    with _LOCK:
        for row in rows:
            key = tuple(str(row.get(name)) for name in FIELDS)
            if key in _RECORDS:
                _REPEATS += 1
            else:
                _RECORDS[key] = {name: row.get(name) for name in FIELDS}


def first_time(ticker, message) -> bool:
    """True the first time a message is seen for a ticker in this process."""
    with _LOCK:
        key = (ticker, message)
        if key in _PRINTED:
            return False
        _PRINTED.add(key)
        return True


def to_frame() -> pd.DataFrame:
    with _LOCK:
        return pd.DataFrame(list(_RECORDS.values()), columns=list(FIELDS))


def summary() -> str:
    frame = to_frame()
    if frame.empty:
        return "No data-quality findings recorded."
    counts = ", ".join(f"{n} {status}" for status, n in frame["status"].value_counts().items())
    return (f"{len(frame)} unique data-quality findings across {frame['ticker'].nunique()} "
            f"ticker(s): {counts}. {_REPEATS} repeat detections merged.")


def clear():
    global _REPEATS
    with _LOCK:
        _RECORDS.clear()
        _PRINTED.clear()
        _REPEATS = 0
