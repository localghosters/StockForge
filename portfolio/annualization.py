"""Bars per year for the calculation in progress (252 for daily bars)."""

from contextlib import contextmanager
from contextvars import ContextVar

_PERIODS = ContextVar("periods_per_year", default=252)

# Regular US session: 26, 7 and 2 candles a day (the last 1h/4h candle is shorter).
PERIODS_PER_YEAR = {"1d": 252, "4h": 504, "1h": 1764, "15m": 6552}


def periods_per_year() -> int:
    return _PERIODS.get()


@contextmanager
def annualization(periods: int):
    token = _PERIODS.set(int(periods))  # secretshield:ignore  (false positive: ContextVar token)
    try:
        yield
    finally:
        _PERIODS.reset(token)
