"""Offline trading-calendar helpers for the two supported markets."""

from dataclasses import dataclass
import pandas as pd

from data.markets import get_market_profile


@dataclass(frozen=True)
class TradingCalendar:
    market: str
    holidays: tuple[str, ...] = ()

    def __post_init__(self):
        profile = get_market_profile(self.market)
        object.__setattr__(self, "market", profile.market)
        normalized = tuple(sorted({pd.Timestamp(day).date().isoformat()
                                   for day in self.holidays}))
        object.__setattr__(self, "holidays", normalized)

    def is_trading_day(self, date) -> bool:
        day = pd.Timestamp(date)
        if day.weekday() >= 5:
            return False
        return day.date().isoformat() not in self.holidays

    def trading_days(self, start, end) -> pd.DatetimeIndex:
        index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
        return index[index.map(self.is_trading_day)]


def trading_calendar(market: str, holidays: list[str] | tuple[str, ...] | None = None) -> TradingCalendar:
    if holidays is None:
        holidays = ()
    return TradingCalendar(market, tuple(holidays))


def trading_days(market: str, start, end, holidays=None) -> pd.DatetimeIndex:
    return trading_calendar(market, holidays).trading_days(start, end)


def detect_missing_sessions(frame: pd.DataFrame, market: str,
                            holidays=None) -> tuple[pd.Timestamp, ...]:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.empty:
        return ()
    calendar = trading_calendar(market, holidays)
    expected = calendar.trading_days(frame.index.min(), frame.index.max())
    observed = pd.DatetimeIndex(frame.index.normalize().unique())
    missing = expected.difference(observed)
    return tuple(pd.Timestamp(day) for day in missing)
