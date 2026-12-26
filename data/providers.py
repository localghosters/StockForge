"""Provider abstraction for historical market data."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import timezone
from typing import Any
import time

import pandas as pd

from data.validate import validate_prices


class DataProviderError(RuntimeError):
    pass


class ProviderNetworkError(DataProviderError):
    pass


class ProviderRateLimitError(DataProviderError):
    pass


class ProviderMissingDataError(DataProviderError):
    pass


@dataclass(frozen=True)
class ProviderResponse:
    ticker: str
    frame: pd.DataFrame
    provider: str
    retrieved_at: str
    requested_start: str
    requested_end: str | None
    adjustment: str
    metadata: dict[str, Any]


class MarketDataProvider(ABC):
    name = "base"

    @abstractmethod
    def fetch_daily(self, ticker: str, start, end=None) -> ProviderResponse:
        raise NotImplementedError


class YahooFinanceProvider(MarketDataProvider):
    name = "yahoo"

    def __init__(self, retries: int = 2, retry_seconds: float = 0.5):
        self.retries = retries
        self.retry_seconds = retry_seconds

    def fetch_daily(self, ticker: str, start, end=None) -> ProviderResponse:
        try:
            import yfinance as yf
        except Exception as exc:
            raise ProviderNetworkError("yfinance is not installed") from exc
        symbol = str(ticker).strip().upper()
        if not symbol:
            raise ValueError("ticker must be a non-empty string")
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                frame = yf.download(symbol, start=start, end=end,
                                    auto_adjust=True, progress=False)
                if frame is None:
                    raise ProviderMissingDataError(f"{symbol}: provider returned no response")
                if getattr(frame, "empty", True):
                    raise ProviderMissingDataError(f"{symbol}: no historical rows returned")
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(0)
                frame = frame.rename(columns=str.lower)
                required = {"open", "high", "low", "close", "volume"}
                missing = required.difference(frame.columns)
                if missing:
                    raise ProviderMissingDataError(
                        f"{symbol}: incomplete response; missing {', '.join(sorted(missing))}"
                    )
                frame = frame.loc[:, ["open", "high", "low", "close", "volume"]].copy()
                frame, issues = validate_prices(frame, symbol, provider=self.name)
                retrieved = pd.Timestamp.now(tz="UTC").isoformat()
                return ProviderResponse(
                    ticker=symbol,
                    frame=frame,
                    provider=self.name,
                    retrieved_at=retrieved,
                    requested_start=str(start),
                    requested_end=None if end is None else str(end),
                    adjustment="auto_adjusted",
                    metadata={"validation_issues": list(issues), "attempt": attempt + 1},
                )
            except ProviderMissingDataError:
                raise
            except Exception as exc:
                last_error = exc
                text = str(exc).lower()
                if "429" in text or "too many requests" in text:
                    error = ProviderRateLimitError(f"{symbol}: Yahoo rate limit")
                    if attempt < self.retries:
                        time.sleep(self.retry_seconds * (attempt + 1))
                        continue
                    raise error from exc
                if attempt < self.retries:
                    time.sleep(self.retry_seconds * (attempt + 1))
                    continue
        raise ProviderNetworkError(f"{symbol}: download failed after retries: {last_error}")
