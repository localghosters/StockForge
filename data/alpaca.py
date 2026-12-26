"""Optional Alpaca historical stock bars (market data only; no order endpoints)."""

import json
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd

from data import credentials
from data.providers import (DataProviderError, MarketDataProvider, ProviderMissingDataError,
                            ProviderNetworkError, ProviderRateLimitError, ProviderResponse)
from data.timeframes import NY, OHLCV, TIMEFRAMES, resample_session

BASE_URL = "https://data.alpaca.markets/v2/stocks"
FEEDS = ("iex", "sip")


def _http_get(url, headers):
    try:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            return response.status, dict(response.headers), response.read()
    except HTTPError as exc:
        return exc.code, dict(exc.headers), b""
    except (URLError, TimeoutError) as exc:
        raise ProviderNetworkError("could not reach Alpaca") from exc


class AlpacaProvider(MarketDataProvider):
    name = "alpaca"

    def __init__(self, key=None, secret=None, feed="iex", retries=3, transport=_http_get,
                 sleep=time.sleep):
        if feed not in FEEDS:
            raise ValueError(f"feed must be one of {FEEDS}")
        if not (key and secret):
            stored = credentials.load()
            if stored is None:
                raise DataProviderError("Alpaca needs your own API key and secret key")
            key, secret, _ = stored
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.feed, self.retries = feed, retries
        self._transport, self._sleep = transport, sleep

    def _get(self, url):
        for attempt in range(self.retries + 1):
            status, headers, body = self._transport(url, self._headers)
            if status == 200:
                try:
                    return json.loads(body)
                except ValueError as exc:
                    raise DataProviderError("Alpaca returned invalid JSON") from exc
            if status in (401, 403):
                raise DataProviderError(
                    f"Alpaca refused access (HTTP {status}): check keys and {self.feed} entitlement")
            if status != 429 and status < 500:
                raise DataProviderError(f"Alpaca request failed (HTTP {status})")
            if attempt < self.retries:
                wait = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
                self._sleep(min(float(wait) if wait else 2 ** attempt, 60))
        error = ProviderRateLimitError if status == 429 else ProviderNetworkError
        raise error(f"Alpaca still returning HTTP {status} after {self.retries} retries")

    def _bars(self, symbol, timeframe, start, end):
        params = {"timeframe": timeframe, "start": start, "limit": 10000,
                  "adjustment": "all", "feed": self.feed, "sort": "asc"}
        if end:
            params["end"] = end
        rows, seen = [], set()
        while True:
            payload = self._get(f"{BASE_URL}/{quote(symbol)}/bars?{urlencode(params)}") #secretshield: ignore
            rows += payload.get("bars") or [] #secretshield: ingore
            token = payload.get("next_page_token") #secretshield: ignore
            if not token:
                break
            if token in seen:
                raise DataProviderError("Alpaca repeated a page token")
            seen.add(token)
            params["page_token"] = token
        if not rows:
            raise ProviderMissingDataError(f"{symbol}: no {self.feed} bars returned")
        try:
            index = pd.to_datetime([r["t"] for r in rows], utc=True)
            frame = pd.DataFrame([[r[k] for k in "ohlcv"] for r in rows],
                                 index=index, columns=OHLCV).astype(float)
        except (KeyError, TypeError, ValueError) as exc:
            raise DataProviderError("Alpaca returned a malformed bar") from exc
        prices = frame[["open", "high", "low", "close"]]
        bad = (prices.isna().any(axis=1) | (prices <= 0).any(axis=1) | (frame["volume"] < 0)
               | (frame["high"] < prices.max(axis=1)) | (frame["low"] > prices.min(axis=1)))
        if bad.any() or not frame.index.is_unique:
            raise DataProviderError(f"{symbol}: invalid or duplicate OHLCV rows")
        return frame.sort_index()

    def fetch_bars(self, ticker, timeframe, start, end=None, now=None) -> ProviderResponse:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"timeframe must be one of {tuple(TIMEFRAMES)}")
        symbol = str(ticker).strip().upper()
        if not symbol:
            raise ValueError("ticker must be a non-empty string")
        start, end = str(start), None if end is None else str(end)
        now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        dropped = 0
        if timeframe == "1d":
            frame = self._bars(symbol, "1Day", start, end)
            dates = frame.index.tz_convert(NY).date
            # today's daily candle is not final until the session is over
            done = dates < now.tz_convert(NY).date()
            dropped = int((~done).sum())
            frame = frame[done]
            frame.index = pd.DatetimeIndex(dates[done])
        else:
            frame, dropped = resample_session(
                self._bars(symbol, "15Min", start, end), timeframe, now=now)
        if frame.empty:
            raise ProviderMissingDataError(f"{symbol}: no complete {timeframe} candles")
        return ProviderResponse(
            symbol, frame, self.name, datetime.now(timezone.utc).isoformat(), start, end, "all",
            {"feed": self.feed, "timeframe": timeframe, "dropped_candles": dropped,
             "source_bars": "1Day" if timeframe == "1d" else "15Min",
             "first": str(frame.index[0]), "last": str(frame.index[-1]), "rows": len(frame)})

    def fetch_daily(self, ticker, start, end=None) -> ProviderResponse:
        return self.fetch_bars(ticker, "1d", start, end)


def check_credentials(key, secret, transport=_http_get):
    """Ask Alpaca whether the pair is accepted. Raises DataProviderError if not confirmed."""
    if not key or not secret:
        raise DataProviderError("Enter both the API key and the secret key.")
    if not (key + secret).isascii() or any(c.isspace() for c in key + secret):
        raise DataProviderError("Keys cannot contain spaces or non-ASCII characters.")
    try:
        status, _, _ = transport(f"{BASE_URL}/bars/latest?symbols=SPY&feed=iex",
                                 {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
    except ProviderNetworkError:
        raise
    except Exception:
        # never let a library error carry header values outward
        raise DataProviderError("Could not check the keys. Nothing was saved.") from None
    if status in (401, 403):
        raise DataProviderError("Alpaca rejected these keys. Nothing was saved.")
    if status != 200:
        raise DataProviderError(f"Could not verify the keys (HTTP {status}). Nothing was saved.")
