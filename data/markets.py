"""Market, exchange and currency definitions used by data and evaluation code."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class MarketProfile:
    market: str
    currency: str
    exchanges: tuple[str, ...]
    benchmark: str
    timezone: str
    periods_per_year: int = 252


MARKET_PROFILES = {
    "IN": MarketProfile("India", "INR", ("NSE", "BSE"), "^NSEI", "Asia/Kolkata"),
    "US": MarketProfile("United States", "USD", ("NYSE", "NASDAQ"), "^GSPC", "America/New_York"),
}

MARKETS = MARKET_PROFILES


def get_market_profile(market: str) -> MarketProfile:
    key = str(market).strip().upper()
    aliases = {"INDIA": "IN", "NSE": "IN", "BSE": "IN",
               "UNITED STATES": "US", "USA": "US", "NYSE": "US", "NASDAQ": "US"}
    key = aliases.get(key, key)
    if key not in MARKET_PROFILES:
        raise ValueError(f"unknown market {market!r}")
    return MARKET_PROFILES[key]


def infer_market(ticker: str) -> MarketProfile:
    symbol = str(ticker).strip().upper()
    if symbol.endswith(".NS") or symbol.endswith(".BO"):
        return MARKET_PROFILES["IN"]
    return MARKET_PROFILES["US"]


def exchange_from_symbol(ticker: str) -> str:
    symbol = str(ticker).strip().upper()
    if symbol.endswith(".NS"):
        return "NSE"
    if symbol.endswith(".BO"):
        return "BSE"
    return "NYSE/NASDAQ"


def canonical_security_id(ticker: str, exchange: str | None = None) -> str:
    symbol = str(ticker).strip().upper()
    if not symbol:
        raise ValueError("ticker must be a non-empty string")
    if not re.fullmatch(r"[A-Z0-9.\-^]+", symbol):
        raise ValueError(f"invalid ticker {ticker!r}")
    if exchange:
        exchange = str(exchange).strip().upper()
        if exchange in {"NSE", "BSE"}:
            return f"{exchange}:{symbol}"
        if exchange in {"NYSE", "NASDAQ"}:
            return f"{exchange}:{symbol}"
    market = infer_market(symbol)
    return f"{market.market}:{symbol}"
