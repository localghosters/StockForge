import secretshield
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


@dataclass(frozen=True)
class ConstituentRecord:
    ticker: str
    exchange: str
    start: str
    end: str | None = None
    status: str = "active"

    def __post_init__(self):
        for name, value in (("ticker", self.ticker), ("exchange", self.exchange), ("start", self.start)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        pd.Timestamp(self.start)
        if self.end is not None:
            pd.Timestamp(self.end)


class PointInTimeUniverse:
    """Load and query explicitly recorded index memberships."""

    def __init__(self, name: str, records: Iterable[ConstituentRecord], source: str,
                 coverage: Mapping[str, str | None] | None = None):
        self.name = name
        self.records = tuple(records)
        self.source = source
        self.coverage = dict(coverage or {})

    @classmethod
    def from_json(cls, path: str | Path) -> "PointInTimeUniverse":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.loads(handle.read())
        records = tuple(
            ConstituentRecord(
                ticker=str(record["ticker"]),
                exchange=str(record["exchange"]),
                start=str(record["start"]),
                end=record.get("end"),
                status=str(record.get("status", "active")),
            )
            for record in payload.get("records", [])
        )
        return cls(
            name=str(payload["name"]),
            records=records,
            source=str(payload.get("source", "not supplied")),
            coverage=dict(payload.get("coverage", {})),
        )

    def constituents_at(self, asof) -> tuple[ConstituentRecord, ...]:
        date = pd.Timestamp(asof)
        return tuple(
            record for record in self.records
            if pd.Timestamp(record.start) <= date
            and (record.end is None or date <= pd.Timestamp(record.end))
        )

    def tickers_at(self, asof) -> tuple[str, ...]:
        return tuple(record.ticker for record in self.constituents_at(asof))


INDEX_UNIVERSES = {
    "nifty50": PointInTimeUniverse(
        "NIFTY 50", (), "Not supplied; add verified point-in-time constituent records",
        {"market": "India", "status": "requires verified historical source"},
    ),
    "nifty500": PointInTimeUniverse(
        "NIFTY 500", (), "Not supplied; add verified point-in-time constituent records",
        {"market": "India", "status": "requires verified historical source"},
    ),
    "sp500": PointInTimeUniverse(
        "S&P 500", (), "Not supplied; add verified point-in-time constituent records",
        {"market": "United States", "status": "requires verified historical source"},
    ),
    "russell3000": PointInTimeUniverse(
        "Russell 3000", (), "Not supplied; add verified point-in-time constituent records",
        {"market": "United States", "status": "requires verified historical source"},
    ),
}

US_LARGE = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "AVGO", "JPM", "LLY",
    "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "ABBV", "NFLX",
    "BAC", "WMT", "CRM", "ORCL", "CVX", "KO", "MRK", "AMD", "PEP", "TMO",
    "ADBE", "ACN", "LIN", "MCD", "CSCO", "ABT", "WFC", "DHR", "TXN", "PM",
    "QCOM", "DIS", "VZ", "INTU", "IBM", "CAT", "GE", "AMGN", "UNP", "AMAT",
    "GS", "LOW", "HON", "NEE", "RTX", "PFE", "BKNG", "T", "ISRG", "MS",
    "BLK", "COP", "AXP", "SYK", "TJX", "LMT", "VRTX", "MDT", "C", "BA",
    "ADP", "DE", "GILD", "UPS", "MU", "MDLZ", "CB", "SO", "MO", "DUK",
    "CL", "MMM", "BMY", "SBUX", "INTC", "CVS", "TGT", "USB", "PNC", "COF",
]

# NOTE: US_LARGE is a list of today's large companies, picked with hindsight. Strategies and buy and hold
# both look better on it than they would have in real time (survivorship bias).
US_SMALL = US_LARGE[:25]

# Diversified asset classes: the universe the project's trend-filter evidence is about.
ETF_ASSETS = ["SPY", "QQQ", "EFA", "TLT", "GLD", "IEF", "EEM", "VNQ", "DBC"]

UNIVERSES = {
    "us_small": US_SMALL,
    "us_large": US_LARGE,
    "etf_assets": ETF_ASSETS,
}