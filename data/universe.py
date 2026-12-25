"""Provider-neutral, point-in-time universe definitions and membership records.

Membership is never inferred from price history. A record is effective on both
its ``start`` and ``end`` dates. Only records explicitly marked ``active`` are
eligible for new portfolio decisions; suspended and terminal statuses remain
queryable for historical diagnostics.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


_RECORD_STATUSES = {
    "active",
    "suspended",
    "delisted",
    "acquired",
    "merged",
    "inactive",
}
_VERIFICATION_STATUSES = {"verified", "unverified", "incomplete"}


def _iso_date(value: Any, field: str) -> str:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{field} must be a valid date")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a valid date") from exc
    if pd.isna(parsed):
        raise ValueError(f"{field} must be a valid date")
    return parsed.date().isoformat()


@dataclass(frozen=True)
class ConstituentRecord:
    """One explicitly sourced membership/status interval for a ticker."""

    ticker: str
    exchange: str
    start: str
    end: str | None = None
    status: str = "active"

    def __post_init__(self) -> None:
        ticker = str(self.ticker).strip().upper()
        exchange = str(self.exchange).strip().upper()
        if not ticker:
            raise ValueError("ticker must be a non-empty string")
        if not exchange:
            raise ValueError("exchange must be a non-empty string")
        start = _iso_date(self.start, "start")
        end = None if self.end is None or str(self.end).strip() == "" else _iso_date(
            self.end, "end"
        )
        if end is not None and end < start:
            raise ValueError("end cannot precede start")
        status = str(self.status).strip().lower()
        if status not in _RECORD_STATUSES:
            accepted = ", ".join(sorted(_RECORD_STATUSES))
            raise ValueError(f"status must be one of: {accepted}")
        object.__setattr__(self, "ticker", ticker)
        object.__setattr__(self, "exchange", exchange)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "status", status)

    def includes(self, asof: Any) -> bool:
        day = _iso_date(asof, "asof")
        if self.start > day:
            return False
        if self.end is not None and day > self.end:
            return False
        return True

    def is_eligible(self, asof: Any) -> bool:
        if not self.includes(asof):
            return False
        return self.status == "active"


@dataclass(frozen=True)
class UniverseSnapshot:
    """Immutable point-in-time view of membership, statuses and provenance."""

    universe_name: str
    asof: str
    source: str
    verification_status: str
    records: tuple[ConstituentRecord, ...]
    fingerprint_sha256: str

    @property
    def members(self) -> tuple[str, ...]:
        return tuple(record.ticker for record in self.records)

    @property
    def eligible_tickers(self) -> tuple[str, ...]:
        return tuple(record.ticker for record in self.records if record.status == "active")

    @property
    def excluded_by_status(self) -> dict[str, list[str]]:
        excluded: dict[str, list[str]] = {}
        for record in self.records:
            if record.status != "active":
                excluded.setdefault(record.status, []).append(record.ticker)
        return {
            status: sorted(tickers)
            for status, tickers in sorted(excluded.items())
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "universe_name": self.universe_name,
            "asof": self.asof,
            "source": self.source,
            "verification_status": self.verification_status,
            "records": [asdict(record) for record in self.records],
            "members": list(self.members),
            "eligible_tickers": list(self.eligible_tickers),
            "excluded_by_status": self.excluded_by_status,
            "fingerprint_sha256": self.fingerprint_sha256,
        }


class PointInTimeUniverse:
    """Load, validate and query sourced historical membership intervals.

    The legacy constructor remains supported. Legacy universes default to
    ``unverified`` so missing provenance cannot accidentally be represented as
    verified history.
    """

    def __init__(
        self,
        name: str,
        records: Iterable[ConstituentRecord],
        source: str,
        coverage: Mapping[str, str | None] | None = None,
        *,
        verification_status: str = "unverified",
        dataset_id: str | None = None,
        retrieved_at: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        normalized_name = str(name).strip()
        normalized_source = str(source).strip()
        if not normalized_name:
            raise ValueError("universe name must be non-empty")
        if not normalized_source:
            raise ValueError("universe source must be non-empty")
        status = str(verification_status).strip().lower()
        if status not in _VERIFICATION_STATUSES:
            raise ValueError(
                "verification_status must be verified, unverified or incomplete"
            )
        if isinstance(records, (str, bytes)):
            raise ValueError("records must be an iterable of ConstituentRecord values")
        record_values = tuple(records)
        if any(not isinstance(record, ConstituentRecord) for record in record_values):
            raise ValueError("records must contain ConstituentRecord values")
        if coverage is not None and not isinstance(coverage, Mapping):
            raise ValueError("coverage must be a mapping")
        coverage_values: dict[str, Any] = dict(coverage or {})
        for key in ("start", "end"):
            raw = coverage_values.get(key)
            coverage_values[key] = None if raw is None else _iso_date(raw, f"coverage.{key}")
        if (
            coverage_values["start"] is not None
            and coverage_values["end"] is not None
            and coverage_values["end"] < coverage_values["start"]
        ):
            raise ValueError("coverage.end cannot precede coverage.start")
        for field_name, value in (("provenance", provenance), ("metadata", metadata)):
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"{field_name} must be a mapping")
        if retrieved_at is not None:
            try:
                retrieved_at = pd.Timestamp(retrieved_at).isoformat()
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("retrieved_at must be a valid timestamp") from exc
        self.name = normalized_name
        self.records = record_values
        self.source = normalized_source
        self.coverage = coverage_values
        self.verification_status = status
        self.dataset_id = None if dataset_id is None else str(dataset_id).strip()
        self.retrieved_at = retrieved_at
        self.provenance = dict(provenance or {})
        self.metadata = dict(metadata or {})

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PointInTimeUniverse":
        if not isinstance(payload, Mapping):
            raise ValueError("universe payload must be a mapping")
        raw_records = payload.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("universe records must be a list")
        records: list[ConstituentRecord] = []
        for position, row in enumerate(raw_records):
            if not isinstance(row, Mapping):
                raise ValueError(f"universe record {position} must be a mapping")
            try:
                records.append(ConstituentRecord(
                    ticker=row["ticker"],
                    exchange=row["exchange"],
                    start=row["start"],
                    end=row.get("end"),
                    status=row.get("status", "active"),
                ))
            except KeyError as exc:
                raise ValueError(
                    f"universe record {position} missing required field {exc.args[0]!r}"
                ) from exc
        return cls(
            name=payload.get("name", ""),
            records=records,
            source=payload.get("source", ""),
            coverage=payload.get("coverage"),
            verification_status=payload.get("verification_status", "unverified"),
            dataset_id=payload.get("dataset_id"),
            retrieved_at=payload.get("retrieved_at"),
            provenance=payload.get("provenance"),
            metadata=payload.get("metadata"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "PointInTimeUniverse":
        source_path = Path(path)
        with source_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        name: str,
        source: str,
        verification_status: str = "unverified",
        coverage: Mapping[str, str | None] | None = None,
        dataset_id: str | None = None,
        retrieved_at: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "PointInTimeUniverse":
        source_path = Path(path)
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"ticker", "exchange", "start"}
            headers = set(reader.fieldnames or ())
            missing = required - headers
            if missing:
                raise ValueError(
                    f"membership CSV missing columns: {', '.join(sorted(missing))}"
                )
            records = [
                ConstituentRecord(
                    ticker=row["ticker"],
                    exchange=row["exchange"],
                    start=row["start"],
                    end=row.get("end") or None,
                    status=row.get("status") or "active",
                )
                for row in reader
            ]
        return cls(
            name=name,
            records=records,
            source=source,
            coverage=coverage,
            verification_status=verification_status,
            dataset_id=dataset_id,
            retrieved_at=retrieved_at,
            provenance=provenance,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1",
            "name": self.name,
            "source": self.source,
            "verification_status": self.verification_status,
            "dataset_id": self.dataset_id,
            "retrieved_at": self.retrieved_at,
            "coverage": dict(self.coverage),
            "provenance": dict(self.provenance),
            "metadata": dict(self.metadata),
            "records": [asdict(record) for record in self.records],
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @property
    def fingerprint_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def write_json(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.canonical_json() + "\n", encoding="utf-8")
        return output.resolve()

    def constituents_at(self, asof: Any) -> tuple[ConstituentRecord, ...]:
        day = _iso_date(asof, "asof")
        return tuple(record for record in self.records if record.includes(day))

    def tickers_at(self, asof: Any) -> tuple[str, ...]:
        """Return all recorded members, including suspended/terminal statuses."""
        return tuple(record.ticker for record in self.constituents_at(asof))

    def eligible_tickers_at(self, asof: Any) -> tuple[str, ...]:
        """Return members explicitly marked active at the decision date."""
        return tuple(
            record.ticker
            for record in self.constituents_at(asof)
            if record.status == "active"
        )

    def snapshot_at(self, asof: Any) -> UniverseSnapshot:
        day = _iso_date(asof, "asof")
        records = tuple(sorted(
            self.constituents_at(day),
            key=lambda record: (record.ticker, record.exchange, record.status),
        ))
        serialized = {
            "universe": self.name,
            "asof": day,
            "source": self.source,
            "verification_status": self.verification_status,
            "records": [asdict(record) for record in records],
        }
        digest = hashlib.sha256(json.dumps(
            serialized, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest()
        return UniverseSnapshot(
            universe_name=self.name,
            asof=day,
            source=self.source,
            verification_status=self.verification_status,
            records=records,
            fingerprint_sha256=digest,
        )

    def asset_availability(
        self,
        ticker: str,
        start: Any,
        end: Any,
    ) -> dict[str, Any]:
        """Describe sourced membership intervals and coverage for one requested asset."""
        ticker = str(ticker).strip().upper()
        if not ticker:
            raise ValueError("ticker must be non-empty")
        first = _iso_date(start, "start")
        last = _iso_date(end, "end")
        if last < first:
            raise ValueError("end cannot precede start")
        records = [
            record for record in self.records
            if record.ticker == ticker
            and (record.end is None or record.end >= first)
            and record.start <= last
        ]
        records.sort(key=lambda record: (record.start, record.end or "9999-12-31"))
        coverage_start = self.coverage.get("start")
        coverage_end = self.coverage.get("end")
        coverage_complete = (
            coverage_start is not None
            and coverage_end is not None
            and coverage_start <= first
            and coverage_end >= last
        )
        return {
            "ticker": ticker,
            "requested_period": {"start": first, "end": last},
            "records": [asdict(record) for record in records],
            "has_membership_record": bool(records),
            "coverage_complete": bool(coverage_complete),
            "verification_status": self.verification_status,
            "warnings": (
                [] if records else ["no sourced membership record overlaps requested period"]
            ) + (
                [] if coverage_complete else ["universe source coverage does not span requested period"]
            ),
        }

    def validate_assets_at(
        self,
        target_weights: pd.DataFrame,
        *,
        require_verified: bool = False,
    ) -> dict[str, Any]:
        """Validate positive target weights against membership on each decision date."""
        if not isinstance(target_weights, pd.DataFrame):
            raise ValueError("target_weights must be a DataFrame")
        if not isinstance(target_weights.index, pd.DatetimeIndex):
            raise ValueError("target weight dates must use a DatetimeIndex")
        if target_weights.index.hasnans or target_weights.index.has_duplicates:
            raise ValueError("target weight dates must be non-missing and unique")
        if not target_weights.index.is_monotonic_increasing:
            raise ValueError("target weight dates must be sorted")
        if target_weights.columns.has_duplicates:
            raise ValueError("target weight asset columns must be unique")
        if require_verified and self.verification_status != "verified":
            raise ValueError(
                "portfolio eligibility requires a verified point-in-time universe"
            )
        values = target_weights.apply(pd.to_numeric, errors="coerce")
        invalid_text = values.isna() & ~target_weights.isna()
        if invalid_text.any().any():
            raise ValueError("target weights must be numeric or missing")
        numeric_values = values.to_numpy(dtype=float)
        if not np.isfinite(numeric_values[~np.isnan(numeric_values)]).all():
            raise ValueError("target weights must be finite")
        violations: list[dict[str, str]] = []
        for decision_date, row in values.iterrows():
            nonzero = row.dropna()
            if not len(nonzero):
                continue
            if not nonzero.map(lambda value: float(value) >= 0).all():
                raise ValueError("target weights must be finite and nonnegative")
            active = set(self.eligible_tickers_at(decision_date))
            for ticker, weight in nonzero.items():
                if float(weight) > 0 and str(ticker).strip().upper() not in active:
                    violations.append({
                        "date": _iso_date(decision_date, "decision date"),
                        "ticker": str(ticker),
                        "reason": "not an active member at the target decision date",
                    })
        return {
            "valid": not violations,
            "universe": self.name,
            "verification_status": self.verification_status,
            "record_count": len(self.records),
            "checked_decision_dates": int(len(target_weights)),
            "violations": violations,
            "warnings": (
                [] if self.verification_status == "verified"
                else [f"universe membership is {self.verification_status}, not verified"]
            ),
        }

    def diagnostics(self, expected_tickers: Iterable[str] | None = None) -> dict[str, Any]:
        """Return deterministic structural, coverage and missing-history diagnostics."""
        errors: list[str] = []
        warnings: list[str] = []
        by_ticker: dict[str, list[ConstituentRecord]] = {}
        for record in self.records:
            by_ticker.setdefault(record.ticker, []).append(record)
        overlaps: list[dict[str, str]] = []
        for ticker, ticker_records in sorted(by_ticker.items()):
            ordered = sorted(
                ticker_records,
                key=lambda record: (record.start, record.end or "9999-12-31"),
            )
            for previous, current in zip(ordered, ordered[1:]):
                previous_end = previous.end or "9999-12-31"
                if current.start <= previous_end:
                    overlaps.append({
                        "ticker": ticker,
                        "first_start": previous.start,
                        "first_end": previous.end or "",
                        "second_start": current.start,
                        "second_end": current.end or "",
                    })
        if overlaps:
            errors.append(f"{len(overlaps)} overlapping membership interval(s)")
        if not self.records:
            warnings.append("universe contains no membership records")
        if self.verification_status != "verified":
            warnings.append(f"membership source is {self.verification_status}")
        if self.coverage["start"] is None or self.coverage["end"] is None:
            warnings.append("coverage start/end are incomplete")
        missing_tickers: list[str] = []
        if expected_tickers is not None:
            expected = {
                str(ticker).strip().upper()
                for ticker in expected_tickers
                if str(ticker).strip()
            }
            missing_tickers = sorted(expected - set(by_ticker))
            if missing_tickers:
                warnings.append(
                    f"no historical membership records for: {', '.join(missing_tickers)}"
                )
        return {
            "universe": self.name,
            "verification_status": self.verification_status,
            "record_count": len(self.records),
            "unique_ticker_count": len(by_ticker),
            "coverage": dict(self.coverage),
            "overlaps": overlaps,
            "missing_tickers": missing_tickers,
            "errors": errors,
            "warnings": warnings,
            "valid": not errors,
        }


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
