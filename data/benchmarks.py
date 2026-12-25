"""Provider-neutral benchmark data, validation and date-alignment contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from data.dataset import fingerprint_dataset
from data.evaluation import BENCHMARKS, BenchmarkDefinition


_INDEX_LEVEL_TYPES = {"price_index", "total_return_index"}
_RETURN_TYPES = {"price_return", "total_return"}
_DATA_KINDS = {"index_levels", "returns"}
_VERIFICATION_STATUSES = {"verified", "unverified", "incomplete"}
_ALIGNMENT_MODES = {"strict", "intersection"}


def _normalize_status(status: str) -> str:
    value = str(status).strip().lower()
    if value not in _VERIFICATION_STATUSES:
        raise ValueError(
            "verification_status must be verified, unverified or incomplete"
        )
    return value


def _validated_series(values: pd.Series, name: str) -> pd.Series:
    if not isinstance(values, pd.Series) or values.empty:
        raise ValueError(f"{name} must be a non-empty pandas Series")
    if not isinstance(values.index, pd.DatetimeIndex):
        raise ValueError(f"{name} index must be a DatetimeIndex")
    if values.index.hasnans:
        raise ValueError(f"{name} dates cannot be missing")
    if values.index.has_duplicates:
        raise ValueError(f"{name} dates must be unique")
    if not values.index.is_monotonic_increasing:
        raise ValueError(f"{name} dates must be sorted")
    converted = pd.to_numeric(values, errors="coerce")
    invalid = converted.isna() & ~values.isna()
    if invalid.any():
        raise ValueError(f"{name} values must be numeric")
    if converted.isna().any():
        raise ValueError(f"{name} values cannot contain missing observations")
    numeric = converted.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} values must be finite")
    return pd.Series(numeric, index=values.index, name=values.name, dtype=float)


@dataclass(frozen=True)
class BenchmarkDataset:
    """Validated price-index levels or returns with explicit source metadata."""

    definition: BenchmarkDefinition
    values: pd.Series
    data_kind: str
    source: str
    verification_status: str = "unverified"
    provenance: Mapping[str, Any] = field(default_factory=dict)
    retrieved_at: str | None = None
    dataset_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.definition, BenchmarkDefinition):
            raise ValueError("definition must be a BenchmarkDefinition")
        kind = str(self.data_kind).strip().lower()
        if kind not in _DATA_KINDS:
            raise ValueError("data_kind must be index_levels or returns")
        expected_types = _INDEX_LEVEL_TYPES if kind == "index_levels" else _RETURN_TYPES
        if self.definition.return_type not in expected_types:
            expected = ", ".join(sorted(expected_types))
            raise ValueError(
                f"{kind} requires a benchmark return_type in: {expected}"
            )
        source = str(self.source).strip()
        if not source:
            raise ValueError("benchmark source must be non-empty")
        status = _normalize_status(self.verification_status)
        if not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be a mapping")
        values = _validated_series(self.values, "benchmark values")
        if kind == "index_levels":
            if (values <= 0).any():
                raise ValueError("benchmark index levels must be positive")
        else:
            if (values < -1).any():
                raise ValueError("simple benchmark returns cannot be below -100%")
        retrieved_at = self.retrieved_at
        if retrieved_at is not None:
            try:
                retrieved_at = pd.Timestamp(retrieved_at).isoformat()
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("retrieved_at must be a valid timestamp") from exc
        dataset_id = None if self.dataset_id is None else str(self.dataset_id).strip()
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "data_kind", kind)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "verification_status", status)
        object.__setattr__(self, "provenance", dict(self.provenance))
        object.__setattr__(self, "retrieved_at", retrieved_at)
        object.__setattr__(self, "dataset_id", dataset_id)

    @property
    def observations(self) -> pd.Series:
        """Return simple period returns without filling absent values."""
        if self.data_kind == "returns":
            return self.values.copy()
        returns = self.values.pct_change(fill_method=None).iloc[1:]
        returns.name = self.definition.key
        return returns

    @property
    def fingerprint_sha256(self) -> str:
        frame = self.values.to_frame(name="value")
        frame.index.name = "date"
        return fingerprint_dataset(frame)

    def compatibility_report(
        self,
        *,
        market: str,
        currency: str,
        return_convention: str | None = None,
        require_verified: bool = False,
    ) -> dict[str, Any]:
        """Check market, currency, return-convention and provenance compatibility."""
        errors: list[str] = []
        warnings: list[str] = []
        if str(market).strip().casefold() != self.definition.market.casefold():
            errors.append(
                f"benchmark market {self.definition.market!r} does not match {market!r}"
            )
        if str(currency).strip().upper() != self.definition.currency.upper():
            errors.append(
                f"benchmark currency {self.definition.currency!r} does not match {currency!r}"
            )
        if return_convention is not None:
            requested = str(return_convention).strip().lower()
            benchmark_convention = self.definition.return_type
            equivalent = {
                "price_return": {"price_return", "price_index"},
                "total_return": {"total_return", "total_return_index"},
                "price_index": {"price_return", "price_index"},
                "total_return_index": {"total_return", "total_return_index"},
            }
            if requested not in equivalent:
                errors.append(f"unsupported portfolio return convention {requested!r}")
            elif benchmark_convention not in equivalent[requested]:
                errors.append(
                    "benchmark and portfolio return conventions differ: "
                    f"{benchmark_convention!r} versus {requested!r}"
                )
        if self.verification_status != "verified":
            message = f"benchmark data are {self.verification_status}"
            if require_verified:
                errors.append(message)
            else:
                warnings.append(message)
        return {
            "compatible": not errors,
            "benchmark_id": self.definition.key,
            "market": self.definition.market,
            "currency": self.definition.currency,
            "return_type": self.definition.return_type,
            "verification_status": self.verification_status,
            "errors": errors,
            "warnings": warnings,
        }

    def to_manifest(self, data_file: str | None = None) -> dict[str, Any]:
        definition = self.definition
        return {
            "schema_version": "1",
            "dataset_id": self.dataset_id,
            "benchmark_id": definition.key,
            "name": definition.name,
            "market": definition.market,
            "currency": definition.currency,
            "symbol": definition.symbol,
            "return_type": definition.return_type,
            "source_status": definition.source_status,
            "data_kind": self.data_kind,
            "source": self.source,
            "verification_status": self.verification_status,
            "retrieved_at": self.retrieved_at,
            "coverage": {
                "start": self.values.index[0].date().isoformat(),
                "end": self.values.index[-1].date().isoformat(),
                "observations": len(self.values),
            },
            "provenance": dict(self.provenance),
            "fingerprint_sha256": self.fingerprint_sha256,
            "data_file": data_file,
            "value_column": "value",
            "date_column": "date",
        }

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        definition: BenchmarkDefinition,
        data_kind: str,
        source: str,
        verification_status: str = "unverified",
        date_column: str = "date",
        value_column: str = "close",
        provenance: Mapping[str, Any] | None = None,
        retrieved_at: str | None = None,
        dataset_id: str | None = None,
    ) -> "BenchmarkDataset":
        source_path = Path(path)
        try:
            frame = pd.read_csv(source_path)
        except (OSError, pd.errors.ParserError) as exc:
            raise ValueError(f"cannot read benchmark CSV {source_path}: {exc}") from exc
        missing_columns = {date_column, value_column} - set(frame.columns)
        if missing_columns:
            raise ValueError(
                "benchmark CSV missing columns: "
                + ", ".join(sorted(missing_columns))
            )
        parsed_dates = pd.to_datetime(frame[date_column], errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError("benchmark CSV contains invalid or missing dates")
        values = pd.to_numeric(frame[value_column], errors="coerce")
        if values.isna().any():
            raise ValueError("benchmark CSV contains missing or non-numeric values")
        series = pd.Series(
            values.to_numpy(dtype=float),
            index=pd.DatetimeIndex(parsed_dates),
            name=definition.key,
        )
        return cls(
            definition=definition,
            values=series,
            data_kind=data_kind,
            source=source,
            verification_status=verification_status,
            provenance=provenance or {},
            retrieved_at=retrieved_at,
            dataset_id=dataset_id,
        )

    @classmethod
    def from_manifest(cls, path: str | Path) -> "BenchmarkDataset":
        manifest_path = Path(path).resolve()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read benchmark manifest {manifest_path}: {exc}") from exc
        if not isinstance(manifest, Mapping):
            raise ValueError("benchmark manifest must be a JSON object")
        data_file = manifest.get("data_file")
        if not isinstance(data_file, str) or not data_file.strip():
            raise ValueError("benchmark manifest requires a data_file")
        data_path = Path(data_file)
        if data_path.is_absolute() or data_path.name != data_file or data_file in {".", ".."}:
            raise ValueError("benchmark data_file must name a file beside its manifest")
        definition = BenchmarkDefinition(
            key=str(manifest.get("benchmark_id", "")),
            name=str(manifest.get("name", "")),
            market=str(manifest.get("market", "")),
            currency=str(manifest.get("currency", "")),
            symbol=manifest.get("symbol"),
            return_type=str(manifest.get("return_type", "")),
            source_status=str(manifest.get("source_status", "")),
        )
        dataset = cls.from_csv(
            manifest_path.parent / data_file,
            definition=definition,
            data_kind=str(manifest.get("data_kind", "")),
            source=str(manifest.get("source", "")),
            verification_status=str(manifest.get("verification_status", "unverified")),
            date_column=str(manifest.get("date_column", "date")),
            value_column=str(manifest.get("value_column", "value")),
            provenance=manifest.get("provenance", {}),
            retrieved_at=manifest.get("retrieved_at"),
            dataset_id=manifest.get("dataset_id"),
        )
        expected = manifest.get("fingerprint_sha256")
        if expected and dataset.fingerprint_sha256 != expected:
            raise ValueError("benchmark dataset fingerprint mismatch")
        return dataset

    def write(self, directory: str | Path, stem: str | None = None) -> tuple[Path, Path]:
        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_stem = stem or self.dataset_id or self.definition.key
        if Path(file_stem).name != file_stem or file_stem in {"", ".", ".."}:
            raise ValueError("benchmark output stem must be a filename-safe name")
        data_path = output_dir / f"{file_stem}.csv"
        manifest_path = output_dir / f"{file_stem}.manifest.json"
        frame = self.values.rename("value").rename_axis("date").to_frame()
        frame.to_csv(data_path, index=True, date_format="%Y-%m-%d")
        manifest_path.write_text(
            json.dumps(
                self.to_manifest(data_path.name),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )
        return data_path, manifest_path


@dataclass(frozen=True)
class BenchmarkAlignment:
    """Common-date return observations and a transparent coverage report."""

    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    report: Mapping[str, Any]


def _validate_return_observations(values: pd.Series, name: str) -> pd.Series:
    series = _validated_series(values, name)
    if (series < -1).any():
        raise ValueError(f"{name} cannot contain simple returns below -100%")
    return series


def align_benchmark_returns(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    mode: str = "strict",
) -> BenchmarkAlignment:
    """Align return series with strict coverage by default and explicit intersection.

    In intersection mode, observations on dates that appear in only one series
    are excluded. The report names those dates and quantifies the reduced
    coverage; it does not imply the remaining observations span the full period.
    """
    selected_mode = str(mode).strip().lower()
    if selected_mode not in _ALIGNMENT_MODES:
        raise ValueError("alignment mode must be strict or intersection")
    portfolio = _validate_return_observations(portfolio_returns, "portfolio returns")
    benchmark = _validate_return_observations(benchmark_returns, "benchmark returns")
    if str(portfolio.index.tz) != str(benchmark.index.tz):
        raise ValueError("portfolio and benchmark dates must use matching time zones")
    matched = portfolio.index.intersection(benchmark.index).sort_values()
    excluded_portfolio = portfolio.index.difference(benchmark.index).sort_values()
    excluded_benchmark = benchmark.index.difference(portfolio.index).sort_values()
    if not len(matched):
        raise ValueError("portfolio and benchmark have no common observation dates")
    if selected_mode == "strict" and len(excluded_portfolio):
        missing_dates = [value.isoformat() for value in excluded_portfolio[:10]]
        raise ValueError(
            "strict benchmark alignment requires an observation for every portfolio date; "
            f"missing {len(excluded_portfolio)} date(s), first: {', '.join(missing_dates)}"
        )
    portfolio_aligned = portfolio.loc[matched].copy()
    benchmark_aligned = benchmark.loc[matched].copy()
    portfolio_coverage = len(matched) / len(portfolio)
    benchmark_coverage = len(matched) / len(benchmark)
    report = {
        "alignment_mode": selected_mode,
        "portfolio_observation_count": int(len(portfolio)),
        "benchmark_observation_count": int(len(benchmark)),
        "matched_date_count": int(len(matched)),
        "excluded_portfolio_dates": [value.isoformat() for value in excluded_portfolio],
        "excluded_benchmark_dates": [value.isoformat() for value in excluded_benchmark],
        "portfolio_coverage_pct": float(100 * portfolio_coverage),
        "benchmark_coverage_pct": float(100 * benchmark_coverage),
        "first_matched_date": matched[0].isoformat(),
        "last_matched_date": matched[-1].isoformat(),
        "covers_full_portfolio_period": len(excluded_portfolio) == 0,
        "limitations": (
            []
            if selected_mode == "strict"
            else [
                "Common-date intersection omits observations outside the matched dates.",
                "Benchmark-relative metrics describe only the matched sample, not the full portfolio period.",
            ]
        ),
    }
    return BenchmarkAlignment(
        portfolio_returns=portfolio_aligned,
        benchmark_returns=benchmark_aligned,
        report=report,
    )


class BenchmarkRegistry:
    """Registry for definitions and user-supplied benchmark datasets."""

    def __init__(
        self,
        definitions: Iterable[BenchmarkDefinition] | None = None,
    ) -> None:
        self._definitions: dict[str, BenchmarkDefinition] = {}
        self._datasets: dict[str, BenchmarkDataset] = {}
        initial = definitions
        if initial is None:
            initial = (
                definition
                for market_definitions in BENCHMARKS.values()
                for definition in market_definitions.values()
            )
        for definition in initial:
            self.register_definition(definition)

    def register_definition(self, definition: BenchmarkDefinition, *, replace: bool = False) -> None:
        if not isinstance(definition, BenchmarkDefinition):
            raise ValueError("definition must be a BenchmarkDefinition")
        key = str(definition.key).strip().lower()
        if not key:
            raise ValueError("benchmark key must be non-empty")
        if not str(definition.market).strip() or not str(definition.currency).strip():
            raise ValueError("benchmark market and currency must be non-empty")
        if definition.return_type not in _INDEX_LEVEL_TYPES | _RETURN_TYPES:
            raise ValueError(f"unsupported benchmark return_type {definition.return_type!r}")
        if key in self._definitions and not replace:
            raise ValueError(f"benchmark {key!r} is already registered")
        if key in self._datasets and replace:
            self._datasets.pop(key)
        self._definitions[key] = definition

    def register_dataset(self, dataset: BenchmarkDataset, *, replace: bool = False) -> None:
        if not isinstance(dataset, BenchmarkDataset):
            raise ValueError("dataset must be a BenchmarkDataset")
        key = dataset.definition.key.strip().lower()
        registered = self._definitions.get(key)
        if registered is None:
            self.register_definition(dataset.definition)
        elif registered != dataset.definition:
            raise ValueError(
                f"dataset definition for {key!r} conflicts with the registered benchmark"
            )
        if key in self._datasets and not replace:
            raise ValueError(f"benchmark dataset {key!r} is already registered")
        self._datasets[key] = dataset

    def definition(self, key: str) -> BenchmarkDefinition:
        normalized = str(key).strip().lower()
        if normalized not in self._definitions:
            raise KeyError(f"benchmark definition not found: {key}")
        return self._definitions[normalized]

    def dataset(self, key: str) -> BenchmarkDataset:
        normalized = str(key).strip().lower()
        if normalized not in self._datasets:
            raise KeyError(f"benchmark dataset not found: {key}")
        return self._datasets[normalized]

    def list_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                **asdict(definition),
                "has_data": key in self._datasets,
                "verification_status": (
                    self._datasets[key].verification_status if key in self._datasets else None
                ),
                "source": (
                    self._datasets[key].source if key in self._datasets else definition.source_status
                ),
            }
            for key, definition in sorted(self._definitions.items())
        ]
