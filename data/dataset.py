"""Versioned, immutable historical-dataset manifests and SHA-256 fingerprints."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import pandas as pd


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_data_path(directory: str | Path, data_file: str | Path) -> Path:
    directory = Path(directory).resolve()
    name = str(data_file)
    path = Path(name)
    if path.is_absolute() or path.parent != Path("."):
        raise ValueError("dataset data_file must be a filename within the dataset directory")
    resolved = (directory / path.name).resolve()
    if resolved.parent != directory:
        raise ValueError("dataset data_file escapes the dataset directory")
    return resolved


def _safe_name(value: str, field: str) -> str:
    name = str(value)
    path = Path(name)
    if not name or path.is_absolute() or path.parent != Path("."):
        raise ValueError(f"{field} must be a filename-safe name")
    return name


def fingerprint_dataset(frame: pd.DataFrame) -> str:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("dataset must be a non-empty DataFrame")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("dataset must use a DatetimeIndex")
    canonical = frame.copy().sort_index()
    canonical.index = canonical.index.map(
        lambda value: pd.Timestamp(value).strftime("%Y-%m-%d")
    )
    text = canonical.to_csv(index=True, lineterminator="\n")
    return sha256_bytes(text.encode("utf-8"))


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: str
    dataset_id: str
    market: str
    currency: str
    ticker: str
    exchange: str
    data_type: str
    provider: str
    retrieved_at: str | None
    start: str | None
    end: str | None
    fingerprint_sha256: str
    data_file: str
    data_sha256: str
    validation: dict
    provenance: dict

    def to_dict(self) -> dict:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True,
                          separators=(",", ":"))


def create_dataset_manifest(*, data_file: str | Path, dataset_id: str,
                            market: str, currency: str, ticker: str, exchange: str,
                            provider: str, frame: pd.DataFrame,
                            retrieved_at=None, validation=None, provenance=None,
                            data_type="daily_ohlcv") -> DatasetManifest:
    data_file = Path(data_file)
    if not data_file.exists():
        raise FileNotFoundError(data_file)
    dataset_id = _safe_name(dataset_id, "dataset_id")
    start = frame.index.min().isoformat() if len(frame) else None
    end = frame.index.max().isoformat() if len(frame) else None
    return DatasetManifest(
        schema_version="1",
        dataset_id=str(dataset_id),
        market=str(market),
        currency=str(currency),
        ticker=str(ticker),
        exchange=str(exchange),
        data_type=str(data_type),
        provider=str(provider),
        retrieved_at=None if retrieved_at is None else str(retrieved_at),
        start=start,
        end=end,
        fingerprint_sha256=fingerprint_dataset(frame),
        data_file=str(data_file.name),
        data_sha256=sha256_file(data_file),
        validation=dict(validation or {}),
        provenance=dict(provenance or {}),
    )


def write_dataset(directory: str | Path, manifest: DatasetManifest,
                  frame: pd.DataFrame) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data_path = _safe_data_path(directory, manifest.data_file)
    frame.sort_index().to_csv(data_path, index=True, lineterminator="\n",
                              date_format="%Y-%m-%d")
    frame_sorted = frame.sort_index()
    manifest = replace(
        manifest,
        start=frame_sorted.index.min().isoformat() if len(frame_sorted) else None,
        end=frame_sorted.index.max().isoformat() if len(frame_sorted) else None,
        fingerprint_sha256=fingerprint_dataset(frame_sorted),
        data_sha256=sha256_file(data_path),
    )
    manifest_path = directory / f"{_safe_name(manifest.dataset_id, 'dataset_id')}.manifest.json"
    manifest_path.write_text(manifest.canonical_json() + "\n", encoding="utf-8")
    return data_path, manifest_path


def load_dataset(directory: str | Path, manifest_name: str) -> tuple[pd.DataFrame, DatasetManifest]:
    directory = Path(directory)
    manifest_name = _safe_name(manifest_name, "manifest_name")
    manifest_path = directory / manifest_name
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = DatasetManifest(**payload)
    data_path = _safe_data_path(directory, manifest.data_file)
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    actual = sha256_file(data_path)
    if actual != manifest.data_sha256:
        raise ValueError("dataset SHA-256 mismatch: stored data changed")
    frame = pd.read_csv(data_path, index_col=0, parse_dates=True)
    actual_fingerprint = fingerprint_dataset(frame)
    if actual_fingerprint != manifest.fingerprint_sha256:
        raise ValueError("dataset fingerprint mismatch")
    return frame, manifest
