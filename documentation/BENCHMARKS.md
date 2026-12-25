# Benchmark data and alignment

`data.benchmarks` supplies a shared, provider-neutral definition, dataset,
registry, compatibility check and return-alignment contract. Built-in benchmark
definitions describe market conventions and symbols; StockForge does not bundle
verified historical benchmark observations. Supply the actual series and its
provenance rather than treating a symbol lookup as evidence of total-return data.

## Data types and return conventions

`BenchmarkDataset` contains a `BenchmarkDefinition`, a dated pandas Series, data
kind (`index_levels` or `returns`), source, verification status, provenance,
optional retrieval timestamp and dataset ID.

- A `price_index` or `total_return_index` definition must be paired with
  `index_levels`. Levels must be positive; `observations` computes simple
  percentage changes without filling absent dates.
- A `price_return` or `total_return` definition must be paired with `returns`.
  Simple returns below -100%, missing values, non-finite values, duplicate dates
  and unsorted dates are rejected.
- Price-return and total-return benchmarks are distinct. StockForge will not
  infer distributions or transform price return into total return.
- Market, currency and (when requested) return convention are checked by
  `compatibility_report()`. An unverified dataset is a warning unless the caller
  requires verification.

## Reproducible CSV and manifest

The input CSV has a date column and one numeric values column. A manifest records
benchmark identity, market, currency, symbol, return convention, source,
verification status, coverage, provenance, file name and dataset SHA-256.

```python
import pandas as pd
from data.benchmarks import BenchmarkDataset
from data.evaluation import BenchmarkDefinition

definition = BenchmarkDefinition(
    key="example_total_return",
    name="Example Total Return Index",
    market="United States",
    currency="USD",
    symbol="EXAMPLE-TR",
    return_type="total_return_index",
    source_status="user_supplied",
)
benchmark = BenchmarkDataset(
    definition=definition,
    values=pd.Series(levels, index=dates, name="value"),
    data_kind="index_levels",
    source="licensed benchmark export, release 2024-01",
    verification_status="verified",
    provenance={"license": "internal research use"},
)
csv_path, manifest_path = benchmark.write("data/benchmarks")
loaded = BenchmarkDataset.from_manifest(manifest_path)
assert loaded.fingerprint_sha256 == benchmark.fingerprint_sha256
```

Manifest paths are restricted to a filename beside the manifest. The reader
recomputes the dataset fingerprint and rejects a mismatch. Do not edit the data
file without regenerating the manifest. The manifest currently uses schema
version `"1"`.

The `BenchmarkRegistry` can hold definitions and separately loaded datasets. It
rejects conflicting definitions and duplicate registration unless replacement
is explicit. The registry does not download data or provide an external source.

## Strict alignment and explicit intersection

Use `align_benchmark_returns(portfolio_returns, benchmark_returns, mode=...)`.
Both series must have sorted, unique, finite `DatetimeIndex` observations with
matching timezone conventions.

- `strict` (default) requires a benchmark observation on every portfolio return
  date. Extra benchmark dates are reported but do not invalidate coverage.
- `intersection` keeps only dates present in both inputs and returns a report
  with source counts, matched count, excluded dates, coverage percentages,
  matched bounds and a limitation warning. Relative statistics then describe
  only that matched sample.
- No forward-fill, interpolation or calendar conversion is applied.

Example:

```python
from data.benchmarks import align_benchmark_returns

aligned = align_benchmark_returns(
    portfolio_returns,
    benchmark.observations,
    mode="intersection",
)
print(aligned.report["portfolio_coverage_pct"])
print(aligned.report["excluded_portfolio_dates"])
```

The CLI can inspect a manifest, check compatibility and align returns:

```bash
python stockforge.py research-data benchmark \
  --manifest data/benchmarks/example_total_return.manifest.json \
  --market "United States" --currency USD \
  --return-convention total_return --require-verified \
  --portfolio-returns portfolio_returns.csv --alignment strict
```

Portfolio CLI and dashboard benchmark-relative calculations default to strict
alignment. Their explicit `intersection` option reports coverage in the shared
report and risk result. Historical validation uses the same policy through
`HistoricalValidationConfig.benchmark_alignment`.

## Limitations

The observed benchmark series may still have revisions, survivorship, stale
prices, incomplete distributions, differing trading sessions, or licensing
restrictions. Metadata and fingerprints document supplied inputs; they do not
prove provenance or economic comparability. A benchmark mismatch is not repaired
by dropping dates unless the researcher explicitly chooses intersection mode.
