# Point-in-time universes

StockForge accepts sourced membership intervals; it does not reconstruct past index
constituents from today's ticker list or infer membership from price availability.
This keeps the universe contract provider-neutral and makes the evidence boundary
visible: the caller supplies the history, provenance and verification status.

## Membership contract

`data.universe.ConstituentRecord` describes one ticker/exchange interval:

- `start` and optional `end` are inclusive calendar dates.
- `status` is `active`, `suspended`, `delisted`, `acquired`, `merged` or `inactive`.
- Only an `active` record is eligible for a new allocation decision. Other statuses
  remain queryable so historical events are not erased.
- An open-ended `end` means the source has not recorded an end date; it is not proof
  that an asset still trades today.

`PointInTimeUniverse` adds a name, source, coverage bounds, verification status,
dataset ID, retrieval timestamp, provenance and arbitrary metadata. Legacy
construction remains possible, but defaults to `unverified`. Verification is an
assertion about the supplied records, not an independent StockForge audit.

Membership intervals for one ticker may not overlap. `diagnostics()` identifies
overlaps, incomplete coverage, unverified status and requested tickers with no
historical record. A clean structural report does not establish that the source is
historically complete or factually correct.

## CSV and JSON files

Membership CSV requires `ticker`, `exchange` and `start`; `end` and `status` are
optional. Example:

```csv
ticker,exchange,start,end,status
AAA,NYSE,2010-01-04,2018-06-29,delisted
BBB,NASDAQ,2014-03-10,,active
```

The CSV importer requires caller-supplied source and verification metadata:

```python
from data.universe import PointInTimeUniverse

universe = PointInTimeUniverse.from_csv(
    "members.csv",
    name="Example historical universe",
    source="licensed constituent archive, release 2024-01",
    verification_status="verified",
    coverage={"start": "2010-01-01", "end": "2024-01-01"},
    dataset_id="example-members-2024-01",
    provenance={"license": "internal research use"},
)
snapshot = universe.snapshot_at("2016-05-02")
print(snapshot.eligible_tickers)
print(snapshot.fingerprint_sha256)
```

`write_json()` exports a canonical JSON manifest. Its SHA-256 fingerprint is
calculated from the serialized contract and records, so changes to source,
verification, metadata or membership change the identity. Load it with
`PointInTimeUniverse.from_json()`. JSON manifests currently use schema version
`"1"`; unknown fields are not treated as a migration mechanism.

The CLI can inspect either representation and optionally report a dated snapshot:

```bash
python stockforge.py research-data universe \
  --csv members.csv --name "Example historical universe" \
  --source "licensed archive" --verification-status verified \
  --coverage-start 2010-01-01 --coverage-end 2024-01-01 \
  --expected-ticker AAA --expected-ticker BBB --asof 2016-05-02
```

## Eligibility checks and integration

`validate_assets_at(target_weights)` checks every positive target on its decision
date against active membership. Zero and missing weights do not create a position;
negative weights are rejected by this long-only membership contract. Use
`require_verified=True` when the caller's policy requires verified records.
Diagnostics include membership violations and warnings when records are
unverified. `asset_availability()` reports overlapping source intervals and
whether declared universe coverage spans a requested period.

`PortfolioEngineV3.evaluate(..., universe=..., require_verified_universe=True)`
checks the supplied target history before simulation. Its default is strict when
a universe is provided: an unverified source is rejected unless the caller
explicitly relaxes that requirement. This only prevents decisions outside the
provided records; it cannot detect missing securities or retrospectively validate
the constituent provider.

The historical validation runner applies the same engine check. Its configuration
defaults to requiring a verified universe when one is attached. It does not
fabricate delisting prices, cash proceeds, merger consideration or suspended-asset
marks. Those require correctly sourced price/action data from the caller.

## Limitations

- StockForge ships no authoritative point-in-time constituent history.
- Verification status is metadata supplied by the researcher; no source is
  contacted or audited.
- Membership dates are calendar dates. Market sessions and timezone policies
  remain the responsibility of the data/evaluation layer.
- Delisted, acquired, merged and suspended states are retained as records, but
  their economic outcomes are not synthesized.
- Universe fingerprints make a dataset reproducible, not survivorship-bias-free
  unless the underlying records are complete and point-in-time correct.
