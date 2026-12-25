# Unified research report schema

The `reporting` package defines a shared, strict report envelope for portfolio,
canonical evaluation, forecast, validation and research outputs. It provides
version checks, lossless legacy adaptation, JSON serialization and Markdown
rendering. The envelope standardizes report identity and metadata; it does not
force every report family to use identical analytical sections.

## Schema version 1

The current schema identifier is `stockforge.research-report`, version `1`.
Required fields include:

- `report_schema` and `schema_version`
- non-empty `report_id` and `report_type`
- `generated_at` as an ISO timestamp or `null`
- object-valued `metadata` and `sections`
- string arrays `warnings` and `limitations`
- optional object-valued `source_payload`

Family-specific keys can be kept in the envelope as extensions. Scientific
Python values such as NumPy scalars, arrays, pandas Series/DataFrames, timestamps
and tuples are normalized deterministically. NaN, infinity, unsupported values,
non-string mapping keys, and incompatible field shapes raise
`ReportValidationError`; strict serialization does not replace them with null or
string representations.

```python
from reporting.models import ReportModel, validate_report
from reporting.serialization import export_report, render_report_markdown

report = ReportModel(
    report_type="Example portfolio analysis",
    metadata={"market": "United States", "input_fingerprint": "sha256:..."},
    sections={"performance": {"total_return": 0.12}},
    warnings=["Synthetic demonstration data only."],
).to_dict()

validated = validate_report(report)
export_report(validated, "results/example.json")
markdown = render_report_markdown(validated)
```

When no ID is supplied, `ReportModel` derives a stable ID from report content and
metadata. A caller that needs a stable identifier across generated timestamps
should provide one from the relevant configuration and input fingerprints.

## Migration and compatibility

`migrate_report()` recognizes the report shapes supported by the adapters:
canonical evaluation v1, forecast evaluation v1, multi-market forecast v1,
PortfolioEngineV3 v3, unversioned research reports, unversioned validation
reports and unversioned experiment results. It does not guess arbitrary shapes.

For known legacy reports, the adapter:

1. maps known fields into the shared metadata/sections envelope;
2. records the source family and source/target schema versions;
3. retains the complete original input under `source_payload`; and
4. returns diagnostics, including migration warnings.

An unrecognized legacy report or unsupported declared version raises
`ReportMigrationError`. A current-schema report is validated as-is. The adapter
does not silently discard unknown fields. Consumers should retain the original
file and review diagnostics before replacing a stored artifact.

CLI:

```bash
python stockforge.py research-data report validate old_report.json
python stockforge.py research-data report migrate old_report.json \
  --output migrated_report.json
```

Migration output is strict JSON. Markdown export is a human-readable view and
does not replace the machine-readable source payload.

## Integration and limits

Existing canonical evaluations, PortfolioEngineV3 reports, forecast evaluations,
validation reports and research report generation now expose the common report
view while retaining their established result keys for compatibility. The
dashboard research report validates the schema before displaying the schema
identifier and offering JSON download.

This is schema version 1, not a promise that every historical report is
migratable. Future breaking schema changes require a new version and an explicit
adapter. Migration preserves information but cannot reconstruct missing
historical metadata or establish the correctness of source calculations.
