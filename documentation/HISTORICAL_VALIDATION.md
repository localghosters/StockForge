# Historical validation scenarios

`research.historical_validation` runs a reproducible evaluation of pre-supplied
portfolio targets under declared execution-cost scenarios. It reuses the
chronological partitioner and PortfolioEngineV3 rather than reimplementing
execution, cash accounting, benchmarks or portfolio reconciliation.

The runner is intentionally not an optimizer: it does not fit strategies, select
weights, or choose the best validation scenario. The caller must determine
targets and the scenario designated for the final holdout without consulting
holdout results.

## Chronology policy

`HistoricalValidationConfig` contains `ChronologySettings`, a non-empty sequence
of unique `ValidationScenario` values and a `holdout_scenario_id` naming one of
them. The chronological partition uses an initial research/training region,
validation windows and a final test/holdout region according to the supplied
settings. All configured scenarios are run on each validation fold. The final
holdout is run exactly once, using only the predeclared scenario ID.

The report contains validation-window bounds, scenario definitions, validation
results, the single holdout result, and fingerprints for each price input,
target weights, optional benchmark and optional universe. `report_id` binds the
configuration and results. The fixed target-weight history is not retrained
inside each fold, so callers must ensure targets are generated causally and do
not encode later information.

## Cost scenarios and use

Each `ValidationScenario` declares commission rate, spread, slippage, impact and
impact power. Costs are converted to the existing `ExecutionCostModel` and
applied by the canonical engine at simulated fills. These are assumptions, not
observed market costs; no quote-level market impact model is inferred.

The Python API accepts aligned OHLC inputs, target weights indexed by decision
date, optional benchmark/universe data, and optional caller-supplied regime
labels:

```python
from optimisation.chronology import ChronologySettings
from research.historical_validation import (
    HistoricalValidationConfig,
    ValidationScenario,
    run_historical_validation,
)

config = HistoricalValidationConfig(
    market="United States",
    chronology=ChronologySettings(
        validation_size=63,
        n_validation_folds=3,
        test_fraction=0.2,
    ),
    scenarios=(
        ValidationScenario("base", "Base costs", commission_rate=0.001),
        ValidationScenario(
            "stress", "Higher costs", commission_rate=0.003,
            spread_bps=5, slippage_bps=5,
        ),
    ),
    holdout_scenario_id="stress",
)
report = run_historical_validation(prices, target_weights, config)
```

Exact chronology settings depend on the dataset length and intended study; the
partitioner rejects insufficient histories. For universe checks, attach a
`PointInTimeUniverse`; verified membership is required by default. For benchmark
checks, attach a manifest-backed `BenchmarkDataset` and set benchmark alignment
explicitly. Regime labels must cover every scored date, but the runner does not
prove that labels are causal; the report marks them as caller supplied.

## CLI and persistence

`stockforge.py research-data historical --config study.json` reads paths relative
to the configuration file. The configuration object requires:

- `validation`: serialized `HistoricalValidationConfig`
- `prices`: asset-name to OHLCV CSV path mapping; each file has a `date` column
- `target_weights`: CSV with a `date` column and one target column per asset
- optional `benchmark_manifest`, `universe_json`, and `regime_labels_csv`

The command writes a schema-v1 report with `--output`, persists to the SQLite
validation store unless `--no-save` is used, and allows `--db` to select the
database path. It writes no market data and makes no network requests.

## Interpretation and limitations

- Validation scenarios characterize sensitivity under supplied assumptions;
  they do not establish which cost model will occur.
- Only one configured scenario is evaluated on the final holdout. Changing the
  scenario after seeing its result contaminates that holdout.
- The runner does not tune parameters or test a strategy family. Repeatedly
  using validation outcomes to revise strategies still creates multiple-testing
  and selection bias.
- The engine's fill and calendar conventions remain those of PortfolioEngineV3.
- A final holdout is evidence for one historical interval, not a forecast or
  profitability guarantee.
- Price data, target construction, corporate actions, benchmark provenance and
  regime causality remain caller responsibilities.
