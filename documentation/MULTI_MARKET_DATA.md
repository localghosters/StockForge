# Multi-market research data

StockForge treats India and the United States as independent primary markets.

## Supported sources

- **Yahoo Finance / `yfinance`** is the existing optional online source for split/dividend-adjusted daily OHLCV.
- The `MarketDataProvider` interface (`data/providers.py`) defines a provider implementation contract for licensed or proprietary sources.
- Offline CSV/JSON fixtures are provided under `tests/fixtures/` for deterministic testing. They are synthetic fixtures, not market evidence.

No paid provider is required. Do not download or add a full market history until a dataset manifest and validation path are approved.

## Market definitions

`data/markets.py` defines:

| Market | Exchanges | Currency | Benchmark |
|---|---|---|---|
| India | NSE, BSE | INR | `^NSEI` (NIFTY 50) |
| United States | NYSE, NASDAQ | USD | `^GSPC` (S&P 500) |

Ticker suffixes `.NS` and `.BO` identify NSE and BSE symbols. US symbols remain independent and must include exchange identity when a market/exchange split is needed.

## Data architecture

- `data/fetch.py` remains backward compatible and returns a validated OHLCV frame.
- `YahooFinanceProvider` handles retries, rate-limit and missing/incomplete response errors.
- `data/validate.py` drops invalid OHLC rows, reports duplicates and stale data, and flags suspicious price reversions without deleting their history. It never substitutes a later close for a missing open or uses later prices to rewrite a backtest input.
- `data/trading_calendar.py` provides market-aware business-day and holiday detection.
- `data/corporate_actions.py` retains explicit dividend/split records and applies only supplied stock splits.
- `database/db.py` includes `market_prices` and `dataset_manifests` tables with market, exchange, currency and ticker identity.

Missing values are not represented as valid prices. Caller code must fail or report incomplete data explicitly.

## Historical universes

`PointInTimeUniverse` loads verified membership records with `start`, `end`, exchange and status fields.

The named universe keys are:

- `nifty50`
- `nifty500`
- `sp500`
- `russell3000`

They start empty until authoritative historical membership is supplied. The repository does not infer current constituents or fabricate delisted/acquired histories. Verified records may include NSE/BSE or NYSE/NASDAQ identities and point-in-time start/end intervals.

## Dataset provenance and reproducibility

`data/dataset.py` stores an immutable manifest separately from the actual CSV:

- schema and dataset version
- market, exchange, currency and ticker
- provider and retrieval metadata
- requested start/end
- dataset and file SHA-256 hashes
- validation and provenance summaries

Use `write_dataset()` and `load_dataset()` to persist and reload data. Loading rejects a changed file or fingerprint. A fingerprint identifies the same data; it does not replace the CSV.

Experiments should pin a manifest/dataset ID and keep validation and held-out periods untouched after selection.

## Evaluation assumptions

`data/evaluation.py` provides separate market profiles and benchmark identities. Backtests must not combine INR and USD without an explicit, disclosed FX conversion.

The repository's existing execution engine supports next-open fills. For full market evaluation:

- use next-open execution
- use the market-specific benchmark
- configure local transaction costs, spreads and slippage
- preserve warm-up history for indicators
- score folds chronologically
- evaluate the final test period once

The supplied fixtures and historical simulations are not evidence of profitability.

## Dataset limitations

- Yahoo may revise historical data and has not been independently audited for every Indian/US symbol.
- Corporate-action and split/dividend history varies by provider and may not be complete.
- The repository has no authoritative point-in-time constituent source configured.
- Exchange holidays require an explicit source and may need provider-specific calendars.
- Daily bars cannot prove exact intraday fills.
- Surviving-symbol lists and current constituents remain subject to survivorship bias unless a PIT universe is supplied.

## Setup

Install runtime and test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m pytest -q
```

Internet access is not needed for the offline fixtures or test suite.

## Remaining work

- Populate verified PIT constituent histories and delisting/acquisition records.
- Add exchange-calibrated holiday sources and corporate-action feeds.
- Add reproducible retrieval commands and manifest CLI validation.
- Add an immutable dataset fixture registry for larger approved studies.
- Build canonical strategy/portfolio reports for both markets with common next-open assumptions and local costs.
- Add independent out-of-sample US and India benchmarks and report currencies separately.
