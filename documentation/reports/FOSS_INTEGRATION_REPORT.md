# FOSS integration report (26 December 2026)

Versions, licences and Python requirements were read from PyPI metadata (published by each project).
Licence texts and repositories were not reviewed further, and this is not legal advice.

## Integrated (optional: `pip install -r requirements-optional.txt`)
| Library | Version | Licence | Python | What it does here |
|---|---|---|---|---|
| empyrical-reloaded | 0.7.3 | Apache-2.0 | >=3.11 | Independent Sharpe / max-drawdown check (`main.py --verify-metrics`, candle backtest) |
| PyPortfolioOpt | 1.6.0 | MIT | not declared | Independent minimum-variance weight check (`research.crosscheck.check_min_variance`, library only) |
| keyring | 25.7.0 | MIT | >=3.9 | OS credential store for Alpaca keys |

Both licences permit commercial use if their notices are kept. Nothing is vendored. PyPortfolioOpt
brings cvxpy and scikit-learn, so it stays optional. Nothing in StockForge was replaced.
Agreement: Sharpe and drawdown match to rounding; min-variance weights match on a synthetic sample.

## Not integrated
| Library | Version | Licence (PyPI) | Reason |
|---|---|---|---|
| Backtrader | 1.9.78.123 (2023) | GPLv3+ | Copyleft affects distribution; old release; duplicates the engine |
| VectorBT | 1.2.3 | not stated in metadata | Licence needs review (previously Apache-2.0 with Commons Clause, which limits selling) |
| Zipline Reloaded | 3.2.1 | Apache-2.0 | Second engine; heavy |
| bt | 1.4.1 | MIT | Overlaps allocation backtests |
| QuantStats | 0.0.86 | Apache-2.0 | Candidate for tear sheets; metrics overlap |
| Riskfolio-Lib | 8.0.2 | BSD-3-Clause | Overlaps allocation; large dependency set |
| TA-Lib | 0.8.4 | not stated in metadata | Needs native code; current indicators are small |
| pandas-ta-classic | 0.9.0 | MIT | No current strategy needs more indicators |
| alpaca-py | 0.45.0 | Apache-2.0 | One read-only endpoint is covered by the standard library |

The last three columns are a judgement from the library's purpose; these were not installed or benchmarked.

## OpenAlgo (source inspected at commit 1c8cb66, 25 December 2026)

A broker-connected trading platform, **AGPL-3.0** (`License.md`). Only selected files were read:
`services/indicator_service.py`, `services/agent/indicators/compute.py`, `portfolio/data.py`,
`portfolio/analytics.py`, the header of `services/agent/backtest/runner.py`, and `historify_db.py`
function and table definitions.

| Area | What it has | StockForge today | Recommendation |
|---|---|---|---|
| Caching | Short-TTL history cache; only successful results; one in-flight request per key | Streamlit TTL cache + SQLite | The single-flight idea is worth writing independently if rate limits bite |
| Data store | DuckDB, key (symbol, exchange, interval, timestamp), upsert | SQLite, daily key (ticker, date) | Adding interval to the key is the useful idea, for intraday caching |
| Split detection | Reports moves above 35%, does not adjust | Same behaviour already | Nothing to gain |
| Indicators | Dispatcher over the `openalgo` package's `ta` functions | Small own set | Not needed now |
| Portfolio analytics | Correlation with minimum overlap, concentration, diversification and capture ratios; calls `openstatz` | No diversification or capture ratio found | Implement from textbook definitions if wanted |
| Backtesting | Portfolio engine with rebalancing; strategy runs in a sandboxed child process | Own engines | Reject: duplicates, and tied to OpenAlgo services |
| Testing | Fakes for connectors and clients | Mocks and synthetic data | Comparable approach |
| Broker, orders, live trading | Core of the product | Out of scope | Reject |

**Licence.** Copying or adapting AGPL code into StockForge would generally require distributing the
combined work under AGPL, including offering source to network users. No OpenAlgo code was copied,
vendored or linked. This is not legal advice; get review before any reuse.

**Separately licensed packages it uses** (PyPI metadata): `openalgo` SDK 2.4.1 is MIT (Python >=3.12);
`openstatz` 0.5.0 is Apache-2.0. Each could be assessed on its own; neither was added. Architectural
ideas can be reimplemented without their code.
