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
