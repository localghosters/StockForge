# StockForge repository audit

Audited from latest `main` at commit `fab32c8` on a fresh feature branch. Baseline: 378 pytest tests passed with one SciPy precision-loss warning.

## Executive result

StockForge is substantial and has substantially better backtest plumbing than a typical small prototype. The repository already contains next-bar execution, explicit costs, chronological validation, portfolio and paper-trading components, but it still has no proven historical strategy edge and no reproducible point-in-time live-market evidence. The most important work is measurement integrity and data provenance, not additional indicators.

## Critical findings

| Rank | Severity | Finding | Impact | Status |
|---|---|---|---|---|
| 1 | High | Live universes and stock lists are hindsight/survivorship-sensitive | Historical strategy performance can be overstated | Documented limitation; no current-data universe fix |
| 2 | High | Yahoo/provider data is revisable and point-in-time benchmark and constituent histories are not bundled | Reproduction and out-of-sample attribution may fail | Documented; requires immutable licensed/versioned datasets |
| 3 | High | Parameter sweeps and repeated strategy comparisons can overfit despite chronological folds | Historical winners may be false positives | Existing validation warns; no automatic promotion is implemented |
| 4 | High | Next-open cash yield previously used the post-rebalance cash fraction for the whole session | Entry/exit return attribution and cash-sensitive rankings could be biased | Fixed in this audit |

## Moderate findings

- Benchmarks must be independently supplied for real market comparisons; no configured total-return symbol should be silently substituted.
- The data spike-reversion heuristic repairs one to five-day reversals by looking across the later rows, but it is explicitly documented and only affects vendor bad-print repair.
- Forecast and predictive models are not connected to live trading; this is good isolation but no evidence of tradeable forecast quality.
- Portfolio return-only simulation remains close-to-close and cannot model next-open gaps or intraday costs; canonical OHLC portfolio simulation is the appropriate path for more realistic research.
- Dashboard and CLI share much logic, but default assumptions and advanced features differ in some research paths.
- The SciPy precision-loss warning should be investigated in future work rather than hidden, especially with numerically identical degradation samples.

## Architecture findings

### Backtesting

- `backtesting/engine.py` and `research/canonical_evaluation.py` provide causal signal delay, next-open and next-close execution, gross/net returns, execution audits, turnover and borrowing.
- Cost, cash and borrow accounting are separated from strategy signals.
- Trade diagnostics distinguish open and completed trades.

### Strategies and indicators

- The registry exposes trend, mean-reversion, breakout, crossover and momentum baselines.
- The trend filter is the primary live rule and already has validation diagnostics.
- The original gated strategy masks components by regime rather than resetting component state; re-entry behavior is an open research question.

### Portfolio

- Portfolio construction includes equal weight, inverse volatility, constrained minimum variance, maximum Sharpe and risk parity.
- Dynamic risk controls include drawdown, loss, volatility, concentration and holding-period controls.
- Return-only portfolio timing is explicitly limited and no next-open portfolio benchmark should be treated as identical to OHLC canonical evaluation.

### Data

- Providers, market profiles, trading calendars, dataset manifests and cost schedules are implemented.
- Data quality reports detect missing, duplicate, invalid, stale and incomplete observations.
- Manifest fingerprints cover data identity but cannot restore historical revisions or point-in-time universes.

### Research and optimization

- Chronological validation, holdout separation, cost sensitivity, fold reporting and experiment persistence are implemented.
- Deflated-Sharpe and bootstrap helpers are descriptive and have documented assumptions.
- Multiple-testing correction across repeated assets, windows and rules remains incomplete.

### Dashboard and CLI

- The basic and advanced dashboard experiences are intact.
- The CLI has a one-entry-point dispatcher and `doctor`, but network checks are optional and may fail without indicating a strategy defect.
- Paper accounts, signals and rebalance tools are explicitly simulated and do not place broker orders.

## Ranked implementation plan

1. Use immutable point-in-time datasets and benchmark sources before making strategy claims.
2. Keep the next-open and paper-accounting correction and add every new accounting change to `test_cash.py` and accounting integration tests.
3. Standardize the canonical OHLC evaluator as the default for real-data studies.
4. Preregister at most one strategy mechanism and a small parameter neighborhood for a future holdout.
5. Add cross-asset and cross-regime confidence intervals and report multiplicity in all strategy studies.
6. Expand CI with lint, type checks and Streamlit smoke launches.

## No-change areas

No strategy entry or exit rule, parameter, risk threshold or live basket was changed. This avoids presenting a strategy with no reproducible real-market out-of-sample evidence as an improvement.
