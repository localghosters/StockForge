# StockForge algorithm and performance audit

## Executive findings

StockForge is a substantial Python research and paper-trading framework. Its principal
trading strategies are deterministic rules, not forecasts from a predictive model. It also
contains implemented forecasting models, but forecasts are evaluated and recorded as
research outputs; they are not connected to the live signal generator or order decisions.
The repository includes chronological validation and experiment tooling, but that tooling
does not by itself establish strategy skill.

The central backtest pipeline shifts signals by one bar and supports both close and
next-open fills. It also has explicit execution-cost and liquidity simulations. These
features are not used consistently by every entry point: the research validation CLI uses
close fills and a proportional fee, and portfolio allocation research applies lagged
close-to-close returns rather than modeling next-open executions. Default and stock-list
universes also have survivorship and hindsight risks.

No real-market performance results were generated for this audit. Yahoo Finance could not
be reached from the audit environment, and the local price database contained no cached
price history. The historical numbers in the README are therefore repository claims, not
results independently reproduced here. No profitability conclusion is warranted.

## Data flow and implemented components

1. `data.fetch.download_prices` downloads Yahoo Finance daily OHLCV with adjusted prices,
   normalizes the column names and calls `data.validate.validate_prices`. The validator
   removes duplicate dates, repairs missing/non-positive opens and removes short-lived
   price spikes that revert; persistent large moves are reported, not automatically
   repaired. The resulting history can be cached in SQLite.
2. `strategies.registry` is the authoritative registry. It exposes regime-gated long and
   long/short strategies, the 50/100/200-day trend vote (including volatility-targeted and
   live-rule variants), raw and filtered SMA crossovers, a 200-day SMA rule, buy-and-hold,
   Donchian breakout, RSI(2) mean reversion and 12-1 momentum. The original regime-gated
   strategy combines trend breakout and mean reversion.
3. Strategy indicators and primitives include rolling means/SMA, true range and ATR, ADX,
   RSI, rolling volatility rank, MACD, volume confirmation, regime labels and lagged
   momentum/returns. Signals flow through `strategies.selector` into
   `backtesting.pipeline` and `backtesting.engine`; the engine applies yesterday's signal
   to today's return. It supports close or next-open fills, fees on turnover, short-borrow
   costs, cash yield and optional explicit execution-cost/liquidity models.
4. The dashboard, CLI and research scripts reuse portions of this shared pipeline, but
   defaults differ. `run_pipeline` defaults to close fills; the dashboard offers a
   next-open option, while research workflows choose their own assumptions. The daily
   signal, rebalance and paper-account features create plans or simulated fills only; no
   broker or live order execution is present.
5. Portfolio research supports equal weight, inverse volatility, minimum variance,
   maximum Sharpe and risk parity under long-only bounds, plus cash reserves and
   rebalancing costs. Risk, drawdown, concentration, stress, monitoring and stop
   simulations are implemented. The portfolio return simulator is close-to-close and
   cannot represent intraday paths, spreads or next-open fills.
6. Optimization supports grid, seeded random, Gaussian-process Bayesian and nested
   walk-forward search. It separates sequential validation from a held-out test period,
   records trials and software/configuration metadata, and includes cost/slippage and
   parameter sensitivity tools. Its available objective metrics do not include trade win
   rate or profit factor.
7. Forecast research implements Ridge, OLS/linear, logistic regression, deterministic
   NumPy random forest and shallow-tree gradient boosting models. Features are lagged or
   based on observations available at the close; folds are chronological and preprocessors
   are fit on training data. Forecast evaluation includes baselines, classification
   calibration, empirical residual intervals and validation-weighted ensembles. This is
   genuine predictive-model code, but not a demonstrated predictive edge or a live trading
   system.

## Correctness and methodology findings

### Confirmed defects fixed on this audit branch

- **Incomplete volatility labels:** for a multi-day volatility horizon, pandas computed
  standard deviation from the remaining forward returns at the end of the series. Those
  partial horizons could be used as if they were full-horizon targets. The final `horizon`
  rows are now masked, with a regression assertion for a five-day horizon.
- **Validation warm-up and period boundaries:** `research.validation_cli` cut each fold
  down to its own dates before running indicators, discarding causal lookback history. It
  also used the first remaining history date as the scoring start. It now passes history
  only through each fold's end, preserving indicator warm-up while preventing later data
  from entering the fold, and scores from the fold's first date. An integration test
  checks both boundaries and report generation.
- **Markdown report serialization:** fold metadata can contain `pandas.Timestamp` values,
  which JSON-backed Markdown sections could not serialize. Those sections now stringify
  unsupported values.
- **Experiment data identity:** experiment fingerprints previously included only dates and
  closes. Strategies using high, low or volume could therefore have materially different
  inputs with the same fingerprint. Fingerprints now include all supplied columns, dtypes
  and values; regression coverage changes high and volume independently.
- **Profit factor reporting:** standard pipeline trade diagnostics exposed win rate and
  average win/loss but not profit factor. `trade_stats` now reports gross winning trade
  returns divided by gross losing trade returns; it returns `None` when the denominator is
  zero or no trades exist. The help text and usage guide define this convention. The
  optimization objective set still does not optimize on trade-level profit factor.

### Remaining limitations and risks

- **Survivorship and hindsight:** configured tickers and current large-company lists are
  not point-in-time universes. Historical tests using them omit delisted names and can
  overstate results. This is acknowledged in the README but not eliminated in code.
- **Data quality and reproducibility:** Yahoo data can be revised and the spike-reversion
  heuristic can misclassify unusual market events. Experiments store fingerprints and
  metadata, not immutable source prices; a fingerprint identifies changed inputs but
  cannot restore an old dataset. The new fingerprint covers all supplied columns.
- **Execution realism:** close fills are optimistic when a signal depends on that close.
  The validation CLI still uses close fills with no explicit spread, slippage or liquidity
  constraints. Explicit execution-cost models are available elsewhere but are not the
  default for every experiment. Daily bars cannot establish exact intraday fill ordering.
- **Portfolio-vs-strategy consistency:** portfolio allocation research uses lagged
  close-to-close returns and fee assumptions, not the same next-open execution path as the
  strategy engine. Results from these two paths should not be compared as if execution
  assumptions were identical.
- **Evaluation gaps:** historical walk-forward and held-out testing are supported, as are
  Sharpe/Sortino, CAGR/annual return, total return, drawdown, turnover and transaction-cost
  metrics. There was no reproducible real-market run in this audit. The framework does not
  provide one canonical report that applies the same benchmark, costs, fills, win rate and
  profit factor to every strategy/portfolio/model. Optimization also lacks trade-level
  win-rate and profit-factor objectives.
- **Forecast-to-trade gap:** models produce forecasts and uncertainty summaries, but there
  is no validated conversion from forecast outputs to portfolio weights or signals. Do not
  interpret forecasting support as evidence of strategy profitability.
- **Multiple testing:** parameter search, dashboard sweeps and repeated asset/strategy
  experiments can overfit even when each split is chronological. A held-out period is only
  one sample; the stored test results should remain untouched after model/parameter
  selection.

## Verification

- Full test suite: **286 passed**, with one SciPy precision-loss warning in
  `test_rolling_performance_and_degradation_test_independently`.
- Focused forecasting, validation, optimization and trade-statistics tests: **71 passed**,
  with the same warning.
- Python `compileall` completed successfully. CLI help and version smoke checks reported
  StockForge 2.1.0.
- No real-data backtest was run: network resolution for Yahoo Finance failed during the
  audit and the local price cache was empty. Fixture-based tests are not market evidence.
- Lint and static-type tools (`ruff`, `mypy`, `pyright`, `flake8` and `pylint`) were not
  available in the environment.

## Prioritized roadmap

1. Add point-in-time constituent histories, delisted securities and a versioned,
   immutable OHLCV research dataset; require dataset provenance in experiment reports.
2. Make one canonical evaluation path the default: preserve pre-test indicator history,
   use next-open fills, explicit costs/slippage, liquidity assumptions, cash rates and
   matched buy-and-hold/market benchmarks. Keep close-fill experiments explicitly labeled
   optimistic.
3. Standardize reports across strategy and portfolio evaluations, including trade-level
   profit factor, win rate, CAGR, total return, Sharpe/Sortino, drawdown, exposure, costs,
   out-of-sample folds and market-period breakdowns.
4. Add integration tests for shared CLI/dashboard assumptions and controlled offline
   end-to-end evaluations; configure and enforce lint/type checks in CI.
5. If forecast-driven trading is desired, design and preregister a forecast-to-position
   rule, compare it with naive baselines, and evaluate it only on untouched out-of-sample
   data before exposing it to paper trading.
