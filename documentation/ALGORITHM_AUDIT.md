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
   removes duplicate dates and invalid OHLC rows, and reports suspicious price moves without
   rewriting history based on later observations. The resulting history can be cached in SQLite.
2. `strategies.registry` is the authoritative registry. It exposes regime-gated long and
   long/short strategies, the 50/100/200-day trend vote (including volatility-targeted and
   live-rule variants), raw and filtered SMA crossovers, a 200-day SMA rule, buy-and-hold,
   Donchian breakout, RSI(2) mean reversion and 12-1 momentum. The original regime-gated
   strategy combines trend breakout and mean reversion.
3. Strategy indicators and primitives include rolling means/SMA, true range and ATR, ADX,
   RSI, rolling volatility rank, MACD, volume confirmation, regime labels and lagged
   momentum/returns. Signals flow through `strategies.selector` into
   `backtesting.pipeline` and `backtesting.engine`; the engine applies a signal only after
   the signal bar has completed. Its `close` API value means next available close, while
   `next_open` executes at the next open. It reports gross/net returns, turnover, costs,
   short-borrow costs, cash yield and optional execution-cost/liquidity models.
4. The dashboard, CLI and research scripts reuse portions of this shared pipeline, but
   defaults differ. `run_pipeline` defaults to next-open fills; the dashboard offers
   next-open and next-close, while research workflows choose their own assumptions. The daily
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

- **Same-close lookahead and incomplete attribution:** `fill="close"` previously assigned
  the signal-bar move to a position entered at that same bar's close. It now executes at
  the next available close, and close-only trailing-stop triggers likewise wait for the
  next close before exiting. Multi-asset close targets are delayed one session.
- **Equity-scaled costs and gross/net reports:** execution-model quantities and proportional
  fees previously used starting capital even after equity changed. Orders now scale from
  marked equity, actual costs are retained in currency units, and gross/net daily returns
  and equity curves are reported separately. Borrow costs are charged on the effective
  short exposure for the period.
- **Open-trade reporting:** terminal positions are labeled open, are not treated as
  completed wins/losses in profit factor, and are surfaced separately from completed
  trade counts and average completed holding period.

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

- **Regime-gated strategy behavior:** the default ensemble uses prior-bar Donchian
  breakout levels in the `TREND` regime and RSI(2)/rolling-mean mean reversion in the
  `RANGE` regime. Regime labels use ADX strength and a rolling volatility rank, not
  trend direction; consequently, a breakout short can occur during a broader rising
  market. The CLI currently enables shorting (historically `ALLOW_SHORT=True`; now `False`, see [UPGRADE_REPORT.md](reports/UPGRADE_REPORT.md)) and configures a 2%
  annual borrow rate; the API pipeline defaults to long-only unless requested otherwise.
  An opposing entry condition can reverse a position directly, which correctly creates
  two units of turnover and can incur both sides' execution costs. Those are strategy
  and configuration risks, not evidence of a sign or execution defect. RSI(2) entries
  and close-based exits can also produce short holding periods and turnover. Strategy
  state is generated from current-bar close data and the engine executes the resulting
  target on the next eligible bar; no strategy parameters were changed in this audit.
  One behavior to review with real histories is that regime gating masks a strategy's
  already-computed state rather than resetting it. A still-open internal state can
  therefore become active again when its regime returns, without a new entry event.
  This may increase re-entry turnover; its impact and intended policy are unmeasured, so
  it was not changed as part of this accounting fix.
- **Seven-asset empirical attribution not reproducible:** AAPL, GOOGL, JPM, XOM,
  RELIANCE.NS, INFY.NS and HDFCBANK.NS could not be evaluated in this environment.
  The local SQLite price cache had no history for these assets, and the Yahoo Finance
  request failed at DNS resolution. The previously observed curves were not available
  as local inputs. Therefore no gross/net return, buy-and-hold, short-exposure,
  transaction-cost, borrow-cost, turnover, holding-period or regime-attribution figures
  are claimed for these assets. In particular, the available evidence cannot establish
  whether shorting or turnover caused their reported underperformance. Re-run the
  canonical evaluator on a reproducible shared date range and capital base before drawing
  asset-level conclusions; do not treat fixture tests as market evidence.

- **Survivorship and hindsight:** configured tickers and current large-company lists are
  not point-in-time universes. Historical tests using them omit delisted names and can
  overstate results. This is acknowledged in the README but not eliminated in code.
- **Data quality and reproducibility:** Yahoo data can be revised; reverted-spike warnings
  are retrospective and require independent review, but do not change backtest inputs. Experiments store fingerprints and
  metadata, not immutable source prices; a fingerprint identifies changed inputs but
  cannot restore an old dataset. The new fingerprint covers all supplied columns.
- **Execution realism:** next-close avoids same-close leakage but cannot represent next-open
  gaps, spreads, slippage or intraday path. The validation CLI still uses close fills with
  a proportional fee and no explicit liquidity constraints. Explicit execution-cost models
  are available elsewhere but are not the default for every experiment. Daily bars cannot
  establish exact intraday fill ordering.
- **Portfolio-vs-strategy consistency:** the canonical OHLC portfolio evaluator supports
  the same next-open and next-close labels, while the separate return-only allocation
  simulator remains close-to-close and cannot model next-open gaps or intraday costs.
  Keep results from those different portfolio paths distinct.
- **Evaluation gaps:** strategy and canonical portfolio reports cover gross/net return,
  costs and matched fill assumptions, but trade-level win rate and profit factor are
  strategy-only; portfolio statistics use daily returns. There was no reproducible
  real-market run in this audit. Optimization also lacks trade-level win-rate and
  profit-factor objectives.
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
   matched buy-and-hold/market benchmarks. Keep next-close and next-open assumptions
   explicitly labeled and comparable.
3. Standardize reports across strategy and portfolio evaluations, including trade-level
   profit factor, win rate, CAGR, total return, Sharpe/Sortino, drawdown, exposure, costs,
   out-of-sample folds and market-period breakdowns.
4. Add integration tests for shared CLI/dashboard assumptions and controlled offline
   end-to-end evaluations; configure and enforce lint/type checks in CI.
5. If forecast-driven trading is desired, design and preregister a forecast-to-position
   rule, compare it with naive baselines, and evaluate it only on untouched out-of-sample
   data before exposing it to paper trading.
