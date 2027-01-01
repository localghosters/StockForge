# Changelog

All notable changes to StockForge are documented here, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

- The scorecard now uses only the default nine ETFs plus optional added tickers; removed the hindsight-picked US stock lists. Historical monitoring now shows dated metrics and alert events, and its tab is in Advanced Dashboard. Retired regime-based trading and regime gating while retaining descriptive labels.
- Added chronological out-of-sample evaluation of RSI(2) and Donchian parameter candidates; current defaults remain unless candidates meet the scorecard's performance and luck/consistency checks.
- Rounding-level OHLC differences are corrected and logged instead of dropping the row.
- Data-quality log; warnings printed once; cached loads limited to current dates.
- `use_container_width` replaced; CI covers Python 3.12-3.14.
- Intraday breakout backtests (15m/1h/4h/1d) in the Advanced dashboard and `research.candles_cli`.
- Optional empyrical-reloaded and PyPortfolioOpt cross-checks.
- Fixed uncounted missing candles and invalid `secretshield.toml`.
- `ALLOW_SHORT` now defaults to `False`, matching the documentation; `main.py --short` restores it.
- `main.py --data-dir` and `--save-charts`.
- Alpaca key setup popup with local credential storage.
- Optional Alpaca stock bar provider (mock-tested only) and candle viewer in the Advanced Market data tab.
- Session-aware 15m/1h/4h candle construction. Backtests remain daily.

## [Unreleased]

### Added

- Scorecard luck test overhaul (issue #142): the random-timing baseline now scores the real and shifted position paths with the same next-open timing, fees and cash yield as the actual backtest (new `portfolio/scorecard.py::next_open_returns`), runs 2,000 vectorised circular shifts with an add-one corrected p-value, and separates the development pass bar (`LUCK_P_DEVELOPMENT = 0.15`) from the final goal (`LUCK_P = 0.05`). The scorecard table and values also report whether the goal was met.
- Added the Sortino and Calmar ratios to the Backtest Overview table, and Omega Ratio, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), Probability of Backtest Overfitting (PBO) and Sharpe/alpha t-statistics to the Advanced Dashboard's All metrics tab and ticker detail cards (`portfolio/ratios.py`, `backtesting/pipeline.py`, `dashboard.py`).
- Added cash and development-period exposure-matched baselines to trend diagnostics, with exposure, cash balance, turnover, transaction-cost and return-contribution metrics.
- Added provider-neutral point-in-time universe records with inclusive membership intervals, explicit lifecycle statuses, sourced coverage, verification metadata, asset diagnostics, date-specific snapshots and deterministic fingerprints.
- Added benchmark datasets and registry with price/total-return distinctions, manifest round-trips, provenance and compatibility checks, plus strict and explicit intersection date alignment with coverage diagnostics.
- Added a shared schema-v1 report envelope, strict JSON normalization, Markdown rendering and loss-preserving migrations for supported canonical, portfolio, forecast, validation, experiment and research report families.
- Added reusable historical cost/slippage scenario validation using chronological folds and exactly one predeclared scenario on the final holdout, with optional universe/benchmark checks, versioned report persistence and `research-data` CLI commands.
- Integrated explicit benchmark-alignment policy in portfolio CLI/dashboard workflows and schema validation in dashboard report downloads.
- Added `PortfolioEngineV3` and `PortfolioEngineConfig`, an additive portfolio-level interface over the canonical aligned OHLC engine.
- Added empirical loss VaR and expected shortfall with an explicit sign convention and estimator, plus reconciled portfolio fields for equity, cash, exposure, turnover and transaction costs.
- Added trailing momentum allocation with an all-cash result when no asset has positive trailing log-return momentum.
- Added custom covariance risk-budget allocation alongside equal-risk parity, with normalized per-asset target risk shares exposed through the backtest, CLI and dashboard.
- Added explicit asset-group exposure caps across score-based and covariance-based allocation methods. Group caps can reduce the investable budget and leave the remainder in cash; the CLI and dashboard accept user-supplied group metadata.
- Added shared historical and normal-parametric tail estimators, rolling historical volatility/VaR/expected-shortfall series, drawdown durations and aligned benchmark-relative beta, tracking error, information ratio and alpha.
- Added portfolio dashboard summaries/charts and CLI diagnostics for the new risk estimates, with formulas and assumptions documented in `documentation/PORTFOLIO_ENGINE_V3.md`.

### Fixed

- Retired live/dashboard trend settings selected using the full 2012–2026 evaluation period; restored the fixed unscaled 50/100/200 baseline without claiming historical out-of-sample performance.
- Made the V3 package exports lazy to avoid a `backtesting.engine` import cycle.
- Portfolio risk summaries now exclude the initial zero-return seed bar and gracefully mark risk attribution unavailable for short/all-cash histories.
- V3 report fingerprints now include V3 configuration and risk diagnostics.
- V3 treats target weights as close-dated decisions and shifts them one matched session before next-open fills, making signal timing explicit and causal.
- Point-in-time universe eligibility is now checked only for decisions that can affect the requested evaluation window, not unrelated target rows outside it.
- Removed SciPy's precision-loss warning in the model-degradation check for one constant sample by calculating the Welch statistic directly for that defined case.
- Data validation no longer replaces an unavailable open with the same day's close or deletes historical price rows based on a later reversion. Invalid opens are reported and dropped; suspected reverted spikes are reported and retained to avoid look-ahead in fills and price history.

### Fixed

- Next-open backtests and paper-tracking simulations now split idle-cash yield across old and new exposure on rebalance days, rather than applying the new exposure's full cash fraction to the whole session. This reduces the first-session cash-yield bias on entries, exits and weight changes. The legacy close-fill and steady-state partial-exposure behavior is unchanged.

### Documentation

- Added point-in-time universe, benchmark, report-schema migration and historical-validation guides; updated CLI/dashboard usage, README, V3 roadmap and changelog.
- Added a repository audit, implementation change summary and honest research report that clearly separates fixture validation from real-market evidence.

## [3.0.0] - 2026-12-25

### Added

- StockForge 3.0 portfolio-level public API backed by the canonical multi-asset OHLC evaluator.
- Historical VaR/CVaR diagnostics with explicit confidence, horizon and methodology.
- Reconciled portfolio-risk reporting for invested/cash/gross/net exposure, concentration, turnover and transaction costs.
- V3 roadmap and implementation change summary.

## [2.2.0] - 2026-12-25

### Added

- **Backtest Overview** tab: invested and cash shares, a per-ticker table (returns, Sharpe, drawdowns against buy & hold, volatility, win rate, profit factor, turnover, average holding period) covering every selected ticker, and the strategy equity and strategy vs buy & hold charts.
- **Advanced Dashboard** section holding all the other dashboard views, including the new **All metrics** tab (the former Overview summary table).
- `python -m research.trend_investigation`: splits the trend rule's gap to buy & hold, and measures short spells out, late exits and the 1/N portfolio with its drawdown guard. Measurement only.
- `python -m research.capital_utilization` and `documentation/CAPITAL_UTILIZATION.md`.
- `python -m research.trend_diagnostics` and `documentation/TREND_DIAGNOSTICS.md`.
- Advanced strategy research and optimisation engine (`optimisation/`): reusable experiment framework with unique IDs, status/progress, error and warning tracking, dataset fingerprints and reproducible JSON configurations; chronological research validation folds separated from a held-out final test period; grid, seeded random, Gaussian-process Bayesian and nested walk-forward search with parameter constraints, search budgets, duplicate prevention, invalid-configuration rejection and patience-based early stopping; weighted multi-objective evaluation with hard feasibility bounds and Pareto-front analysis; parameter, transaction-cost, slippage, market-period, cross-asset, fold-consistency and validation-to-test degradation analysis reusing existing backtesting and bootstrap helpers; equal-weight portfolio context; SQLite experiment/trial persistence with compatible-only comparison; `python stockforge.py optimise` (`create`, `run`, `status`, `show`, `list`, `compare`, `export`, `reproduce`) and a **Strategy research & optimisation** dashboard tab. Research only: no orders or automatic promotion.
- Quantitative intelligence and advanced forecasting platform (`research/forecasting_models.py`, `forecasting.py`, `forecast_store.py`, `market_intelligence.py`, `explainability.py`, `model_monitoring.py`, `reporting.py`, `forecasting_cli.py`, `intelligence_cli.py`, `portfolio/intelligence.py`): linear/ridge/logistic and deterministic numpy random-forest/gradient-boosting models; return, direction, price and volatility targets with explicit price/return conversion at 1/5/20+ day horizons; purged embargoed walk-forward evaluation; validation-only Platt calibration, calibration curves, Brier/log-loss/ECE and empirical residual intervals; validation-weighted/mean/median ensembles with disagreement analysis; separate SQLite `forecast_predictions` tracking and chronological pending-outcome evaluation; market regime/volatility/correlation/relative-performance summaries reusing existing indicators and data-quality checks; scenario analysis, stress testing, worst historical windows, Euler risk decomposition and research rebalancing suggestions with caps, minimum trades, turnover and costs; coefficient/permutation/tree feature importance, additive ablation explanations, rolling performance and significance/effect-gated degradation, calibration and PSI/KS distribution-shift monitoring; JSON/Markdown research reports; `python stockforge.py forecast` and `python stockforge.py intelligence` commands; **Market intelligence**, **Forecasting lab**, **Portfolio intelligence** and **Research reports** dashboard tabs. No new dependencies, no live orders or automatic promotion; final test labels never set ensemble weights.
- Phase 3 platform integration: chronological strategy validation and validation/test separation, block-bootstrap/paired-comparison/statistical helpers, parameter/cost/slippage robustness surfaces, JSON and Markdown research reports.
- Deterministic execution-cost and liquidity primitives with partial fills, rejection/expiry states and execution audit records integrated into backtest results.
- Persistent SQLite paper-trading accounts, positions, orders, fills, transactions and equity snapshots, plus `python stockforge.py paper` CLI commands.
- Portfolio monitoring metrics and descriptive risk alerts, data-quality reports, cache provenance and a unified dashboard workflow with market, validation/report and monitoring tabs.
- Predictive modelling foundation: historical-only lagged/rolling/ATR/volume feature generation, return/direction/volatility targets, chronological splitting, Ridge and Logistic baselines, walk-forward fold metrics and baseline-oriented limitations. Added `python stockforge.py predict` and a Predictive & risk dashboard section.
- Profit-activated trailing-stop framework: configurable activation threshold, fixed/ATR/rolling-volatility distances, close-only and OHLC execution modes, gap and intrabar ambiguity handling, and stop events in the historical backtest engine.
- Reusable advanced risk controls for position/exposure limits, drawdown reduction/reactivation, daily/weekly/monthly loss suspension, volatility targeting, concentration metrics and deterministic stress scenarios.
- Portfolio construction and risk subsystem: equal-weight, inverse-volatility, constrained minimum-variance, maximum-Sharpe and risk-parity allocations; rolling portfolio backtests with turnover costs, explicit cash reserves, equal-weight and buy-and-hold benchmarks; historical risk analytics; `python stockforge.py portfolio`; and a Portfolio Research dashboard tab.
- Deterministic tests and documentation for optimization assumptions, return timing, common-date handling, fee methodology and historical-risk limitations. SciPy is now used for the constrained optimizers.

### Changed

- **Dashboard layout:** after a backtest the page shows four tabs (Backtest Overview, Paper tracking, Monitoring, Scorecard). Today's signals and the research views moved into the Advanced Dashboard below them.
- Ticker detail metric cards are laid out four to a row, and the overview charts are stacked full width.
- **Behaviour change:** the defaults in `config.py` differ from 2.1.0. `TICKERS` is now nine ETFs, data starts in 2004 and scoring in 2012, and shorting is off.
- **Behaviour change:** the live basket has nine ETFs, `LIVE_VOL_TARGET` is 0.15 (was 0.10), `LIVE_LOOKBACKS` is (100, 150, 200) (was (50, 100, 200)), and a paper-equity drawdown guard halves targets after a 7.5% fall. The lookbacks were chosen with data up to 2026, so results over that period are not independent evidence.

### Fixed

- The minimum Streamlit version is now 1.55. The dashboard did not start on 1.50 to 1.54, which `requirements.txt` allowed.
- Trend diagnostics: opportunity cost above and below the 200-day average no longer joins returns across gaps.
- Trend diagnostics: the fall avoided while out and the rebound before re-entry no longer include price movement after the re-entry fill.
- Portfolio risk multipliers compounded between rebalances, pushing exposure towards zero.
- The CLI and dashboard portfolio backtest ignored risk actions between scheduled rebalances.
- The equal-weight benchmark inherited risk controls when the method was equal weight.
- Corrected single-trial Deflated Sharpe calculations and strict trial-count validation; labeled the fixed-size circular moving-block bootstrap accurately.
- Reworked monitoring Sortino to use full-series downside deviation against an explicit minimum acceptable return.
- Applied persisted paper execution costs and liquidity assumptions to fills, including partial fills, per-timestamp idempotence and atomic fill accounting.
- Corrected backtest partial-fill turnover and execution audit notionals; separated adjusted fill-price effects from commission fees and rejected ambiguous legacy-fee combinations.

## [2.1.0] - 2026-12-12

First release shaped by real-data results (the band study, the walk-forward on the live rule and the scorecard on the live rule), plus the filtered SMA crossover from another contributor.

### Added

- `LIVE_LOOKBACKS` in `config.py` (default `(50, 100, 200)`): the trend vote's lookbacks, used by `signals`, the dashboard and the `live_rule` strategy. Walk-forward favoured the slower `(100, 150, 200)`, directionally but not conclusively, so the default is unchanged.
- Filtered SMA crossover (`strategies/sma_crossover.py`): the raw 20/50 crossover gains optional entry filters (ADX trend strength, ATR-based separation of the two averages, RSI(14), MACD and volume confirmation; exits stay unfiltered), new `atr()` and `macd()` indicators, `SMA_ADX_MIN` / `SMA_MIN_GAP_ATR` in `config.py`, and two registry entries (`sma_crossover` raw baseline, `sma_crossover_filtered`) usable with the scorecard. `generate_signals()` keeps its original raw behaviour by default. Synthetic-data tests only; no real-data edge is claimed.

### Changed

- **Behaviour change:** `LIVE_BAND` now defaults to `0.05` (was `0`, off). On real data a 0.05 band cut trade days per ticker from about 175 to 185 a year to about 40 with no measurable cost. Set `LIVE_BAND = 0` to restore the previous behaviour.
- The scorecard report prints the cash line as `Cash yield  3.00% (Sharpe is in excess of it)` (the label ran into the value before).

### Documentation

- Recorded the real-data results of the band study, the walk-forward on the live rule and the scorecard on the live rule in `documentation/METHODOLOGY.md` and the README findings, and updated the roadmap (next checks: the slower lookbacks on assets outside the basket, and the band on another basket).

## [2.0.0] - 2026-12-11

Second major release. Theme: make the product match the evidence and make it usable day to day. Nothing existing breaks: new options default to off or to the previous behaviour. Also merges the scorecard, strategy registry and contributors workflow added by another contributor.

### Added

- Rebalance helper (`live/rebalance.py`, `python stockforge.py rebalance`): turns the latest logged targets into amounts and whole-share trades for your capital and holdings, skips trades below a minimum size, estimates the cost, warns about stale prices and unknown holdings. Reads the signal log (no network) and places no orders.
- Rebalance band: `band` option in `strategies/trend_filter.py` (hysteresis; a full exit is never held back), `LIVE_BAND` in `config.py` (default 0, off), `--band` on `signals`, applied relative to the last logged signal (`apply_live_band`).
- Band study (`research/band_study.py`, `python stockforge.py bandstudy`): sweeps band widths for the live rule at 10 and 30 bps and reports return, Sharpe, drawdown, exposure, turnover and trade days per year.
- Walk-forward `--rule vote`: re-chooses among 12 trend-vote rules each year (four lookback sets, three volatility-target settings), compared with the live rule, a no-target vote and buy & hold.
- Dashboard (Today's signals tab): a rebalance band box and a position-sizing section (portfolio value and optional holdings to amounts and share counts).
- Scorecard: `--cash-rate` (every Sharpe in excess of cash, buy & hold included), a `live_rule` strategy that mirrors `config.py`, an `etf_assets` stock list (SPY, QQQ, EFA, TLT, GLD), and honesty caveats in the command output and the dashboard tab.
- `live/log.py`: `read_previous_signals` and `read_latest`.
- Documentation: the scorecard, band, rebalance and walk-forward vote sections in `documentation/USAGE.md`, `documentation/METHODOLOGY.md` and `documentation/PAPER_TRADING.md`.
- Scorecard (`research/scorecard.py`, `python stockforge.py scorecard`, logic in `portfolio/scorecard.py`): grades a strategy on a US stock list with six pass or fail checks (out of sample Sharpe, Sharpe confidence range, trade count, random timing test, winning years, doubled costs) and prints one verdict. Equal weight across stocks, next open fills, fee from `config.py`. Buy & hold figures are printed for comparison but not graded.
- US stock lists (`data/universe.py`): `us_small` (25 large companies) and `us_large` (about 90).
- Tests for the scorecard helpers (`tests/test_scorecard.py`).
- Walk-forward test (`research/walk_forward.py`, `python stockforge.py walkforward`, logic in `portfolio/walkforward.py`): re-chooses the moving-average window every year using only earlier data and scores it on the following year, compared with fixed windows and buy & hold over the same dates, with a paired Sharpe-difference bootstrap. Expanding or rolling training window; tests include a proof that the choice cannot see the test year.
- Repository housekeeping: `.gitattributes` (line endings), issue templates, `SECURITY.md`, Dependabot for GitHub Actions, and `.streamlit/config.toml` (usage statistics off).
- Scorecard tab in the dashboard (`visualisation/scorecard_tab.py`): grade one or more strategies on a US stock list, compare them in one table, and see past runs.
- Strategy registry (`strategies/registry.py`): one list of named strategies used by the scorecard command and the dashboard tab. Includes two control strategies, `sma200` and `buy_and_hold`, plus the trend filter variants.
- Scorecard history: every run can be saved to a new `scorecard_runs` table in the SQLite database (`save_scorecard_run`, `load_scorecard_runs` in `database/db.py`).

### Fixed

- `tests/test_cli.py` no longer imports `research.scorecard`, which needs `yfinance`, in the CI environment where only pandas, numpy and pytest are installed.

### Changed

- `research/robustness.py` builds its five variants from `strategies/registry.py` instead of its own copies (output verified identical on identical data).
- The `scorecard` command returns an exit code, and the dashboard's scorecard tab uses the sidebar cash yield.
- Version 2.0.0.
- The README now documents the scorecard (features, usage table, project structure, how it works, limitations).
- The research log and README now record the first real-data walk-forward results (re-tuning adds nothing provable; drawdown advantage holds out of sample).
- CI runs on Python 3.12 and the newest 3.x with read-only permissions, and smoke-tests `stockforge.py --version`.
- Docs and `doctor` state the tested Python versions accurately (3.12 and 3.14) instead of claiming a 3.10 minimum.
- `.gitignore` tidied (duplicate entry removed; probe file, secrets file, caches and OS files added).
- `research/scorecard.py` now has `run_scorecard()`, which returns the results instead of only printing them; the command line works as before. `grade()` also returns the numbers behind each check.

### Findings

- Scorecard baseline for the original regime-gated long-only strategy (25 large US stocks, from 2023, equal weight, next open fills, 10 bps costs): Sharpe 1.23, passed 5 of 6 checks. It failed the random timing test (p = 0.70), so the Sharpe comes from market exposure in a strong bull market, not timing skill. It returned 5.9% a year against 26.6% for buy & hold, with a worst fall of -7.0% against -18.8%.

## [1.0.0] - 2026-12-02

First complete release: research tooling, a daily signal workflow, a paper tracker and a dashboard, with the evidence documented in `documentation/METHODOLOGY.md`.

### Added

- `stockforge.py`: one entry point (`signals`, `track`, `dashboard`, `backtest`, `robustness`, `lookback`, `doctor`, `help`, `version`). `doctor` checks Python, packages, writable folders, the signal log and (with `--online`) data access.
- Paper tracker (`live/track.py`, `python stockforge.py track`): follows the signal log with next-open timing and fees and compares it with equal-weight buy & hold; withholds annualised figures until 60 trading days.
- Dashboard live tabs: Today's signals and Paper tracking, shown first.
- Live portfolio settings in `config.py`: `LIVE_TICKERS`, `LIVE_VOL_TARGET`, `LIVE_FEE_RATE`.
- `live.signals_today`: `--no-log`; `build_signals()` and `log_signals()` as reusable functions.
- Lookback sensitivity study (`research/lookback_sensitivity.py`): sweeps the trend filter's moving-average window (50 to 300 days) with next-open fills and costs, per ticker and as an equal-weight portfolio, to check that 200 days is not a lucky parameter.
- Price data validation (`data/validate.py`, applied inside `download_prices`): drops rows with missing or non-positive high/low/close, replaces zero or missing opens with that day's close, and drops price spikes that revert within 5 trading days. Persistent large moves (possible unadjusted splits) and odd ranges are reported but kept. Messages are printed as `[data] TICKER: ...`.
- Drawdown luck test: `random_timing_test()` now also returns `actual_max_dd`, `median_random_max_dd` and `p_drawdown`, and `research.robustness` prints `drawdown_p<0.10`, `median_max_dd` and `median_random_dd` per variant, so the claim "smaller drawdowns" is tested against random timing as well as the Sharpe claim.
- Cash yield (`CASH_RATE` in `config.py`, `cash_rate=` in `run_backtest` / `run_pipeline` / `sweep_grid`, a dashboard sidebar box, and `--cash-rate` in `research.robustness`): the uninvested part of the portfolio earns a flat annual yield. The default `0.0` leaves all existing results unchanged. Sharpe, the luck tests and the sweep heatmap are reported in excess of the cash rate whenever one is set, so idle cash can't inflate them.
- Web dashboard (`dashboard.py`, Streamlit + Plotly): candlestick chart with buy/sell markers and regime shading, equity vs buy & hold, drawdown, diagnostics, trade/action logs, CSV export, strategy and fill-model selectors.
- Parameter-sweep heatmap tab and `sweep_grid()` for two-parameter grids (Sharpe, total return or max drawdown).
- `backtesting/pipeline.py`: `run_pipeline()` is the single path from prices to results; `main.py` and the dashboard both use it.
- Next-open fill model in the engine (`run_backtest(..., fill="next_open")`); the default stays `"close"`.
- Trend filter strategy (`strategies/trend_filter.py`): long-only 50/100/200-day vote with optional volatility targeting.
- Robustness tooling (`portfolio/robustness.py`, `research/robustness.py`): ~20-year multi-asset comparison, cost stress, bootstrap Sharpe CI, random-timing luck test, paired Sharpe-difference test, diversified-portfolio tables.
- Live paper-trading signals (`live/signals_today.py`), logging to `results/signals_log.csv`.
- Tests (`tests/test_pipeline.py`, `tests/test_robustness.py`) and a GitHub Actions workflow that runs them.
- Documentation: rewritten README, `documentation/USAGE.md`, `documentation/METHODOLOGY.md`, `documentation/PAPER_TRADING.md`, `documentation/ROADMAP.md`, PR template.
- `requirements-dev.txt` (adds pytest).

### Changed

- Behaviour change: `signals` now takes its basket and volatility target from `config.py` (default vol target 0.10) instead of "no vol target unless `--vol-target` is passed". Use `--vol-target 0` to turn it off.
- The dashboard opens on the live tabs and no longer runs every backtest on load; the research tabs fill after pressing Run backtest. The `st.stop()` that blocked the page when there were no results is gone.
- `live.signals_today` flags `changed` only when a weight moves by more than 1 percentage point (`--min-change`), so vol-target drift is not reported as a change.
- `research.robustness` skips, and says so, any ticker/variant whose equity curve is not finite.
- `sharpe_ratio()` and `summary()` accept an optional annual risk-free rate `rf` (default 0.0). `random_timing_test()` accepts `cash_rate`.
- `main.py` now calls `run_pipeline()`; console output is unchanged.
- `requirements.txt` rewritten and commented.
- `CONTRIBUTING.md` updated with development setup and evidence expected for new strategies.

### Fixed

- The data validator now catches bad price windows of up to 5 trading days, not only one-day spikes (found when three Indian ETFs all showed a bad window around 2019-12-19 to 2019-12-23). `research.robustness` also prints each ticker's data coverage and warns when a period is only partly covered.
- `live.signals_today` failed on its third run: the second run appended rows with two extra columns under a 7-column header, which broke reading the log. The log now always has the same 7 columns (`live/log.py`), and older, already-malformed logs are still read correctly.

### Removed

- Unused dependencies `scipy`, `statsmodels` and `sqlalchemy` from `requirements.txt` (nothing imported them).

### Findings

- The original regime-gated strategy showed no edge on honest tests, and shorting lost money in every test. A diversified trend-filter portfolio works as drawdown control. Details in `documentation/METHODOLOGY.md`.