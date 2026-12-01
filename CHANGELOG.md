# Changelog

All notable changes to StockForge are documented here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- **Lookback sensitivity study** (`research/lookback_sensitivity.py`): sweeps the trend filter's moving-average window (50 to 300 days) with next-open fills and costs, per ticker and as an equal-weight portfolio, to check that 200 days is not a lucky parameter.
- **Price data validation** (`data/validate.py`, applied inside `download_prices`): drops rows with missing or non-positive high/low/close, replaces zero or missing opens with that day's close, and drops price spikes that revert within 5 trading days. Persistent large moves (possible unadjusted splits) and odd ranges are reported but kept. Messages are printed as `[data] TICKER: ...`.
- **Drawdown luck test:** `random_timing_test()` now also returns `actual_max_dd`, `median_random_max_dd` and `p_drawdown`, and `research.robustness` prints `drawdown_p<0.10`, `median_max_dd` and `median_random_dd` per variant, so the claim "smaller drawdowns" is tested against random timing as well as the Sharpe claim.
- **Cash yield** (`CASH_RATE` in `config.py`, `cash_rate=` in `run_backtest` / `run_pipeline` / `sweep_grid`, a dashboard sidebar box, and `--cash-rate` in `research.robustness`): the uninvested part of the portfolio earns a flat annual yield. The default `0.0` leaves all existing results unchanged. Sharpe, the luck tests and the sweep heatmap are reported in excess of the cash rate whenever one is set, so idle cash can't inflate them.
- **Web dashboard** (`dashboard.py`, Streamlit + Plotly): candlestick chart with buy/sell markers and regime shading, equity vs buy & hold, drawdown, diagnostics, trade/action logs, CSV export, strategy and fill-model selectors.
- **Parameter-sweep heatmap** tab and `sweep_grid()` for two-parameter grids (Sharpe, total return or max drawdown).
- **`backtesting/pipeline.py`:** `run_pipeline()` is the single path from prices to results; `main.py` and the dashboard both use it.
- **Next-open fill model** in the engine (`run_backtest(..., fill="next_open")`); the default stays `"close"`.
- **Trend filter strategy** (`strategies/trend_filter.py`): long-only 50/100/200-day vote with optional volatility targeting.
- **Robustness tooling** (`portfolio/robustness.py`, `research/robustness.py`): ~20-year multi-asset comparison, cost stress, bootstrap Sharpe CI, random-timing luck test, paired Sharpe-difference test, diversified-portfolio tables.
- **Live paper-trading signals** (`live/signals_today.py`), logging to `results/signals_log.csv`.
- **Tests** (`tests/test_pipeline.py`, `tests/test_robustness.py`) and a GitHub Actions workflow that runs them.
- **Documentation:** rewritten README, `documentation/USAGE.md`, `documentation/METHODOLOGY.md`, `documentation/PAPER_TRADING.md`, `documentation/ROADMAP.md`, PR template.
- `requirements-dev.txt` (adds pytest).

### Changed
- `live.signals_today` flags `changed` only when a weight moves by more than 1 percentage point (`--min-change`), so vol-target drift is not reported as a change.
- `research.robustness` skips, and says so, any ticker/variant whose equity curve is not finite.
- `sharpe_ratio()` and `summary()` accept an optional annual risk-free rate `rf` (default `0.0`). `random_timing_test()` accepts `cash_rate`.
- `main.py` now calls `run_pipeline()`; console output is unchanged.
- `requirements.txt` rewritten and commented.
- `CONTRIBUTING.md` updated with development setup and evidence expected for new strategies.

### Fixed
- The data validator now catches bad price windows of up to 5 trading days, not only one-day spikes (found when three Indian ETFs all showed a bad window around 2019-12-19 to 2019-12-23). `research.robustness` also prints each ticker's data coverage and warns when a period is only partly covered.
- `live.signals_today` failed on its **third** run: the second run appended rows with two extra columns under a 7-column header, which broke reading the log. The log now always has the same 7 columns (`live/log.py`), and older, already-malformed logs are still read correctly.

### Removed
- Unused dependencies `scipy`, `statsmodels` and `sqlalchemy` from `requirements.txt` (nothing imported them).

### Findings
- The original regime-gated strategy showed no edge on honest tests, and shorting lost money in every test. A diversified trend-filter portfolio works as drawdown control. Details in [documentation/METHODOLOGY.md](documentation/METHODOLOGY.md).
