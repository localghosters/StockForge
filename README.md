# StockForge 📈   &nbsp;   [![SecretShield](https://github.com/localghosters/StockForge/actions/workflows/secretshield.yml/badge.svg)](https://github.com/localghosters/StockForge/actions/workflows/secretshield.yml)    [![Update Contributors](https://github.com/localghosters/StockForge/actions/workflows/update-contributors.yml/badge.svg)](https://github.com/localghosters/StockForge/actions/workflows/update-contributors.yml)

An open-source Python **backtesting and research framework** for stock and ETF strategies:
daily data from Alpaca, a small and readable backtest engine, honest-testing tools
(next-open fills, cost stress, luck tests), a strategy scorecard, an interactive web dashboard, and a daily
paper-trading signal generator.

> **Status: under development.** StockForge is a research tool, not a money machine. See
> [What the research found so far](#what-the-research-found-so-far) before drawing any
> conclusions, and the [disclaimer](#disclaimer) before risking any capital.

![TradingView](images/Anand-Rathi-Wealth.png)

> Go to the `images/` folder for full preview details.

---

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Daily workflow](#daily-workflow)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [How it works](#how-it-works)
- [What the research found so far](#what-the-research-found-so-far)
- [Known limitations](#known-limitations)
- [Dependencies](#dependencies)
- [Documentation](#documentation)
- [Testing and CI](#testing-and-ci)
- [Contributing](#contributing)
- [License](#license)
- [Disclaimer](#disclaimer)

---

## Features

- **Daily workflow:** `python stockforge.py signals` gives today's target weights for a trend-following basket after each market close; `python stockforge.py track` compares your paper portfolio with buy & hold. One entry point, `doctor` to check the install.
- **Data pipeline:** downloads split/dividend-adjusted daily OHLCV via `yfinance`, caches it in a local SQLite database.
- **Strategies:** a long-only multi-lookback **trend filter** with optional volatility targeting, Donchian breakout, RSI(2) mean reversion, momentum, and raw/filtered SMA crossover. Strategy signals are not gated by market-regime labels.
- **Backtest engine:** causal next-bar execution, gross and net return accounting, costs on actual position changes, short borrow cost, and next-close or next-open fills.
- **Portfolio research:** `python stockforge.py portfolio` constructs long-only portfolios using equal weight, inverse volatility, minimum variance, maximum Sharpe, equal-risk parity, custom risk budgets or trailing-momentum allocation. Rolling backtests support rebalance schedules, cash, turnover costs, explicit asset-group exposure caps, risk controls, historical/parametric tail estimates, drawdown duration and benchmark-relative risk.
- **Predictive research:** `python stockforge.py predict` runs interpretable Ridge or directional Logistic walk-forward research with lagged return, rolling-volatility, momentum, ATR and volume features. Results are out-of-sample folds and simple baselines, not guaranteed forecasts.
- **Advanced risk research:** `research/predictive.py`, `portfolio/stops.py` and `portfolio/risk_controls.py` provide chronological predictive primitives, profit-activated trailing-stop state, exposure/drawdown/loss/volatility controls and deterministic stress scenarios.
- **Phase 3 research validation:** `python stockforge.py validate` runs chronological strategy folds, parameter/cost/slippage sensitivity, statistical uncertainty helpers and reproducible JSON/Markdown reports. It does not auto-promote winners.
- **Advanced strategy research and optimisation:** `python stockforge.py optimise` creates, runs, inspects, compares, exports and reproduces experiments. It supports grid, seeded random, Gaussian-process Bayesian and nested walk-forward search over existing strategy parameters; separates research validation folds from a held-out final test period; supports weighted multi-objective scoring with hard constraints and Pareto fronts; reports parameter, cost, slippage, market-period and cross-asset sensitivity; and stores results and trial failures in SQLite. The dashboard has a **Strategy research & optimisation** tab.
- **Quantitative intelligence and forecasting:** `python stockforge.py forecast` generates transparent forecasts (linear/ridge, logistic, deterministic random forest and gradient boosting) for return, direction, price and volatility targets, with chronological walk-forward evidence, validation-only probability calibration, empirical residual intervals, validation-weighted ensembles, disagreement analysis and a SQLite forecast tracker. The comprehensive `forecast study` evaluates applicable models over 1, 5, 10 and 20 trading days with baselines and an untouched-in-run final holdout. `python stockforge.py intelligence` adds market regime/volatility/correlation summaries, portfolio risk decomposition, stress and scenario analysis, research-based rebalancing suggestions, feature importance, local prediction explanations, model degradation monitoring and JSON/Markdown research reports. The dashboard adds **Market intelligence**, **Forecasting lab**, **Portfolio intelligence** and **Research reports** tabs alongside the existing workspace. Research only: no orders or automatic promotion.
- Execution-cost reports apply spread, slippage and impact through adjusted fill prices, with commissions accounted separately; configured partial fills affect actual turnover. Bootstrap confidence intervals use circular moving blocks (not stationary resampling), and reported Sortino uses a zero MAR unless configured otherwise.
- **Persistent paper trading:** `python stockforge.py paper` creates and inspects SQLite-backed paper accounts and orders. Fills are simulated; no broker or real-money execution is used.
- **Execution simulation:** `backtesting.execution` provides commission, fixed/percentage fees, spread/slippage/market-impact assumptions, liquidity limits, partial/rejected fills and requested-versus-filled audit records.
- **Monitoring and data quality:** `portfolio.monitoring` produces dated historical backtest metrics and alert events; `data.validate.data_quality_report()` reports missing, duplicate, invalid, stale and incomplete observations plus provider/provenance assumptions.
- **Phase 2A multi-market data foundation:** India (NSE/BSE) and the US (NYSE/NASDAQ) are supported as independent market profiles. Versioned CSV datasets with SHA-256 fingerprints/manifests, provider abstractions, offline fixtures, trading calendars, corporate-action records and point-in-time universe loaders are available under `data/`.
- **V3 research data contracts:** provider-neutral sourced point-in-time universe records, benchmark manifests that distinguish price and total returns, strict-by-default date alignment, and dated coverage diagnostics. StockForge does not bundle verified historical constituents or benchmark observations.
- **V3 research validation and reporting:** `python stockforge.py research-data` validates universe and benchmark inputs, migrates supported legacy reports into a strict versioned report schema, and runs predeclared cost/slippage scenarios across chronological validation folds plus one named holdout scenario. Inputs remain user supplied; the runner does not select profitable strategies.
- **Diagnostics:** trade log, action log, trade statistics, regime table, per-strategy contribution, year-by-year table.
- **Web dashboard (Streamlit + Plotly):** candlestick chart with buy/sell markers and regime shading, equity vs buy & hold, drawdown, diagnostics, CSV export, and a parameter-sweep heatmap.
- **Robustness tools:** 20-year multi-asset comparison, cost sensitivity, bootstrap Sharpe confidence intervals, a random-timing luck test, and a paired Sharpe-difference test against buy & hold.
- **Scorecard:** `python stockforge.py scorecard` grades a strategy on a list of US stocks with six pass or fail checks (out of sample Sharpe, Sharpe confidence range, trade count, random timing, winning years, doubled costs) and prints one verdict. The dashboard has a Scorecard tab that does the same and saves every run to the database.
- **Live signals (paper trading):** `live/signals_today.py` prints and logs next-session target weights for a trend-following basket. It places no orders.
- **Position sizing and a rebalance band:** `python stockforge.py rebalance --capital N [--holdings file]` turns the latest targets into amounts and whole-share trades for your capital and holdings (no orders are placed). An optional band (`LIVE_BAND`, tested by `research.band_study`) stops tiny daily trades.
- **Tests and CI:** pytest suite run on every push, plus secret scanning workflows.

---

## Quick start

Requires **Python 3.12 or newer** (developed and tested on 3.12 and also used on 3.14; older versions are untested) and internet access for the first data download.

```bash
git clone https://github.com/localghosters/StockForge.git
cd StockForge

python -m venv .venv
# Linux / macOS / WSL:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt          # runtime
# or, to also run the tests:
pip install -r requirements-dev.txt

python stockforge.py doctor              # check the installation
python stockforge.py dashboard           # web app: live signals, paper tracker, backtests
python main.py                           # the original CLI backtest on the tickers in config.py
```

---

## Daily workflow

Once installed, the live product is a few commands:

```bash
python stockforge.py doctor       # once: check the installation (add --online to test data access)
python stockforge.py signals      # every day AFTER the market closes: today's target weights
python stockforge.py track        # any time: your paper portfolio vs equal-weight buy & hold
python stockforge.py rebalance --capital 1000000   # what to trade for your capital (add --holdings file.csv)
python stockforge.py dashboard    # the same things in a web app, plus all the research tools
```

- **`signals`** downloads recent prices for the basket in `config.py` (`LIVE_TICKERS`), applies the fixed long-only 50/100/200-day trend vote without volatility scaling, and prints each asset's target weight. A paper-equity drawdown guard halves targets after a 7.5% drawdown and restores them after recovery above 3.75%; it stays inactive until 60 trading days are logged. It logs every run to `results/signals_log.csv` and places no orders.
- **`track`** follows that log with realistic timing (weights decided at a close take effect at the next open and every change pays the fee) and compares the result with buy & hold of the same assets. It tells you plainly when there are too few days to judge.
- **`rebalance`** turns the latest logged targets into amounts and whole-share trades for your capital and holdings, skips trades smaller than 0.5% of capital, and estimates the cost. It reads the signal log (no network) and places no orders.
- **What to expect:** historical studies of trend filters found a drawdown/return trade-off, not a reliable absolute-return edge. The 2012–2026 settings were previously selected using that same period; current defaults have no untouched historical holdout. Paper trade for months before considering real money, and read [documentation/PAPER_TRADING.md](documentation/PAPER_TRADING.md).

---

## Usage

Run every command from the repository root. For a full walkthrough of every feature, see [documentation/USAGE.md](documentation/USAGE.md).

| What | Command | Notes |
|---|---|---|
| **Any command** | `python stockforge.py <command>` | One entry point: `signals`, `track`, `rebalance`, `portfolio`, `dashboard`, `backtest`, `robustness`, `lookback`, `walkforward`, `scorecard`, `tune-strategies`, `bandstudy`, `doctor`. `python stockforge.py help` lists them; arguments after the command are passed through. |
| CLI backtest | `python main.py` | Backtests the live trend rule per ticker on the default ETF basket (2004 data start, 2012 scored start), saves prices to SQLite, prints per-ticker diagnostics, and opens charts if `SHOW_CHARTS = True`. This is not an aggregate portfolio backtest and does not apply the portfolio drawdown guard. |
| Web dashboard | `python stockforge.py dashboard` | Backtest Overview, Paper tracking and Scorecard, with Monitoring and other research views in the Advanced Dashboard. |
| Honest-testing study | `python -m research.robustness` | ~20 years, many assets. Downloads a lot; takes a few minutes. Optional tickers: `python -m research.robustness SPY QQQ GLD`. Add `--cash-rate 0.03` to give the strategies a cash yield. |
| Daily signals | `python stockforge.py signals` | Run once a day **after** the market closes. Basket and vol target come from `config.py`; options: tickers, `--vol-target`, `--no-log`. |
| Paper tracker | `python stockforge.py track` | Your logged signals vs buy & hold, with next-open timing and fees. Needs a few signal runs first. |
| Lookback sensitivity | `python -m research.lookback_sensitivity [TICKERS...] [--cash-rate R]` | Sweeps the trend filter's moving-average window to check that 200 days isn't a lucky choice. Needs network. |
| Walk-forward test | `python -m research.walk_forward [TICKERS...] [--cash-rate R]` | Re-chooses the moving-average window (`--rule sma`) or the trend-vote rule that `signals` uses (`--rule vote`) every year using only past data and scores it on the next year, next to fixed windows and buy & hold. Needs network. |
| Band study | `python stockforge.py bandstudy [TICKERS...] [--cash-rate R]` | Does a rebalance band cut trading without hurting results? Sweeps band widths for the live rule at 10 and 30 bps. Needs network. |
| Rebalance plan | `python stockforge.py rebalance --capital N [--holdings file] [--output plan.csv]` | Amounts and whole-share trades from the latest logged targets. `--output` saves the plan as CSV. No network, no orders. |
| Portfolio research | `python stockforge.py portfolio SPY QQQ TLT --method risk_parity --cash-reserve 0.10 --lookback 126 --rebalance monthly --start 2023-01-01` | Downloads/caches adjusted prices, estimates causal target weights, applies the default 7.5% drawdown guard, charges turnover fees, and compares with equal weight and buy & hold. Use `--method risk_budget --risk-budget SPY=0.6 ...` for custom risk shares, repeat `--asset-group TICKER=GROUP` and `--group-limit GROUP=WEIGHT` for group caps, or `--no-drawdown-control` to disable the guard. Benchmark alignment is strict by default; `--benchmark-alignment intersection` explicitly requests common-date metrics and coverage reporting. |
| Research data contracts | `python stockforge.py research-data --help` | Subcommands: `universe` inspects membership history; `benchmark` validates manifests and alignment; `report validate|migrate` checks/migrates supported report files; `historical` runs predeclared historical cost/slippage scenarios and stores a versioned report. See the dedicated universe, benchmark, schema and validation guides below. |
| Predictive research | `python stockforge.py predict SPY --target return --horizon 1 --train 252 --test 63` | Runs chronological walk-forward Ridge regression or direction-classification research and prints per-fold metrics. Historical output only; no live signal is generated. |
| Validation and reports | `python stockforge.py validate SPY --entry-windows 10,20,30 --train-size 252 --validation-size 63 --test-size 63` | Runs chronological strategy validation and writes JSON/Markdown research reports. It requires sufficient history and never promotes a fold winner automatically. |
| Strategy optimisation | `python stockforge.py optimise run --assets SPY --strategy sma_crossover --space '{"short_window":[10,20],"long_window":[50,100]}' --algorithm bayesian --budget 8 --seed 42` | Selects parameters on research validation folds only, then scores the untouched final test period once. Use `optimise create`, `status`, `show`, `list`, `compare`, `export` and `reproduce` for the rest of the workflow. Add `--csv file.csv --asset SYN` to run offline. No orders are placed. |
| Forecasting | `python stockforge.py forecast generate SPY --model random_forest --target return --horizon 5 --train 252 --test 63` | Records a transparent forecast from data available at the last close. Use `forecast compare` for identical-fold model/ensemble comparisons, `forecast history` for recorded predictions and `forecast evaluate` to score matured outcomes. Add `--csv file.csv --asset SYN` to run offline. Forecasts are uncertain research outputs, not orders or guarantees. |
| Forecast evaluation | `python stockforge.py forecast study --market India --asset RELIANCE.NS --csv prices.csv --report report.json` | Independently compares suitable models, targets and horizons against simple baselines with walk-forward folds and a final holdout. See [forecast evaluation](documentation/FORECASTING_EVALUATION.md); user-supplied data provenance and point-in-time universes must be verified by the researcher. |
| Market and portfolio intelligence | `python stockforge.py intelligence summary SPY --benchmark QQQ` | Prints a structured market-condition summary. Other subcommands: `regimes`, `volatility`, `correlation`, `stress`, `scenario`, `risk`, `rebalance`, `monitor`, `report`. Stress, scenario and rebalancing tools are analytical only; `rebalance` never executes trades. |
| Persistent paper trading | `python stockforge.py paper create demo --cash 100000` | Creates a SQLite-backed paper account. Use `paper list`, `paper balance`, `paper order`, `paper cancel`, `paper fills` and `paper equity` to inspect it. |
| Risk research | `python stockforge.py risk --activation 0.05 --method atr --trail 0.03` | Prints the configured profit-activated trailing-stop assumptions. It does not model intraday fills unless an OHLC simulation supplies the required bars. |
| Strategy scorecard | `python stockforge.py scorecard [--strategy NAME] [--ticker TICKER] [--cash-rate R] [--start DATE]` | Grades strategies on the default nine ETFs, optionally adding tickers with repeated `--ticker`, using six checks, equal weights and next-open fills. Downloads missing data on the first run. |
| RSI/Donchian tuning | `python stockforge.py tune-strategies [--ticker TICKER]` | Chooses parameters on data through 2011 and evaluates them on the later scorecard period; retains a candidate only if Sharpe improves without worse luck or positive-year consistency. |
| Compare strategy variants | `python -m research.compare_variants` | Reads prices from the local database, so run `main.py` first. |
| Tune/check sweep | `python -m research.frequency_sweep` | Parameter variants scored on a tune period and a check period. Needs the database too. |
| Long vs short run | `python -m research.long_vs_short` | Same flow as `main.py`, for comparing long-only against long+short. |
| Tests | `python -m pytest -q` | Needs `requirements-dev.txt`. |

### Dashboard

Sidebar controls: tickers (plus extra comma-separated ones), scored-from date, starting capital, fee rate, shorting and borrow rate, cash yield, **strategy** (trend filter / Donchian breakout / RSI(2) mean reversion / 12-1 month momentum), **fill model** (close or next open), descriptive regime thresholds, and strategy parameters. The Donchian, RSI(2), and momentum choices are research baselines, not validated recommendations.

After a backtest the page shows three tabs:

1. **Backtest Overview:** invested and cash shares, a table with one row for every selected ticker, rebased strategy equity curves, and strategy vs buy & hold bars.
2. **Paper tracking:** your logged signals compared with equal-weight buy & hold.
3. **Scorecard:** grade strategies on the fixed nine-ETF basket plus any sidebar Extra tickers, and see past runs.

Open **Advanced Dashboard** below the tabs for Monitoring (dated metric history and alert events across the scored period), Today's signals (which writes the log that Paper tracking reads), Portfolio research, Predictive & risk, Market data, Validation & reports, All metrics, Ticker detail, Trades & export, Parameter sweep, Strategy research & optimisation, Market intelligence, Forecasting lab, Portfolio intelligence and Research reports. Portfolio research defaults to strict benchmark date coverage; intersection is an explicit opt-in with matched-period coverage diagnostics.

Invested and cash on the overview are equal-weight averages of separate per-ticker backtests, not the allocation of one portfolio.

### Live signals

```bash
python stockforge.py signals
```

Default basket: SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ and DBC (`LIVE_TICKERS`). The live trend vote uses fixed 50/100/200-day lookbacks and no volatility target. Each asset gets at most `1/N` of the portfolio, scaled by its trend score; the rest is cash. Once at least 60 trading days are tracked, a 7.5% portfolio drawdown halves target weights until the drawdown recovers above 3.75%. The dashboard and CLI portfolio simulator use the same default drawdown thresholds. This is a paper-signal control, not a broker stop order or guarantee against losses. Each run is appended to `results/signals_log.csv`. **Paper trade for months before considering real money.**

---

## Configuration

All settings live in `config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `TICKERS` | SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ, DBC | Default US ETF universe for `main.py` and the dashboard. |
| `START_DATE` / `END_DATE` | `2004-01-01` / `None` | Data download range. Data before `EVAL_START` is warm-up for indicators. |
| `EVAL_START` | `2012-01-01` | Start of the scored period. |
| `INITIAL_CAPITAL` | `100000` | Starting equity. |
| `FEE_RATE` | `0.001` | Cost per unit of turnover (10 bps). A long→short flip pays twice. |
| `ALLOW_SHORT` | `False` | Enable short positions in research strategies that support them. The default backtest and live rule are long-only. |
| `SHORT_BORROW_RATE` | `0.02` | Annual borrow cost on short positions. |
| `CASH_RATE` | `0.0` | Annual yield on the uninvested part of the portfolio. `0` keeps the original behaviour; set a short-term rate for your currency. When set, Sharpe is reported in excess of it. |
| `LIVE_TICKERS` | Nine ETFs: SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ, DBC | The live basket used by `stockforge.py signals`, `track` and the dashboard's Today's signals and Paper tracking. Verify that each instrument is available to you. |
| `LIVE_VOL_TARGET` | `0.0` | No volatility scaling by default. An optional target only scales exposure down and has not been selected on a clean holdout. |
| `LIVE_DRAWDOWN_REDUCTION` | `-0.075` | Paper-signal portfolio drawdown at which target exposure is halved. |
| `LIVE_DRAWDOWN_REACTIVATION` | `-0.0375` | Drawdown level above which normal target exposure resumes. |
| `LIVE_DRAWDOWN_REDUCED_EXPOSURE` | `0.5` | Fraction of target exposure retained while the drawdown guard is active. |
| `LIVE_FEE_RATE` | `0.001` | Cost per unit traded, used by the paper tracker. |
| `LIVE_BAND` | `0.05` | Rebalance band for live signals. At the unscaled default one-third vote steps it has no effect; the historical 80% trade reduction applied to the retired volatility-scaled rule. |
| `LIVE_LOOKBACKS` | `(50, 100, 200)` | Restored fixed baseline; it has appeared in prior studies on the same dates and is not an untouched holdout. |
| `ADX_TREND` / `ADX_RANGE` | `25` / `20` | ADX thresholds for the TREND and RANGE regimes. |
| `VOL_CAP` | `0.80` | Volatility percentile above which a day is labelled CRISIS (strategies off). |
| `SHORT_WINDOW` / `LONG_WINDOW` | `20` / `50` | Windows for the SMA crossover (`sma_crossover`, `sma_crossover_filtered`). |
| `SMA_ADX_MIN` / `SMA_MIN_GAP_ATR` | `20.0` / `0.5` | Entry gates for `sma_crossover_filtered`: minimum ADX and minimum separation between the two averages, in ATRs. |
| `SAVE_FILES` | `False` | Write per-ticker CSVs and the overview chart to `results/`. |
| `SHOW_CHARTS` / `DETAIL_TICKERS` | `True` / `["SPY"]` | Show matplotlib charts from `main.py`, and for which tickers. |
| `DB_PATH` | `database/stockforge.db` | SQLite price cache (created on first run). |

---

## Project structure

```
StockForge/
├── stockforge.py                # one command: signals, track, dashboard, scorecard, doctor, research
├── main.py                      # original CLI backtest
├── dashboard.py                 # Streamlit web dashboard
├── config.py                    # all settings
├── requirements.txt             # runtime dependencies
├── requirements-dev.txt         # + pytest
│
├── data/fetch.py                # yfinance download (adjusted OHLCV)
├── data/validate.py             # drops invalid price rows and flags suspicious moves
├── data/universe.py             # diversified ETF basket for the scorecard
├── database/db.py               # SQLite cache: create_tables, save_prices, load_prices
│
├── strategies/
│   ├── indicators.py            # ADX, rolling volatility rank, RSI, hold-state machine
│   ├── regime.py                # TREND / RANGE / CRISIS / NEUTRAL / WARMUP labels
│   ├── trend_breakout.py        # Donchian-style breakout (TREND regime)
│   ├── mean_reversion.py        # RSI(2) mean reversion (RANGE regime)
│   ├── trend_filter.py          # configurable long-only trend filter + optional vol target
│   ├── sma_crossover.py         # SMA crossover: raw baseline + optional ADX/ATR/RSI/MACD/volume entry filters
│   └── selector.py              # build_signal(): runs and combines strategies
│
├── backtesting/
│   ├── engine.py                # run_backtest(): positions, fees, borrow, fill models
│   └── pipeline.py              # run_pipeline(), sweep_grid(): shared by CLI and dashboard
│
├── portfolio/
│   ├── allocation.py            # constrained long-only allocation methods
│   ├── backtest.py              # rolling allocation, rebalance costs and benchmarks
│   ├── risk.py                  # historical portfolio risk, exposure and contributions
│   ├── metrics.py               # total/annual return, Sharpe, max drawdown, summary
│   ├── diagnostics.py           # trade/action logs, trade stats, regime table, yearly table
│   ├── robustness.py            # bootstrap Sharpe CI, random-timing test, paired Sharpe test
│   ├── walkforward.py           # walk-forward: choose on the past, score on the future
│   └── scorecard.py             # six pass/fail checks and the report
│
├── visualisation/plots.py       # matplotlib overview and detail charts (CLI)
├── visualisation/optimisation_tab.py # dashboard strategy research and optimisation workspace
├── optimisation/                # experiment engine: search spaces, objectives, chronology,
│                                # algorithms, robustness, SQLite store, CLI
├── research/                    # study scripts (portfolio, robustness, scorecard, ...)
├── live/signals_today.py        # daily paper-trading signals
├── live/log.py                  # signal-log reading/writing
├── live/track.py                # paper-trading tracker vs buy & hold
├── live/rebalance.py            # amounts and whole-share trades from the latest targets
├── tests/                       # pytest suite
├── archive/stockforge_v1/       # original TradingView Pine script and first Python version
├── images/                      # screenshots
└── .github/workflows/           # tests + SecretShield scans
```

---

## How it works

**Pipeline.** `download_prices` → `save_prices` / `load_prices` (SQLite) → `build_signal` → `run_backtest` → metrics and diagnostics. `backtesting/pipeline.py::run_pipeline` wraps everything from prices onward, and both `main.py` and the dashboard call it, so their numbers always agree.

**Regimes** (`strategies/regime.py`). Each day is labelled using the ADX and a rolling volatility percentile (252-day window, so no lookahead):

| Regime | Rule |
|---|---|
| TREND | ADX ≥ `ADX_TREND` |
| RANGE | ADX ≤ `ADX_RANGE` |
| CRISIS | volatility rank ≥ `VOL_CAP` (overrides the others) |
| NEUTRAL | everything in between |
| WARMUP | indicators not yet available |

**Strategies.**

- `trend_breakout`: enter when the close breaks above the prior 20-day high, exit below the prior 10-day low (mirrored for shorts). Allowed in TREND only.
- `mean_reversion`: enter when RSI(2) < 10, exit when the close is back above its 5-day average. Allowed in RANGE only.
- `trend_filter`: position = fraction of the configured moving averages that the close is above. The fixed live baseline uses 50/100/200 days without volatility scaling; optional `target_vol` scales exposure down, never above 1×. Long-only, always on.
- `sma_crossover` / `sma_crossover_filtered` (`strategies/sma_crossover.py`): the legacy 20/50 crossover, raw or with entry-only confirmation filters (ADX at least `SMA_ADX_MIN`, averages separated by at least `SMA_MIN_GAP_ATR` ATRs, RSI(14) and MACD on the trade side, volume at or above its 20-day average). Filters never delay an exit. They refuse entries in chop and accept later entries in trends; the lagging nature of moving averages is traded, not cured. No real-data result is claimed yet: grade it with the scorecard against the raw baseline before believing it.
- `build_signal` zeroes a strategy's signal outside its allowed regimes and averages the active strategies.

**Engine** (`backtesting/engine.py`).

- `position = signal.shift(1)`: a signal known at today's close is held from the next bar.
- `fill="close"` preserves the API name but executes at the next available close; a signal never earns a return from the bar whose close generated it. `fill="next_open"` executes at the next open: the old position earns the overnight gap, and the new one earns open→close.
- Fees are charged on turnover; short positions pay `SHORT_BORROW_RATE / 252` per day; the uninvested part of the portfolio (`1 − |position|`) earns `CASH_RATE / 252` per day (0 by default). Buy & hold is always fully invested, so it earns no cash yield.
- Outputs `equity`, `buy_hold`, `strategy_return`, `position`, `trade`, and the signal/regime columns.

**Portfolio research** (`portfolio/allocation.py`, `portfolio/backtest.py`, `portfolio/risk.py`).

- `python stockforge.py portfolio --help` exposes the same engine used by the dashboard and Python API. It uses adjusted close-to-close returns; allocation decisions for each scored period use only complete observations strictly before that period.
- `momentum` weights assets in proportion to positive trailing average log returns and stays in cash when all trailing momentum scores are non-positive. It is a transparent cross-sectional rule, not evidence that momentum persists.
- `risk_budget` minimizes squared differences between covariance risk-contribution shares and normalized user-supplied risk budgets. `risk_parity` remains the equal-risk special case.
- The default is long-only. Maximum weights below 1 can leave residual cash; minimum/maximum bounds are checked and infeasible bounds fail. Covariance-based optimizers use a small diagonal ridge for numerical stability and fail explicitly if the constrained solver does not converge.
- Group exposure caps require user-supplied classifications for every asset. Caps reduce investable exposure and can leave cash; realized asset/group weights may drift between scheduled rebalances.
- Rebalancing compares target weights with drifted holdings, charges the configured fee on absolute asset weight changes, and credits residual cash with the flat annual cash rate. The equal-weight benchmark rebalances at the selected frequency; buy & hold begins equal-weighted and does not rebalance.
- Price series are aligned to the union of observed trading dates. A prior close is carried as a stale mark on dates when an asset's market is closed; price-history gaps or trailing stale periods longer than 10 calendar days are rejected. The return simulator drops incomplete rows from direct return inputs and applies every benchmark to the same observations.
- Risk outputs are historical estimates, not predictions: annualized volatility, drawdowns and durations, concentration, exposures, correlation, covariance contributions, historical VaR/expected shortfall, normal-parametric tail estimates under an iid-normal assumption, and benchmark beta/tracking error when aligned data is supplied. See [Portfolio Engine V3](documentation/PORTFOLIO_ENGINE_V3.md) for formulas, timing, API usage, and limitations.

**Robustness tools** (`portfolio/robustness.py`, used by `research/robustness.py`).

- `sharpe_ci`: block-bootstrap confidence interval for the Sharpe ratio.
- `random_timing_test`: keeps your exposure and trade count but shifts positions to random dates. If real timing adds nothing, the actual Sharpe lands inside the shifted distribution (high p-value).
- `sharpe_diff_ci`: paired bootstrap of Sharpe(strategy) − Sharpe(buy & hold). If the interval includes 0, the difference is indistinguishable from noise.

**Scorecard** (`portfolio/scorecard.py`, run by `research/scorecard.py`). Runs one strategy on a list of US stocks from `--start` (default `EVAL_START`), gives each stock an equal share of the account, uses next-open fills, and grades the combined result with six checks. All six must pass for the verdict QUALIFIES:

**Band and rebalance** (`strategies/trend_filter.py`, `live/signals_today.py`, `live/rebalance.py`). With a volatility target the live signal drifts a little every day, which would mean tiny trades daily. A **band** holds the previous position until the target has moved by more than the band; a full exit (target exactly 0) always goes through. In backtests it is `trend_filter.signal(..., band=...)`; live, `apply_live_band` holds the last *logged* signal, so the log stays the record of what you were told to hold. `research.band_study` measures what a band costs in return and risk before you turn it on. The rebalance helper then turns weights into amounts and whole shares at the last logged close.

| Check | Needed |
|---|---|
| Sharpe ratio | at least 1.0 (the goal is 1.2) |
| Sharpe low estimate (bootstrap, 95%) | above 0 |
| Number of trades | at least 100 |
| Random timing p | below 0.05 |
| Winning years | at least two thirds |
| Sharpe with doubled costs | above 0 |

Buy & hold Sharpe, worst fall and yearly return are printed next to the strategy for comparison but are not graded. New strategies are added with one function and two dictionary lines in `strategies/registry.py`.

---

## Strategy research and optimisation

`optimisation/` adds a reusable experiment engine built on the existing strategies and `run_backtest` engine. It does not replace them.

- **Experiment framework:** unique IDs, strategy and parameter definitions, assets, dates, execution settings, objectives, status, errors, warnings, dataset fingerprint, software versions and a reproducible configuration hash. `optimisation.experiment.ExperimentConfig` serialises to JSON and reloads.
- **Chronology:** a final test period is reserved (explicit `test_start` or `test_fraction`). Parameter selection uses sequential validation windows earlier in the research period. Each fold's signals are built from prices truncated at the fold end. The final test period is evaluated once after selection. The nested walk-forward algorithm repeats selection on outer validation folds inside the research period and scores later outer test folds.
- **Search:** grid, seeded random, Gaussian-process Bayesian expected improvement (numpy/scipy only) and walk-forward-aware optimisation. Constraints, search budgets, duplicate prevention, invalid-configuration rejection, failed-trial recording and optional patience-based early stopping are supported. Grid searches larger than the budget are rejected instead of silently truncated.
- **Objectives:** Sharpe, Sortino, Calmar, total/annual return, maximum drawdown, volatility, turnover, transaction cost, exposure, concentration and worst-fold robustness. Weighted scores are transparent sums of direction-signed raw metrics; hard minimum/maximum bounds mark trials infeasible; Pareto fronts show trade-offs. Infeasible and failed trials stay visible.
- **Robustness:** adjacent-parameter sensitivity on validation folds, transaction-cost and slippage sensitivity on the final test period, calendar-period comparisons, cross-asset consistency, validation-to-test degradation, block-bootstrap Sharpe uncertainty (reusing `research.validation`), parameter stability from nested folds and equal-weight portfolio context with correlation and risk contributions.
- **Persistence:** `optimisation.store.ExperimentStore` stores experiment metadata, metrics, fold results, trials and errors in the existing SQLite database. Price history is not duplicated; experiments store asset names, periods and a dataset fingerprint. `compare` refuses different datasets or test periods unless mismatch is explicitly allowed.
- **Limitations:** historical results are not forecasts. Selection can overfit validation windows. Bayesian search is a small deterministic surrogate. The portfolio context is equal-weight strategy returns, not a full optimiser. The single-asset concentration measure is mean squared position. Early stopping is a computational heuristic, not a statistical proof.

---

## Quantitative intelligence and forecasting

`research/` and `portfolio/intelligence.py` extend the existing predictive, indicator, validation, backtesting, risk and database systems. No new third-party dependency was added: tree ensembles are small deterministic numpy implementations, and calibration/statistics use numpy/scipy.

- **Forecasting models:** linear and ridge regression, L2 logistic regression, a deterministic bootstrap random forest and deterministic shallow-tree gradient boosting. Tree models support regression and binary probability classification. Standardisation is fit inside each training fold only.
- **Targets and conversions:** `return` is the simple forward percentage return over the horizon; `price` is the future close; `direction` is 1 when the future close is higher; `volatility` is forward return dispersion (absolute return for 1-day, sample standard deviation of daily returns over the horizon). A return forecast converts to price as `predicted_price = last_close * (1 + predicted_return)`; a price forecast converts back with `predicted_return = predicted_price / last_close - 1`. A predicted return is never reported as a predicted price.
- **Chronology and uncertainty:** every evaluation uses purged, embargoed walk-forward folds; the embargo must be at least the horizon. `information_cutoff` and `prediction_timestamp` are the last price row. Classification probabilities come from validation-only Platt calibration and reliability curves/ECE/Brier/log-loss; prediction intervals are empirical residual quantiles from chronological out-of-sample folds, not normal-theory claims.
- **Ensembles:** `weighted_mean`, `mean` and `median`; inverse-error weights use only an inner validation split inside each training fold. Fold test observations never influence ensemble weights. Disagreement summaries report cross-model dispersion.
- **Forecast tracking:** SQLite table `forecast_predictions` stores prediction IDs, asset, model/version, target, horizon, timestamps/cutoff, predicted values/probabilities/price, intervals, feature/config metadata and outcomes. `evaluate_pending` computes actual outcomes strictly from closes after each cutoff and leaves immature predictions pending. This table is separate from paper-trading accounts and never places or promotes orders.
- **Market intelligence:** ADX/volatility-percentile regime labels reusing existing `strategies.indicators` and regime conventions; volatility regime, clustering autocorrelations and RiskMetrics-style EWMA estimates; inner-aligned returns/correlations, rolling correlations, beta and relative performance; and a structured market-condition summary reusing `data.validate.data_quality_report` with explicit warnings and disclaimers.
- **Portfolio intelligence:** additive scenario shocks with cash and concentration effects; stress scenarios (broad/severe declines, historical worst assets, volatility doubling, correlation spike, historical window and worst rolling window); Euler marginal/component risk contributions with correlation adjustments reusing `portfolio.risk`; and rebalancing suggestions with weight caps, minimum-trade thresholds, turnover, costs and optional risk comparison. None of these execute trades.
- **Explainability and monitoring:** standardised coefficient importance, validation-row permutation importance and tree impurity importance, plus local feature-ablation prediction explanations with uncertainty, historical performance and limitations. Rolling accuracy/error monitoring, Welch one-sided degradation tests requiring both significance and a material effect threshold, calibration degradation, PSI + KS distribution-shift tests and feature drift. Reports export JSON and Markdown.
- **Limitations:** forecasts and regime labels describe uncertain historical relationships, not facts. Calibration and intervals depend on the validation sample. Feature importance and explanations show model association/sensitivity, not causation. Monitoring alerts can lag or miss breaks. Rebalancing and stress outputs use documented assumptions and may not reflect real execution costs, liquidity or taxes. Regime labels describe the past and do not predict transitions. No model should be assumed to predict the future reliably.

---

## What the research found so far

These are results from the project's `research.robustness` run with **0% cash yield** (2006–now, split into 2006–2014 and 2015–now, next-open fills, 10 bps costs, equal-weight daily-rebalanced portfolio of the original asset-class ETFs: SPY, QQQ, ^NSEI, EFA, TLT, GLD). They will change as data refreshes. Current defaults have since expanded to nine US-listed ETFs and use different live lookbacks and volatility targeting; these historical rows describe the earlier configuration, not the current default.

| Variant | 2006–14 annual / Sharpe / max DD | 2015–now annual / Sharpe / max DD |
|---|---|---|
| Buy & hold | 9.7% / 0.75 / −41.6% | 10.8% / 0.99 / −21.0% |
| Original regime-gated, long-only | −0.2% / −0.03 / −13.2% | 0.0% / 0.02 / −9.5% |
| Original regime-gated, long+short | −5.8% / −1.09 / −43.8% | −3.5% / −0.75 / −36.7% |
| Close > 200-day SMA | 8.1% / 1.00 / −9.3% | 6.1% / 0.84 / −13.6% |
| Trend filter 50/100/200 | 6.4% / 0.88 / −10.9% | 5.5% / 0.85 / −12.7% |
| Trend filter + 10% vol target | 4.1% / 0.93 / −4.7% | 3.5% / 0.79 / −9.4% |

What this says:

1. **The original regime-gated strategy has no demonstrated edge.** About 0% a year as a portfolio, negative after 30 bps of costs, no single ticker beating random timing at p < 0.1. Adding shorts made it strictly worse.
2. **Trend filtering on a diversified basket holds up** as a *drawdown-control* tool: depending on the variant it earns roughly 30–85% of buy & hold's return (the plain 200-day filter is at the top of that range, the vol-targeted version at the bottom) with far shallower drawdowns, and a similar or slightly lower Sharpe. It does **not** beat buy & hold on return.
3. **It does not work on single stocks.** Trend variants beat buy & hold on Sharpe for 0 of 14 single tickers since 2015. The benefit comes from diversification across assets.
4. 2006–14 contains 2008, which flatters trend following; 2015–now is mostly a bull market, which hurts it.
5. **With cash earning a flat 5.88%** (Sharpe measured in excess of cash), the trend filters' Sharpe on the ETF basket is statistically indistinguishable from buy & hold's (every paired-bootstrap interval includes 0). Since 2015 they trail it on return and Sharpe while roughly halving drawdowns. The retired regime-gated strategy was significantly *worse* than buy & hold. The drawdown reduction, however, beats random timing on 8–10 of 14 tickers (median worst drawdown about −34% vs −52% for random timing with the same exposure), though the tickers share the same crashes, so that is not 14 independent tests. Think of trend filtering as insurance with a premium, not as alpha.
6. **On the Nifty alone** (`^NSEI`, 2007–now, 5.88% cash) the pattern repeats: Sharpe indistinguishable from buy & hold, and the worst drawdown beats random timing (p ≤ 0.016). In 2007–14, which includes 2008, buy & hold fell about −60% against roughly −15% for the 200-day and 50/100/200 filters. It is one series dominated by one crash, so treat it as supporting evidence, not proof.
7. **200 days is not a lucky window.** Across windows from 100 to 250 days the diversified portfolio's Sharpe stays between 0.49 and 0.74 and its worst drawdown between −8% and −13% (buy & hold: −42% and −21%). Short windows (50 days) do worse because of whipsaw and costs. Don't retune to the best-looking window of a sweep.
8. **Walk-forward (out-of-sample) test:** re-choosing the window every year from past data only gave a Sharpe indistinguishable from both the fixed 200-day window and buy & hold (every paired interval includes 0), with about half of buy & hold's drawdown (about −10% vs −21%) and a lower return (8–10% vs 11.5% a year, 2013–2026). Tuning adds nothing provable; the benefit is the trend filter itself.
9. **Scorecard baseline.** The original regime-gated long-only strategy on 25 large US stocks (from 2023, equal weight, next-open fills, 10 bps costs) scored a Sharpe of 1.23 and passed 5 of 6 checks, but failed the random timing test (p = 0.70): random dates did as well in 70% of tries. The Sharpe comes from market exposure in a strong bull market, not from timing skill. It returned 5.9% a year against 26.6% for buy & hold, with a worst fall of −7.0% against −18.8%. A high Sharpe alone proves nothing, which is why the scorecard has six checks.
10. **Rebalance band (real data).** For the live rule (50/100/200 vote, 10% vol target) on SPY, QQQ, EFA, TLT, GLD and ^NSEI at 3% cash, a band of 0.05 cut trade days from about 175 to 185 a year per ticker to about 40 with no measurable cost (2015 to now, 10 bps: Sharpe 0.46 to 0.48, max drawdown −7.8% unchanged). Wider bands trade less and look better at 30 bps costs, but the effect at 10 bps and on drawdown is mixed, so `LIVE_BAND` defaults to 0.05.
11. **Historical walk-forward on the retired live rule (2012–2026, 3% cash).** Re-choosing among 12 trend-vote rules each year picked 100/150/200 in all 15 years (mostly without a vol target). This period informed the old defaults and is therefore not an untouched holdout. The old rule's return was lower than Buy & Hold; these results are not evidence of a live edge. Current defaults revert to the unscaled 50/100/200 baseline.
12. **Historical scorecard on the retired live rule (ETF basket, from 2023, 3% cash):** NOT YET, 2 of 6 checks (Sharpe 0.63, random-timing p 0.76, 75 trades). No absolute edge was established. Its worst fall was −4.4% against −12.4% for buy & hold at 42% of the return (6.4% vs 15.3% a year). These results are not a holdout for current defaults.
13. **Cross-asset check for the slower rule (IEF, EEM, VNQ, DBC; 2012–2026, next-open, 10 bps, 3% cash).** The 100/150/200 rule with a 15% volatility target was selected in 8 of 15 annual folds. Walk-forward return was 3.4% a year, Sharpe 0.083 and max drawdown −11.6%, versus 4.7%, 0.201 and −24.9% for buy & hold. This supports a possible drawdown trade-off, not higher returns or proven predictive skill.

---

## Known limitations

- **Cash yield is a flat assumption.** `CASH_RATE` defaults to 0, which understates strategies that sit in cash a lot. Set it to a realistic short-term rate (the robustness script takes `--cash-rate`); real rates vary by country and over time, and a time-varying rate isn't modelled yet. Whenever a cash yield is set, Sharpe is measured in excess of it, otherwise idle cash would inflate it.
- **Costs are a flat per-turnover fee.** No bid/ask spread, market impact, taxes, or brokerage specifics.
- **Portfolio execution is return-only.** The portfolio simulator uses close-to-close returns with a one-period lag, not separate next-open and intraday fills. Missing dates for any selected asset are excluded from the common simulation window. Covariance and mean-return estimates can be unstable and historical optimization is not evidence of future superiority.
- **Data quality:** prices come from Yahoo Finance, which can contain invalid opens or suspicious moves. `data/validate.py` drops invalid OHLC rows and reports possible reverted spikes without rewriting history using future prices (`[data] ...` lines). It cannot catch everything, for example an unadjusted split; sanity-check the buy & hold numbers for any new ticker.
- **The paper tracker is a simulation:** it assumes you trade exactly at the quoted next open and rebalance daily to the logged weights. Real fills, spreads, minimum order sizes and days you skip will differ.
- **The rebalance plan is arithmetic, not advice:** it uses the last logged close, whole shares and one currency, and ignores taxes, lot sizes and broker minimums.
- **Daily bars only;** fills assume your order executes at the open (or close) price.
- **Survivorship and hindsight bias in the default universe:** the default tickers are well-known winners. Index/asset-class ETFs are the more honest test set. The scorecard's stock lists (`data/universe.py`) are today's large companies, so they carry the same bias.
- **Scorecard:** out of sample only means something if the strategy settings were chosen before looking at that period. Its random timing check approximates returns with close-to-close moves, applied equally to the real and the random versions. It grades an equal-weight mix of stocks and has no portfolio-level position sizing yet.
- **`^NSEI` is an index, not tradable.** India-listed ETFs (e.g. NIFTYBEES.NS, GOLDBEES.NS) have shorter histories and different costs.
- **Shorting:** retail investors generally can't hold overnight short positions in Indian cash equities; the long+short results are illustrative only.
- **Taxes and currency** (including buying US ETFs from India) are not modelled. Check the current rules with a tax professional.
- **Multiple testing:** every variant you try and every heatmap cell you inspect raises the chance of finding a "good" result by luck. Use the tune/check split and the luck tests.

---

## Dependencies

**Runtime** (`requirements.txt`)

| Package | Used for | Where |
|---|---|---|
| [yfinance](https://github.com/ranaroussi/yfinance) | Downloading daily price data | `data/fetch.py` |
| [pandas](https://github.com/pandas-dev/pandas) | Data handling and all backtest maths | everywhere |
| [numpy](https://github.com/numpy/numpy) | Numerics, bootstrap and luck tests | strategies, `portfolio/robustness.py`, `portfolio/scorecard.py` |
| [scipy](https://github.com/scipy/scipy) | Constrained optimization for minimum variance, maximum Sharpe and risk parity | `portfolio/allocation.py` |
| [matplotlib](https://github.com/matplotlib/matplotlib) | Charts from the CLI | `visualisation/plots.py`, `main.py` |
| [streamlit](https://github.com/streamlit/streamlit) | Web dashboard | `dashboard.py` |
| [plotly](https://github.com/plotly/plotly.py) | Interactive dashboard charts | `dashboard.py` |

**Development** (`requirements-dev.txt`): everything above plus [pytest](https://github.com/pytest-dev/pytest).

**Standard library only:** `sqlite3` (price cache), `argparse`, `pathlib`, `datetime`, `random`, `sys`.

`scipy` is now a runtime dependency for the constrained portfolio optimizers; other portfolio calculations use NumPy and pandas.

These projects are distributed under their respective licenses.

---

## Documentation

| Document | What it covers |
|---|---|
| [documentation/ALGORITHM_AUDIT.md](documentation/ALGORITHM_AUDIT.md) | Repository audit: implemented algorithms, data flow, confirmed fixes, limitations and evaluation roadmap |
| [documentation/USAGE.md](documentation/USAGE.md) | Step-by-step guide to using everything: CLI, dashboard, research scripts, live signals, Python library, recipes, troubleshooting |
| [documentation/FORECASTING_EVALUATION.md](documentation/FORECASTING_EVALUATION.md) | Multi-market forecasting methodology, model/target compatibility, baselines, reports and limits |
| [documentation/PORTFOLIO_ENGINE_V3.md](documentation/PORTFOLIO_ENGINE_V3.md) | Portfolio allocators and constraints, causal simulation timing, risk formulas, API usage and limitations |
| [documentation/POINT_IN_TIME_UNIVERSES.md](documentation/POINT_IN_TIME_UNIVERSES.md) | User-supplied membership intervals, availability checks, verification status, snapshots and point-in-time limits |
| [documentation/BENCHMARKS.md](documentation/BENCHMARKS.md) | Benchmark data conventions, provenance manifests, compatibility checks and strict/intersection alignment |
| [documentation/REPORTING_SCHEMA.md](documentation/REPORTING_SCHEMA.md) | Shared report envelope, strict serialization and loss-preserving migrations |
| [documentation/HISTORICAL_VALIDATION.md](documentation/HISTORICAL_VALIDATION.md) | Chronological scenario evaluation, cost assumptions, one-time holdout policy and persistence |
| [documentation/DASHBOARD.md](documentation/DASHBOARD.md) | Basic/advanced dashboard experiences, portfolio alignment controls and report behavior |
| [documentation/METHODOLOGY.md](documentation/METHODOLOGY.md) | How to evaluate a strategy honestly, the luck tests, metrics glossary, and a log of what has been tried |
| [documentation/PAPER_TRADING.md](documentation/PAPER_TRADING.md) | Using the daily signal script, what to track, and practical caveats |
| [documentation/ROADMAP.md](documentation/ROADMAP.md) | Planned improvements |
| [CHANGELOG.md](CHANGELOG.md) | What changed |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup and what new strategies need to show |

---

## Testing and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers the engine (including both fill models), the pipeline and parameter sweeps, the trend filter, the robustness statistics, and the scorecard helpers. GitHub Actions runs:

- **Tests:** `pytest` on every push and pull request (Python 3.12 and the newest 3.x; installs only pandas, numpy and pytest).
- **SecretShield:** secret scanning on every push and pull request, plus a weekly scheduled scan (Sundays, 00:00 UTC).

---

## Contributing

Contributions of strategies, indicators, metrics, data handling, visualisations, tests and docs are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. For larger changes, especially new strategies, open an issue to discuss it before doing significant work. If you add a strategy, evaluate it with `research.robustness` and the scorecard rather than a single-ticker chart.

---

## License

MIT, see [LICENSE](LICENSE).

---

## Disclaimer

StockForge is for research and education. It is **not financial advice**, and nothing here is a recommendation to buy or sell any security. Backtests are hypothetical, rely on assumptions that differ from real trading, and do not guarantee future results. You can lose money. Do your own research and consider speaking to a qualified financial and tax professional.

## Offline run and Alpaca setup

`python main.py` downloads Yahoo data and is long/cash by default (`--short` restores shorting).
To run on local files: `python scripts/fetch_sample_data.py sample_data` then
`python main.py --data-dir sample_data --save-charts reports/my_run`.

For Alpaca, open the dashboard's Advanced "Market data" tab and choose **Alpaca**. You supply your
own keys. They are checked with Alpaca, then saved in the OS keyring (`pip install keyring`) or an
owner-only file in `~/.config/stockforge`. Alpaca candles can be backtested there or with
`python -m research.candles_cli SPY --timeframe 1h --start 2026-01-01`; other features use daily Yahoo data.
Optional cross-check libraries: `pip install -r requirements-optional.txt`, then
`python main.py --verify-metrics`.

## Development setup and data audit
Use a virtual environment, `python -m pip install -r requirements-dev.txt`, then `python -m pytest`.
To inspect rejected or unusual price rows: `python -m research.data_audit` (downloads from Yahoo).
