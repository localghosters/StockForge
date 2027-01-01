# StockForge usage reference

This guide documents the commands and user-facing features exposed by the current
`stockforge.py` dispatcher, the original `main.py` backtest, and the standalone research
modules. Run commands from the repository root. Options can change; ask the program for
the current parser options with `python stockforge.py COMMAND --help` or
`python stockforge.py GROUP SUBCOMMAND --help`.

> **Scope and safety:** StockForge is under development. It is a backtesting and research
> project, not financial advice. It has no broker connection. Signal generation,
> rebalance planning and persistent paper accounts do not execute real trades. Simulated
> fills do not predict real fills.

## Contents

- [Setup and shared behavior](#setup-and-shared-behavior)
- [Command map](#command-map)
- [Daily signals and tracking](#daily-signals-and-tracking)
- [Backtesting and dashboard](#backtesting-and-dashboard)
- [Research and analysis commands](#research-and-analysis-commands)
- [Forecasting and intelligence](#forecasting-and-intelligence)
- [Persistent paper accounts](#persistent-paper-accounts)
- [Configuration, data and outputs](#configuration-data-and-outputs)
- [Python interfaces](#python-interfaces)
- [What the results do and do not mean](#what-the-results-do-and-do-not-mean)

## Setup and shared behavior

StockForge is developed and tested with Python 3.12 and also used with Python 3.14; older
Python versions are untested. Install runtime dependencies (including the dashboard) from
the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python stockforge.py doctor
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To install the
development test dependency as well, use `pip install -r requirements-dev.txt`.

The main entry point is:

```text
python stockforge.py COMMAND [OPTIONS]
```

`python stockforge.py help` lists commands, `python stockforge.py --version` prints the
version, and `python stockforge.py doctor --online` checks required packages, writable
folders, the configured live basket and a small data download. `doctor` creates/checks
`database/` and `results/` under the repository. The command launcher forwards remaining
arguments to the selected command.

First-time network data normally comes from Yahoo Finance through `yfinance`. The project
uses daily, adjusted market data and a local SQLite database. Some research commands also
accept an OHLCV CSV; their `--help` output documents the exact input flags.

## Command map

These are the names in `stockforge.py`'s dispatcher. Commands with a group have the
following implemented subcommands:

| Command | Purpose |
|---|---|
| `doctor [--online]` | Check Python packages, required writable folders, live config and optionally data access. |
| `version` | Print StockForge's version. `--version` and `-V` are also accepted. |
| `dashboard` | Start the Streamlit application. |
| `signals` | Compute and log next-session trend-filter target weights. |
| `track` | Simulate the logged signal history versus equal-weight buy & hold. |
| `rebalance` | Turn the latest logged weights into a non-executing trade/share plan. |
| `backtest` | Run the same configured original backtest as `python main.py`. Its settings are in `config.py`; this is not an argparse-based backtest command. |
| `robustness` | Compare fixed research variants across assets, periods, fill assumptions, costs and luck tests. |
| `lookback` | Check sensitivity to moving-average lookback choices. |
| `walkforward` | Select trend settings using prior data and score later periods. |
| `bandstudy` | Measure trading-frequency and performance effects of a rebalance band. |
| `scorecard` | Grade a registered strategy using six pass/fail checks. |
| `portfolio` | Construct and backtest long-only multi-asset allocations. |
| `predict` | Evaluate Ridge or logistic predictive models with chronological folds. |
| `risk` | Run the profit-activated trailing-stop research simulation. |
| `validate` | Run chronological strategy validation and write JSON/Markdown reports. |
| `paper` | Manage local simulated paper accounts and orders. |
| `optimise` | Create, run, inspect, compare, export and reproduce optimisation experiments. |
| `forecast` | Generate, compare, inspect and evaluate recorded forecasts. |
| `intelligence` | Market/portfolio analysis, stress and scenario analysis, monitoring and reports. |

Supported subcommands:

- `optimise`: `create`, `run`, `status`, `show`, `list`, `compare`, `export`, `reproduce`.
- `forecast`: `generate`, `compare`, `history`, `evaluate`.
- `intelligence`: `regimes`, `volatility`, `correlation`, `summary`, `stress`, `scenario`,
  `risk`, `rebalance`, `monitor`, `report`.
- `paper`: `create`, `list`, `balance`, `order`, `cancel`, `fills`, `equity`.

Use `python stockforge.py GROUP --help` for group usage and
`python stockforge.py GROUP SUBCOMMAND --help` for that subcommand's option list.
`python stockforge.py backtest --help` is not a backtest option reference: `backtest`
launches `main.py`, which reads `config.py`.

## Daily signals and tracking

### `signals`

Run after the market closes to generate targets for the next session:

```bash
python stockforge.py signals
python stockforge.py signals SPY QQQ GLD
python stockforge.py signals --vol-target 0
python stockforge.py signals --no-log
```

With no ticker arguments, the basket comes from `LIVE_TICKERS` in `config.py` (currently
`SPY`, `QQQ`, `EFA`, `TLT`, `GLD`, `IEF`, `EEM`, `VNQ`, `DBC`). The default annual
volatility target is `LIVE_VOL_TARGET` (currently `0.15`); `0` disables it for a run.
The trend score is the share of configured 100/150/200-day lookbacks that price is above;
volatility targeting can scale exposure down. Each asset gets its signal divided by the
number of basket assets, so weights are capped at `1/N`; after 60 tracked days, a 7.5%
portfolio drawdown halves targets until recovery above 3.75%. Uninvested weight is cash.

The output includes ticker, last date and close, distance from the 200-day average,
signal, weight and (when applicable) previous weight/change status. `--band` sets the
rebalance band (default `LIVE_BAND`); `--min-change` controls the displayed change
threshold (default 0.01, or one percentage point). Full exits are not held back by the
band. Unless `--no-log` is specified, the run is appended to
`results/signals_log.csv`. This file is the input to `track` and `rebalance`.

Each ticker needs enough valid history for the long moving averages (about 200 trading
days). Failed or insufficient downloads are skipped; if none are usable, the command
fails. Check `last_date` before acting on paper; a data provider can lag the market close.

### `track`

```bash
python stockforge.py track
python stockforge.py track --fee-rate 0.001 --cash-rate 0.03
python stockforge.py track --log path/to/signals_log.csv
```

Reads the signal log, fetches prices and simulates close-decided weights taking effect at
the next open. The old weights earn the overnight return; the new weights earn
open-to-close. Changes pay `LIVE_FEE_RATE` unless `--fee-rate` overrides it. The
comparison is equal-weight daily-rebalanced buy & hold of the same assets. Output
includes total return, annualised return (withheld until at least 60 trading days),
maximum drawdown, average invested exposure, turnover and current target weights.
Unchanged days carry forward the previous target. The command does not create orders.

### `rebalance`

```bash
python stockforge.py rebalance --capital 1000000
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv
python stockforge.py rebalance --holdings holdings.csv --cash 50000
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv --output plan.csv
```

The input holdings file is one `TICKER,shares` per line; a header is ignored. The plan
uses targets and closing prices from the latest signal log, rounds target holdings down
to whole shares, ignores trades smaller than `--min-trade` (default 0.005 of capital),
and estimates costs using `LIVE_FEE_RATE` or `--fee-rate`. Supply `--capital`, or supply
holdings and optional `--cash` so capital can be estimated. `--log` selects another
signal log; `--output` writes the plan table to CSV.

Prices are the last logged closes, one currency is assumed for all tickers, and actual
fills will differ. A plan is not an order. It warns if its prices are more than four
calendar days old.

Persistent simulated paper orders are separate from this signals/log workflow; see
[Persistent paper accounts](#persistent-paper-accounts).

## Backtesting and dashboard

### Original configured backtest

Both commands run the original backtest:

```bash
python main.py
python stockforge.py backtest
```

`main.py` reads `TICKERS`, `START_DATE`, `EVAL_START`, capital, fees, shorting,
borrow/cash rates and chart/output settings from `config.py`. It downloads and stores
prices, then prints regime tables, strategy contribution, trade statistics, results by
side, recent actions, yearly returns and summary metrics. If `SHOW_CHARTS` is true it
opens charts; if `SAVE_FILES` is true it writes per-ticker trades and daily results plus
an overview image in `results/`.

`main.py` runs the Donchian breakout. The dashboard also exposes long-only trend filters,
RSI(2) mean reversion, momentum and raw/filtered SMA crossover strategies. No strategy is
gated by market-regime labels; those remain descriptive analytics.

The engine applies a signal only after the signal bar has completed. The compatible
`close` setting executes at the next available close; `next_open` executes at the next
open and separates overnight and intraday returns. The result includes gross and net
returns, costs on actual position changes, turnover, open/closed trade status and borrow
costs. Buy & hold is shown as a comparison.

### Dashboard

```bash
python stockforge.py dashboard
```

The command starts Streamlit. The research workspace runs when you press the relevant
button; data downloading may take time. The dashboard includes:

The default tabs are **Backtest Overview**, **Paper tracking** and **Scorecard**.
Monitoring and the other research views are in the **Advanced Dashboard** section.

- **Today's signals:** compute live-basket target weights, optional log append and band,
  plus non-executing position sizing/rebalance planning.
- **Paper tracking:** simulate logged signals against equal-weight buy & hold.
- **Backtest Overview:** capital allocation, per-ticker table with Sharpe, Sortino and Calmar
  ratios, and equity charts.
- **All metrics and ticker detail:** summaries, an overfitting and significance table (Omega
  Ratio, PSR, DSR, PBO, Sharpe and alpha t-statistics), equity comparisons,
  candlestick/action markers, drawdowns, regime views, strategy contributions and trade
  diagnostics.
- **Trades & export:** trade/action logs and CSV downloads.
- **Portfolio research:** allocation methods, historical risk contributions, correlations,
  performance benchmarks and rebalance history.
- **Parameter sweep:** two-parameter heatmap for Donchian and RSI settings; maximum 150
  cells. Choosing the best point on the scored period is overfitting.
- **Scorecard:** compare registered strategies on the fixed nine-ETF basket plus any sidebar Extra tickers, and inspect saved runs.
- **Predictive and risk research:** chronological model evaluation and stop assumptions.
- **Strategy research & optimisation:** configure experiments, search algorithms,
  chronology, objectives and inspect trial/robustness output.
- **Market intelligence, forecasting lab, portfolio intelligence and research reports.**

Research controls generally require pressing the corresponding run button. Dashboard data
and result caching can make repeated runs reuse earlier results; Streamlit's cache can be
cleared from its menu.

## Research and analysis commands

### Robustness, lookbacks, walk-forward and rebalance band

```bash
python stockforge.py robustness
python stockforge.py robustness SPY QQQ GLD --cash-rate 0.03
python stockforge.py lookback
python stockforge.py walkforward --rule vote --train-years 8
python stockforge.py bandstudy SPY QQQ GLD --cash-rate 0.03
```

`robustness` compares the original long-only/long-short strategies, a 200-day filter, a
multi-lookback trend filter and its volatility-targeted version. It tests multiple
periods, close versus next-open fills, 10 versus 30 basis-point costs, diversified
portfolios, confidence intervals and random-timing/drawdown luck tests.

`lookback` checks a range of trend windows rather than assuming one window is special.
`walkforward` re-selects settings from earlier data and tests them on later data; `--rule`
accepts `sma` or `vote`, and options include `--cash-rate`, `--train-years`,
`--step-years` and `--rolling`. `bandstudy` tests rebalance bands to quantify trade
frequency and cost/performance trade-offs. Use `--help` for the default ticker sets and
all arguments.

The older direct-module forms are also present:
`python -m research.robustness`, `python -m research.lookback_sensitivity`,
`python -m research.walk_forward`, and `python -m research.band_study`.

### Scorecard

```bash
python stockforge.py scorecard
python stockforge.py scorecard --strategy live_rule --universe etf_assets --cash-rate 0.03
python stockforge.py scorecard --strategy buy_and_hold --universe etf_assets
```

Registered strategies include `trend_filter`, `trend_filter_vol10`, `live_rule`,
`sma_crossover`, `sma_crossover_filtered`, `sma200`, `buy_and_hold`,
`donchian_breakout`,
`rsi2_mean_reversion`, `momentum_12_1`. The scorecard's available strategies and
universe (the default nine-ETF basket plus repeatable `--ticker` extras) are validated
by its parser; inspect `python stockforge.py scorecard --help`.
Its six checks cover Sharpe, bootstrap Sharpe lower estimate, trade count, random timing,
positive years and doubled costs. Uses equal weighting and next-open fills. Stock lists
can have survivorship/look-ahead bias; a passing heuristic score is not proof of an edge.

### Strategy optimisation (`optimise`)

An experiment selects parameters from validation folds and evaluates the selected
configuration on a separate final test period. The final test is not used to select the
winner. The feature set includes grid, seeded random, Bayesian and nested walk-forward
search; hard parameter constraints; weighted multi-metric objectives and Pareto
comparisons; recorded trial errors; parameter/cost/slippage sensitivity; and
SQLite-backed experiment history.

```bash
python stockforge.py optimise run --experiment-id sma-study --assets SPY \
  --strategy sma_crossover \
  --space '{"short_window":[10,20],"long_window":[50,100]}' \
  --algorithm grid --budget 4 --test-start 2023-01-01

python stockforge.py optimise status sma-study
python stockforge.py optimise show sma-study
python stockforge.py optimise compare sma-study another-study --metric sharpe
python stockforge.py optimise export sma-study --format markdown --output results/sma-study.md
python stockforge.py optimise reproduce sma-study
```

`create` saves a configured experiment without running it. `run` creates/runs an
experiment. `status` reports progress; `show` prints trials and robustness details;
`list` lists recent experiments; `compare` ranks saved experiments; `export` writes JSON
or Markdown; and `reproduce` reruns a stored configuration. `compare` checks that dataset,
asset set and test period match, unless `--allow-mismatched` is explicitly supplied.

`--strategy` names a strategy in the registry; `--assets` is comma-separated. Use
`--space` for JSON parameter choices or ranges and optionally `--constraints` and
`--objectives` for parameter constraints and metrics. The algorithms are `grid`,
`random`, `bayesian`, and `walk_forward`. Chronology can be set with `--test-start` or
`--test-fraction`, `--folds`, `--validation-size`, `--embargo`, `--rolling`, and
training/outer-fold sizes. Other configuration includes `--budget`, `--seed`,
`--patience`, `--fee`, `--capital`, `--borrow`, `--cash-rate`, `--fill`, `--short`,
`--no-robustness` and `--metadata`. Use `--spec FILE` to load a JSON experiment
configuration. `--csv FILE --asset NAME` supplies offline OHLCV data for a single asset;
`--db PATH` selects the SQLite experiment database.

Do not treat a selected configuration as a recommendation: parameter selection can still
overfit the research sample, and one held-out period is only one historical test.

### Portfolio allocation research

```bash
python stockforge.py portfolio SPY QQQ EFA TLT GLD \
  --method minimum_variance --lookback 126 --min-observations 60 \
  --rebalance monthly --start 2023-01-01 --cash-rate 0.03 \
  --max-weight 0.40 --output results/portfolio.csv
```

Available allocation methods are `equal_weight`, `inverse_volatility`,
`minimum_variance`, `maximum_sharpe`, and `risk_parity`. If no tickers are supplied, the
live basket is used. The command estimates from trailing observations that precede each
scored period, then applies weights with fees and cash yield. It compares with
equal-weight-rebalanced and non-rebalanced buy & hold series and reports historical
risk/performance diagnostics.

Options include lookback/minimum history, rebalance frequency (`daily`, `weekly`,
`monthly`, `quarterly`, `yearly`), fee/cash rates, min/max asset weights, cash reserve,
risk-control limits and CSV output. The risk controls exposed by the CLI include
maximum position weight and exposure; drawdown-triggered reduced exposure; daily,
weekly or monthly loss limits with a cooldown; volatility targeting; maximum holding
period with cooldown; and concentration limits based on HHI or absolute correlation.
Some constraints may be infeasible; insufficient history or optimizer failure is
reported rather than silently defaulted. The return-only portfolio simulator does not
model overnight versus intraday fills.

### Predictive research (`predict`)

```bash
python stockforge.py predict SPY --target return --model ridge --horizon 1 \
  --train 252 --test 63
python stockforge.py predict SPY --target direction --model logistic --horizon 5
```

The `predict` command evaluates Ridge return/volatility regression or logistic
direction classification in chronological walk-forward folds; its parser supports
`return`, `direction`, and `volatility` targets and requires the logistic model for
direction. Features include lagged return, rolling volatility, momentum, ATR and volume.
It prints fold and aggregate metrics. It is a retrospective evaluation, not a live
signal.

### Strategy validation (`validate`)

```bash
python stockforge.py validate SPY QQQ --entry-windows 10,20,30 \
  --train-size 252 --validation-size 63 --test-size 63
```

This command validates trend-breakout entry-window choices in chronological folds and
writes `results/research_validation.json` and
`results/research_validation.md` by default. Options include training, validation, test
and step sizes, `--rolling`, entry/exit windows, fee, start/end dates and output paths
`--json` and `--markdown`. It does not automatically promote a winning setting.

### Risk study (`risk`)

```bash
python stockforge.py risk SPY --activation 0.05 --method atr --trail 0.03
```

Evaluates a profit-activated trailing-stop setup. Options include activation/trailing
thresholds, min/max stop distance, method (`fixed`, `atr`,
`rolling_volatility`), execution mode (`close` or `ohlc`), fee and capital. The default
`close` execution is not an intraday fill simulation; OHLC use depends on the bars
provided by the selected execution path.

### Other standalone research modules

These module commands are implemented, but are not names in the `stockforge.py`
dispatcher:

```bash
python -m research.compare_variants
python -m research.frequency_sweep
python -m research.long_vs_short
```

`compare_variants` and `frequency_sweep` read data from the local database; run
`python main.py` first to populate it. `long_vs_short` runs a comparison using the
configured data flow. They are research scripts rather than daily signal commands.

## Forecasting and intelligence

### Forecasts (`forecast`)

```bash
python stockforge.py forecast generate SPY --model ridge --target return --horizon 5
python stockforge.py forecast compare SPY --target direction --horizon 5
python stockforge.py forecast history --asset SPY
python stockforge.py forecast evaluate --asset SPY
```

Forecast models are `ridge`, `linear`, `logistic`, `random_forest` and
`gradient_boosting`; logistic is for direction classification. Targets are `return`,
`direction`, `price` and `volatility`. Outputs use chronological walk-forward evaluation,
validation-based calibration/intervals where applicable, and an information cutoff.
`compare` evaluates models on identical folds and can include a mean, median or
validation-weighted ensemble. `generate` records forecasts in SQLite unless `--no-save`
is used; `history` filters records; `evaluate` scores predictions only after their
outcome horizon is available. Single-asset commands accept `--csv` with `--asset` for
local OHLCV input; `--db` selects a forecast database and `--json` emits JSON.
Forecasts are not orders or guaranteed future prices.

### Intelligence (`intelligence`)

All intelligence commands are analytics only. Single-asset data can use the configured
market fetch/cache or an OHLCV CSV; multi-asset analysis reads cached prices. See each
subcommand's `--help` for complete flags. Available analyses:

| Subcommand | What it reports |
|---|---|
| `regimes` | Historical trend/range/crisis/neutral/warmup labels and recent series. |
| `volatility` | Realized/rolling volatility, clustering and EWMA-style estimates. |
| `correlation` | Aligned cross-asset correlations, optional rolling values and benchmark comparison. |
| `summary` | Structured market-condition summary and optional forecast context. |
| `stress` | Portfolio losses under built-in or supplied stress scenarios, optionally including historical windows. |
| `scenario` | Hypothetical per-asset shocks applied to supplied portfolio weights. |
| `risk` | Portfolio volatility decomposition, concentration and per-asset contributions. |
| `rebalance` | Target-weight suggestion with caps, small-trade threshold and estimated costs; never executed. |
| `monitor` | Forecast error/calibration degradation and optional feature-drift monitoring from recorded forecasts. |
| `report` | JSON or Markdown market/research report with optional model comparison, importance, risk and stress sections. |

Example calls:

```bash
python stockforge.py intelligence regimes SPY --last 10
python stockforge.py intelligence correlation --assets SPY,QQQ,TLT --window 60 --benchmark SPY
python stockforge.py intelligence scenario \
  --weights '{"SPY": 0.6, "TLT": 0.4}' \
  --shocks '{"SPY": -0.15, "TLT": 0.05}'
python stockforge.py intelligence monitor --asset SPY --window 20 --json
python stockforge.py intelligence report SPY --benchmark QQQ --output results/research.json
```

Scenarios, risk numbers, regimes and suggested rebalances are based on historical or
explicit assumptions; they are not predictions or trade instructions.

## Persistent paper accounts

Paper accounts are stored separately from the signal CSV. They are local simulations;
they have no broker connection and do not produce real fills.

```bash
python stockforge.py paper create demo --cash 100000
python stockforge.py paper list
python stockforge.py paper balance demo
python stockforge.py paper order demo buy SPY 2 --type market
python stockforge.py paper fills demo
python stockforge.py paper equity demo
python stockforge.py paper cancel 1
```

`create` needs a name and `--cash`; add `--allow-shorts` to enable shorts for the account.
Orders accept `buy` or `sell`, symbol and quantity, with order type `market`, `limit` or
`stop`; limit/stop prices are supplied using `--limit-price` and `--stop-price`.
`cancel` takes an order ID. `balance`, `fills` and `equity` accept an account name or ID.
The optional `--database PATH` selects another SQLite database and must be placed before
the paper subcommand, for example:

```bash
python stockforge.py paper --database paper.sqlite create demo --cash 100000
```

The CLI stores accounts, orders, fills, transactions and snapshots in SQLite. Execution
assumptions and order processing are also available through the Python
`PaperTradingStore` API; the CLI does not simulate broker connectivity. The separate
`signals` tracker and paper account order book are not automatically linked.

## Configuration, data and outputs

Edit `config.py` to change global defaults. The most-used settings are:

| Setting | Default | Used for |
|---|---|---|
| `TICKERS` | `SPY`, `QQQ`, `EFA`, `TLT`, `GLD`, `IEF`, `EEM`, `VNQ`, `DBC` | Default ETF universe for the CLI backtest and dashboard. |
| `START_DATE`, `END_DATE` | `2004-01-01`, `None` | Price history interval; earlier data is warm-up. |
| `EVAL_START` | `2012-01-01` | Default scored-period start. |
| `INITIAL_CAPITAL`, `FEE_RATE` | `100000`, `0.001` | Original backtest capital and proportional turnover fee. |
| `ALLOW_SHORT`, `SHORT_BORROW_RATE` | `False`, `0.02` | Shorting is disabled by default. |
| `CASH_RATE` | `0.0` | Flat annual yield assumed on uninvested capital. |
| `LIVE_TICKERS` | `SPY`, `QQQ`, `EFA`, `TLT`, `GLD`, `IEF`, `EEM`, `VNQ`, `DBC` | Default live signal/tracker basket. |
| `LIVE_VOL_TARGET`, `LIVE_FEE_RATE`, `LIVE_BAND` | `0.15`, `0.001`, `0.05` | Signal volatility target, paper-tracker fee and signal rebalance band. |
| `LIVE_LOOKBACKS` | `(100, 150, 200)` | Moving averages in the live trend vote. |
| `LIVE_DRAWDOWN_REDUCTION`, `LIVE_DRAWDOWN_REACTIVATION`, `LIVE_DRAWDOWN_REDUCED_EXPOSURE` | `-0.075`, `-0.0375`, `0.5` | After 60 tracked days, halve paper-signal targets at a 7.5% drawdown until recovery above 3.75%. |
| `SHOW_CHARTS`, `SAVE_FILES`, `DETAIL_TICKERS` | `True`, `False`, `["SPY"]` | CLI chart and output behavior. |

Regime thresholds `ADX_TREND`, `ADX_RANGE`, and `VOL_CAP` control only descriptive
regime labels; strategies are not gated by those labels. Crossover periods are
`SHORT_WINDOW` and `LONG_WINDOW`. Read `config.py` for
the exact current values and comments.

Common generated files and databases:

- `database/stockforge.db`: local price cache and various research/paper records.
- `results/signals_log.csv`: appended live-signal snapshots, unless `--no-log` is used.
- `results/`: optional backtest exports; validation defaults; output paths explicitly
  passed to commands.
- `forecast_predictions` and optimisation records: SQLite persistence for forecasts
  and experiments, not broker orders.

Use Yahoo Finance ticker forms such as `AAPL`, `INFY.NS` or `^NSEI` as appropriate.
Provider data can be stale, revised or unavailable; indexes are not necessarily
tradable products.

## Python interfaces

StockForge also exposes Python functions. For example, a user-supplied signal can be
backtested with the same lagged engine:

```python
from backtesting.engine import run_backtest
from data.fetch import download_prices
from portfolio.metrics import summary

prices = download_prices("SPY", "2010-01-01")
prices["signal"] = (prices["close"] > prices["close"].rolling(200).mean()).astype(float)
result = run_backtest(prices, initial_capital=100_000, fee_rate=0.001, fill="next_open")
print(summary(result))
```

The engine shifts the signal to apply it on the next bar; compute indicators using the
full history before slicing the scored dates so they have warm-up observations.
Additional reusable modules include:

- `data.fetch`, `data.validate`: market data and data-quality checks.
- `strategies.*`, `strategies.selector`: signal implementations and combination.
- `backtesting.pipeline`, `backtesting.engine`, `backtesting.execution`: pipeline,
  simulation and execution-cost/liquidity models.
- `portfolio.allocation`, `portfolio.backtest`, `portfolio.metrics`, `portfolio.risk`,
  `portfolio.robustness`: allocation, historical backtests and diagnostics.
- `research.forecasting`, `research.validation`, `research.intelligence_cli` and
  `optimisation.*`: research workflows and experiment/forecast persistence.

The existing [documentation/USAGE.md](../documentation/USAGE.md) includes additional
library examples, dashboard explanations and troubleshooting. Use
`python -m pytest -q` to run the test suite after installing `requirements-dev.txt`.

## What the results do and do not mean

- A backtest is a simulation with the supplied price data and assumptions. The `close`
  API option means next available close; next-open additionally models the overnight gap.
- Fees, spread, slippage, liquidity, taxes, and market impact in real trading can differ
  from the assumptions. Not every CLI simulates all of them.
- Historical parameter search can overfit even when validation folds and a final test
  period are separated. Keep validation and final-test results distinct.
- Forecast calibration, prediction intervals, monitoring alerts, stress scenarios and
  risk contributions are sample-based analyses. They are uncertain and can fail to
  describe future market behavior.
- Project research reports the diversified trend filter primarily as a drawdown-control
  approach with lower or similar returns to buy & hold, not a demonstrated return
  advantage. The retired regime-gated strategy showed no edge in the project's
  historical tests.
- Paper-trading signals and simulated orders do not execute, guarantee fills or replace
  independent review of tradability, fees, regulations and taxes.

For the project's research protocol and evidence, see
[documentation/METHODOLOGY.md](../documentation/METHODOLOGY.md) and
[documentation/PAPER_TRADING.md](../documentation/PAPER_TRADING.md).
