# StockForge usage guide

How to install, configure and use every part of StockForge: the command-line tool, the web
dashboard, the research scripts, the daily signal generator, and the Python library.

> **Not financial advice.** StockForge is a research tool. Backtests are hypothetical and
> don't guarantee future results.

**Contents**

1. [The 60-second mental model](#1-the-60-second-mental-model)
2. [Install](#2-install)
3. [Configure](#3-configure)
4. [Command-line tool (`main.py`)](#4-command-line-tool-mainpy)
5. [Web dashboard](#5-web-dashboard)
6. [Research scripts](#6-research-scripts)
7. [Daily signals (`live/signals_today.py`)](#7-daily-signals)
8. [Using StockForge as a Python library](#8-using-stockforge-as-a-python-library)
9. [Recipes](#9-recipes)
10. [Troubleshooting](#10-troubleshooting)
11. [Common questions](#11-common-questions)

---

## 1. The 60-second mental model

```
prices ──► signals ──► backtest ──► results ──► metrics, diagnostics, charts
(yfinance)  (strategies)  (engine)   (a DataFrame)
```

1. **Prices:** daily open/high/low/close/volume, downloaded from Yahoo Finance and cached in a local SQLite file.
2. **Signals:** a strategy turns prices into a position target for each day (`+1` long, `0` cash, `-1` short, or anything in between).
3. **Backtest:** the engine holds yesterday's signal today, charges fees and borrow cost, and builds an `equity` curve next to a `buy_hold` curve.
4. **Output:** a table of results, plus diagnostics, charts and statistics on top.

Every entry point (the CLI, the dashboard, the research scripts) is a different front-end on this same flow.
See [Canonical multi-market evaluation](CANONICAL_EVALUATION.md) for execution, cost assumptions,
benchmarks, reproducibility and current data limitations.

**Two honest warnings before you start**

- The default (original) strategy lost to buy & hold in the project's own tests and showed no edge. The trend-filter strategy is the one with evidence behind it, and only as a *diversified portfolio*. See [METHODOLOGY.md](METHODOLOGY.md).
- A pretty equity curve on one ticker means very little. Use the [robustness study](#robustness-study) before believing anything.

---

## 2. Install

Requires **Python 3.12 or newer** (developed and tested on 3.12 and also used on 3.14; older versions are untested) and internet access for downloading prices.

```bash
git clone https://github.com/localghosters/StockForge.git
cd StockForge

python -m venv .venv
```

Activate the virtual environment:

| Where | Command |
|---|---|
| Linux / macOS / WSL | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |

Install and verify:

```bash
pip install -r requirements-dev.txt     # runtime packages + pytest
python -m pytest -q                      # should end with "passed"
```

Use `requirements.txt` instead if you don't need the tests.

> **Always run commands from the repository root** (the folder containing `config.py`).
> Scripts inside packages are run as modules: `python -m research.robustness`, not
> `python research/robustness.py`.

### One command for everything

```bash
python stockforge.py doctor       # check your install (add --online to test data access)
python stockforge.py signals      # today's target weights, logged for the tracker
python stockforge.py track        # paper portfolio vs buy & hold
python stockforge.py rebalance --capital 1000000   # amounts and share counts for your capital
python stockforge.py portfolio SPY QQQ TLT --method risk_parity --start 2023-01-01
python stockforge.py research-data --help
python stockforge.py predict SPY --target return --horizon 1 --train 252 --test 63
python stockforge.py risk --activation 0.05 --method atr --trail 0.03
python stockforge.py validate SPY --entry-windows 10,20,30 --train-size 252
python stockforge.py paper create demo --cash 100000
python stockforge.py dashboard    # the web app
python stockforge.py help         # every command
```

Arguments after a command are passed through, so `python stockforge.py signals SPY QQQ --vol-target 0`
and `python stockforge.py robustness --cash-rate 0.03` work. The `python -m ...` forms used elsewhere
in this guide are equivalent.

The `research-data` command provides provider-neutral input validation and historical research
workflows. It does not fetch or certify historical constituent or benchmark datasets. Start with
[point-in-time universes](POINT_IN_TIME_UNIVERSES.md), [benchmark manifests](BENCHMARKS.md),
[report schema migration](REPORTING_SCHEMA.md) and [historical validation](HISTORICAL_VALIDATION.md).
For the basic and advanced web experience, see the [dashboard reference](DASHBOARD.md).

---

## 3. Configure

Everything lives in `config.py`. These are the settings you're most likely to change:

| Setting | Default | What it does |
|---|---|---|
| `TICKERS` | `SPY`, `QQQ`, `EFA`, `TLT`, `GLD`, `IEF`, `EEM`, `VNQ`, `DBC` | Default ETF tickers for `main.py` and the dashboard. |
| `START_DATE` | `2004-01-01` | How far back to download; earlier data is warm-up for indicators. |
| `EVAL_START` | `2012-01-01` | The scored period starts here. Earlier data is warm-up only. |
| `INITIAL_CAPITAL` | `100000` | Starting equity. |
| `FEE_RATE` | `0.001` | 10 bps per unit of turnover. Try `0.003` to see how fragile a result is. |
| `ALLOW_SHORT` | `False` | Shorting is off by default; the live rule is long-only. |
| `SHORT_BORROW_RATE` | `0.02` | Annual borrow cost on shorts. |
| `CASH_RATE` | `0.0` | Annual yield on the uninvested part of the portfolio (cash). Leave at 0 for the original behaviour. When you set it, Sharpe is reported **in excess of it** so idle cash can't inflate it. Use a short-term rate appropriate for your currency; real rates change over time and this is one flat number. |
| `LIVE_TICKERS` | `["SPY", "QQQ", "EFA", "TLT", "GLD", "IEF", "EEM", "VNQ", "DBC"]` | The basket for `stockforge.py signals`, `track` and the dashboard's Today's signals and Paper tracking. Change it to instruments you can actually trade, and run `research.robustness` on them first. |
| `LIVE_VOL_TARGET` | `0.0` | No volatility scaling by default. An optional target can only scale exposure down; it has not been selected on a clean holdout. |
| `LIVE_FEE_RATE` | `0.001` | Cost per unit traded, used by the paper tracker. |
| `LIVE_BAND` | `0.05` | Rebalance band for the live signals (0 = off). With unscaled one-third vote steps, this default does not alter a signal; it remains available when scaling is enabled. |
| `LIVE_LOOKBACKS` | `(50, 100, 200)` | Restored fixed baseline; it has appeared in prior studies on the same dates and is not an untouched holdout. |
| `LIVE_DRAWDOWN_REDUCTION`, `LIVE_DRAWDOWN_REACTIVATION`, `LIVE_DRAWDOWN_REDUCED_EXPOSURE` | `-0.075`, `-0.0375`, `0.5` | After 60 tracked days, halve paper-signal targets at a 7.5% drawdown until recovery above 3.75%. |
| `ADX_TREND`, `ADX_RANGE`, `VOL_CAP` | `25`, `20`, `0.80` | Thresholds for descriptive regime labels and chart/report context; they do not gate trades. |
| `SAVE_FILES` | `False` | Write CSVs and the overview chart to `results/`. |
| `SHOW_CHARTS` | `True` | Open matplotlib charts from `main.py`. |
| `DETAIL_TICKERS` | `["SPY"]` | Which tickers get the detailed price-and-decisions chart. |

The full table is in the [README](../README.md#configuration). The dashboard overrides most of these from its sidebar for the current session, so you often don't need to edit the file.

---

## 4. Command-line tool (`main.py`)

```bash
python main.py
```

### What it does, in order

1. Prints your settings.
2. Creates the SQLite database `database/stockforge.db` if needed.
3. For each ticker: downloads prices, saves them to the database (existing days are overwritten, so re-running refreshes the data), runs the strategy over the scored period and prints diagnostics.
4. If `SHOW_CHARTS` is on: shows an overview chart and a detail chart for the tickers in `DETAIL_TICKERS`.
5. If `SAVE_FILES` is on: writes `results/<ticker>_trades.csv`, `results/<ticker>_daily.csv` and `results/overview.png`.

### Reading the output for each ticker

| Section | What it tells you |
|---|---|
| **Regime table** | Days spent in each market regime (`prev_regime` = the regime the previous day), how much of the time you were invested there (`in_market`), the strategy's return (`strategy`), what the stock did on those days (`stock`), and fees paid. Shows *where* the strategy makes or loses money. |
| **Return of each strategy before fees** | Contribution of each sub-strategy (`trend_breakout`, `mean_reversion`). |
| **Trade statistics** | Total `trades`, `completed_trades`, `open_trades`, `time_in_market`, `fees_drag`, `borrow_drag`, `win_rate`, `profit_factor`, `avg_win`, `avg_loss` and average completed holding period. Open trades are marked explicitly and excluded from win rate and profit factor. |
| **Results by side** | Long vs short trades: count, average, best and worst return per trade. |
| **Last 8 actions** | Recent BUY / SELL / SHORT / COVER decisions with price and regime. |
| **Year by year** | Strategy vs buy & hold per calendar year. |
| **Summary** | Gross and net total return, `annual_return`, `sharpe`, `max_drawdown`, buy-and-hold return/drawdown, cost totals and trade counts. |

**Quick judgement of the summary:** compare `max_drawdown` with `buy_hold_drawdown` and `sharpe`
with buy & hold's. A strategy that sits out a big rally will show a low `total_return` against
`buy_hold_return`; that's expected for risk-managed strategies, and what matters is what it
bought you in drawdown.

### Notes

- The first run downloads data for every ticker and takes a while. After that, the database caches it, but `main.py` always re-downloads and refreshes.
- Chart windows block the program: it ends only after you close them. Set `SHOW_CHARTS = False` to skip them. On WSL, chart windows need WSLg or an X server; otherwise use the dashboard instead.
- `main.py` uses `config.ALLOW_SHORT` with the Donchian breakout. To use another strategy, use the [dashboard](#5-web-dashboard) or the [library](#8-using-stockforge-as-a-python-library).

---

## 5. Web dashboard

```bash
python stockforge.py dashboard      # or: streamlit run dashboard.py
```

A browser tab opens (normally http://localhost:8501). To use another port: `streamlit run dashboard.py --server.port 8502`.

> The dashboard opens instantly. The backtest views stay empty until you press
> **Run backtest** in the sidebar, which downloads data and can take a minute for many tickers.

### Sidebar controls

| Control | Effect |
|---|---|
| **Tickers** | Pick from `config.TICKERS`. |
| **Extra tickers** | Comma-separated Yahoo symbols, e.g. `TCS.NS, NVDA, SPY`. |
| **Scored from** | Start of the scored period (earlier data is warm-up). |
| **Starting capital**, **Fee rate** | As in `config.py`. |
| **Spread**, **slippage** | Optional simulated execution-price costs in basis points for strategy and portfolio research; zero by default. Reports identify them as assumptions, not realized broker costs. |
| **Allow shorting**, **Short borrow rate** | Shorting applies to Donchian and RSI(2) strategies. Trend filters and momentum are long-only. |
| **Cash yield (annual)** | Yield on the part of the portfolio that isn't invested. Default from `config.CASH_RATE`. Affects the strategy only (buy & hold is fully invested) and the Sharpe shown is in excess of it. |
| **Strategy** | Either trend filter, *Donchian breakout (20/10)*, *RSI(2) mean reversion*, or *12-1 month momentum*. Donchian, RSI(2), and momentum are experimental baselines, not robustness-validated recommendations. |
| **Fill model** | *Next close* or *Next open*. Signals never execute on the close that produced them; next open also models the overnight gap separately from open-to-close movement. |
| **Regime thresholds** | ADX trend/range and the volatility cap used for descriptive chart and report labels; they do not gate strategy trades. |
| **Strategy parameters** | Breakout windows and mean-reversion settings for their respective strategies. |
| **Run backtest** | Runs everything with the current settings. |

> **Changing a control does nothing until you press "Run backtest".**

### Tabs

After a backtest the page shows three tabs: **Backtest Overview**, **Paper tracking** and **Scorecard**. Monitoring and all other research views are in the **Advanced Dashboard** section below them. Closing that section keeps its settings and results.

The sidebar controls drive the backtest views. Today's signals and Paper tracking use `config.py` and their own controls.

**Backtest Overview:** invested and cash shares (equal-weight averages of the separate per-ticker backtests), a table with every selected ticker including the Sharpe, Sortino and Calmar ratios (N/A where a value is undefined or the ticker had no data), rebased strategy equity curves and strategy vs buy & hold bars.

**Monitoring (Advanced Dashboard):** dated metric snapshots and alert-start events for each ticker across the scored period, plus persistent paper accounts.

The other views are in the Advanced Dashboard, except Paper tracking.

**Today's signals:** pick the basket (default `LIVE_TICKERS`, plus any extra tickers) and a volatility target, then press **Compute today's signals**. You get each asset's trend score and target weight, the invested/cash split and a bar chart. Tick *Append to the signal log* to record the run (needed for the next tab). The *Rebalance band* box holds last time's logged signal unless the new one moved by more than the band. The *Position sizing* section at the bottom turns the weights into amounts and whole-share trades for a portfolio value and optional holdings (one `TICKER,shares` per line); no orders are placed. Run it after the market closes; the page warns if the latest price is more than four days old.

**Paper tracking:** press **Update tracker** to simulate following your logged signals (weights decided at a close take effect at the next open, every change pays the fee) against equal-weight buy & hold of the same assets: total return, max drawdown, an equity chart with drawdowns, and the current target weights. It warns when there are too few days to judge.

**Portfolio research:** choose a basket, allocation method, trailing lookback, minimum history, rebalance frequency, scored-from date, fee, spread, slippage, cash yield and per-asset weight bounds. Momentum and custom risk budgets are available as allocation methods. Optional explicit group labels and exposure caps constrain target weights. The tab shows historical risk contributions, correlation, benchmark-relative statistics, tail risk, rolling volatility/VaR/expected-shortfall, portfolio/equal-weight/buy-and-hold performance, equity and drawdown, and rebalance history. It runs only when you press **Run portfolio research**.

**Predictive and risk research:** choose a ticker, target, horizon and chronological fold sizes to run Ridge or direction walk-forward research. The tab retains fold-level and aggregate metrics and displays profit-activated stop configuration. Predictions and protective controls are research outputs only and are not applied to live orders.

**Strategy research & optimisation:** create and run parameter experiments on the existing strategies. Choose a strategy, assets, search-space JSON, objectives JSON, algorithm (grid, random, bayesian or walk_forward), budget, seed and chronological split. The tab shows progress, selected parameters, separate validation and final-test metrics, all trials, a Pareto-front chart for two objectives, parameter/cost/slippage sensitivity, market-period and degradation tables, nested walk-forward folds and recent experiments. A JSON download exports the result. It creates research records only and places no orders.

**All metrics:** every summary metric for every backtested ticker, plus an overfitting and significance table with the Omega Ratio, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), Probability of Backtest Overfitting (PBO) and the Sharpe and alpha t-statistics.

**Ticker detail:** pick one ticker.
- Metric cards for the summary stats.
- A three-panel chart: candlesticks with buy/sell markers (green ▲ buy/cover, red ▼ sell/short) and optional regime shading (green trend, blue range, red crisis); equity vs buy & hold; drawdown.
- Strategy contribution, trade statistics, regime table and year by year.
- With the trend filter, the table of actions also contains `ADD` and `REDUCE` rows as the position scales up and down. Chart markers show only buys and sells.

**Trades & export:** trade log, by-side breakdown, full action log, and download buttons for `<ticker>_trades.csv` and `<ticker>_daily.csv`.

**Parameter sweep:** a heatmap of any two parameters.
1. Choose a ticker, an X parameter, a Y parameter and a metric (Sharpe, total return or max drawdown).
2. Set from / to / step for each axis. The page shows the grid size (limit: 150 cells).
3. Press **Run sweep**. Each cell is a full backtest, so large grids take time.
4. Look for a **broad region** of good cells, not a single bright one. A lone peak is usually luck.

### Things to know

- **Caching:** price downloads are cached for an hour, and results are cached per set of settings, so repeating a run is instant. Within the hour, "Run backtest" will not re-download prices. To force a refresh, use Streamlit's menu (⋮, top right) → *Clear cache*, or restart the app.
- **The sweep tab uses next-open fills** and varies Donchian/RSI parameters; it ignores the Strategy and Fill-model selectors.
- **Sweeping on the period you score is overfitting.** Move "Scored from" back, find a stable region, then check it on later data.
- A ticker that fails (typo, no data) shows an error or warning and is skipped; the others still run.

---

### Built-in help

Most controls, metrics, tables and charts have a small circled **?** next to them. Click (or tap) it to see
what the item does, why you would use it or how to read it, and anything worth knowing. Click it again, click
elsewhere, or press Escape to close it. The icons can be reached with the keyboard (Tab, then Enter).

The text lives in `visualisation/help_text.py` and is shown by the helpers in `visualisation/help_ui.py`.
To document a new control, add an entry to `HELP` and wrap the control with `field(...)`, `inline(...)`,
`heading(...)`, `note(...)` or `metric(...)`. `tests/test_help_text.py` checks that every topic used has text,
that no entry is unused, and that input widgets are not left without help. The icons need Streamlit 1.55 or newer.

## 6. Research scripts

Run these from the repository root.

| Script | Command | Needs | Purpose |
|---|---|---|---|
| **Robustness study** | `python -m research.robustness [TICKERS...]` | Internet | The main one. ~20 years across many assets with honest fills, cost stress and luck tests. |
| **Band study** | `python stockforge.py bandstudy [TICKERS...] [--cash-rate R]` | Internet | Runs the live rule (50/100/200 vote, 10% vol target) with rebalance bands from 0 to 0.30 at 10 and 30 bps, to see how much trading a band removes and what it costs. |
| **Strategy scorecard** | `python stockforge.py scorecard [--strategy NAME] [--ticker TICKER] [--cash-rate R]` | Internet (first run) | Grades a strategy on the default nine ETFs plus optional additional tickers with six pass or fail checks. |
| **RSI/Donchian tuning** | `python stockforge.py tune-strategies [--ticker TICKER]` | Internet (first run) | Selects parameters before the chronological test period and retains candidates only when scorecard Sharpe improves without worse luck or positive-year consistency. |
| **Portfolio research** | `python stockforge.py portfolio [TICKERS...] [--method M] [--lookback N] [--rebalance F] [--start DATE]` | Internet (first run) | Rolling allocation backtest with costs, cash, historical risk metrics, equal-weight and buy-and-hold benchmarks. |
| **Per-ticker strategy selection** | `python stockforge.py select [TICKERS...] [--train-years N] [--rolling]` | Internet | Selects independently for each ticker each year, ranking strategies by prior Sharpe only when prior max drawdown is no worse than buy-and-hold. Reports stitched out-of-sample results beside every fixed strategy and buy-and-hold. |
| **Walk-forward test** | `python -m research.walk_forward [TICKERS...] [--cash-rate R] [--train-years N] [--rolling]` | Internet | Re-chooses the moving-average window every year using only earlier data, then scores it on the following year, next to fixed windows and buy & hold. |
| **Lookback sensitivity** | `python -m research.lookback_sensitivity [TICKERS...] [--cash-rate R]` | Internet | Sweeps the moving-average window of the "close above the N-day average" filter (50 to 300 days) to see whether 200 is a lucky choice. |
| Compare variants | `python -m research.compare_variants` | Database (run `main.py` first) | Donchian, mean-reversion and combined signals against buy & hold; no regime gating. |
| Tune/check sweep | `python -m research.frequency_sweep` | Database | Parameter variants scored on a tune period (2019-06 → 2022) and a check period (2023 →). |
| Long vs short | `python -m research.long_vs_short` | Internet | The `main.py` flow, for comparing long-only against long+short by toggling `ALLOW_SHORT`. |

### Robustness study

```bash
python -m research.robustness                  # default universe, takes a few minutes
python -m research.robustness SPY QQQ GLD TLT  # your own tickers
python -m research.robustness --cash-rate 0.03  # strategies earn 3%/yr on uninvested cash
```

It downloads data from 2004, evaluates five variants (original long-only, original long+short,
"close above the 200-day average", the trend filter, and the trend filter with a 10% vol target)
under three settings (next-close fill at 10 bps, next-open at 10 bps, next-open at 30 bps), over two
periods (2006–2014 and 2015–now). Nothing is tuned. It prints five tables:

| Table | How to read it |
|---|---|
| **Average across tickers** | Compare each row's `annual`, `sharpe`, `max_dd` with the `bh_*` columns (buy & hold). `exposure` is the average fraction invested; `turnover/yr` times the fee is the annual cost drag. Compare next-close and next-open assumptions; a result that is sensitive to fill timing needs further investigation. |
| **How often does it beat buy & hold on Sharpe** | `sum` of `count` tickers. Zero means it never wins on a per-ticker basis. |
| **Diversified portfolios** | Equal-weight portfolios of the asset-class ETFs and of all tickers: strategy vs buy & hold. This is the table that matters for the trend filter. |
| **Is the Sharpe gap real or noise** | `diff_vs_bh` with a 95% interval. If the interval includes 0, the difference from buy & hold isn't provable either way. |
| **Luck tests per variant** | `ci_excludes_0`: tickers whose Sharpe interval is entirely above 0. `timing_p<0.10`: tickers where real timing beat random timing on Sharpe. `drawdown_p<0.10`: tickers where the strategy's drawdown reduction beat random timing; `median_max_dd` vs `median_random_dd` shows the size of it. With ~14 tickers, one or two "wins" by chance are expected. |

**Good signs:** results hold in both periods, survive 30 bps, beat random timing, and the
diversified portfolio improves risk-adjusted return or drawdown.
**Bad signs:** it only works with one fill assumption, in one period, or on one or two tickers.

The per-ticker selection report uses an expanding (or optional rolling) training history, chooses
one registered strategy per ticker annually, and scores the next year out of sample. The drawdown
guardrail compares each candidate's training-period drawdown with that ticker's buy-and-hold
drawdown; buy-and-hold is always an eligible fallback. The guardrail is not a promise about future
risk, and trying many strategies still creates multiple-testing risk. This report compares existing
rules; it does not claim that adding indicators improves them.

For the full evaluation protocol see [METHODOLOGY.md](METHODOLOGY.md).

### Portfolio construction and risk

```bash
python stockforge.py portfolio
python stockforge.py portfolio SPY QQQ EFA TLT GLD --method minimum_variance \
  --lookback 126 --min-observations 60 --rebalance monthly --start 2023-01-01 \
  --fee-rate 0.001 --cash-rate 0.03 --max-weight 0.40 --cash-reserve 0.10 \
  --asset-group SPY=Equities --asset-group QQQ=Equities \
  --asset-group EFA=Equities --asset-group TLT=Rates --asset-group GLD=RealAssets \
  --group-limit Equities=0.60 --group-limit Rates=0.30 \
  --output results/portfolio.csv

python stockforge.py portfolio SPY QQQ IEF --method risk_budget \
  --risk-budget SPY=0.50 --risk-budget QQQ=0.30 --risk-budget IEF=0.20 \
  --benchmark-alignment strict
```

The default asset basket is `LIVE_TICKERS`. Available methods are `equal_weight`,
`inverse_volatility`, `minimum_variance`, `maximum_sharpe`, `risk_parity`,
`momentum`, and `risk_budget`. Custom risk shares are normalized and every selected
asset must be specified. Group limits use explicit repeatable ticker/group and group/weight
assignments; StockForge does not infer sector or asset-class labels. If maximum
group exposures do not fill the target budget, the difference remains cash.
Caps apply to target weights at rebalance; realized exposures can drift between
rebalances. `--benchmark-alignment strict` is the default and rejects missing
benchmark dates. `--benchmark-alignment intersection` compares only common
return dates and reports coverage and exclusions. The allocation functions are reusable:

```python
from portfolio.allocation import allocate_weights
from portfolio.backtest import backtest_portfolio
from research.portfolio import prices_to_returns

returns = prices_to_returns({"SPY": spy_prices, "TLT": tlt_prices})
weights = allocate_weights(returns.iloc[-126:], "inverse_volatility")
momentum_weights = allocate_weights(
    returns.iloc[-126:], "momentum",
    asset_groups={"SPY": "Equities", "TLT": "Rates"},
    group_limits={"Equities": 0.60},
)
risk_budget_weights = allocate_weights(
    returns.iloc[-126:], "risk_budget",
    risk_budgets={"SPY": 0.6, "TLT": 0.4},
)
result = backtest_portfolio(
    returns, method="minimum_variance", lookback=126, min_observations=60,
    rebalance="monthly", fee_rate=0.001, cash_rate=0.03, start="2023-01-01",
)
result["metrics"]                 # portfolio, equal_weight and buy_hold summaries
result["weights"]                 # daily portfolio weights, including cash
result["risk_contributions"]      # latest covariance-based asset contributions
result["risk"]                    # drawdown duration, tail and benchmark-relative diagnostics
result["rolling_risk"]             # trailing volatility, historical VaR and expected shortfall
result["daily"]                   # returns, equity and drawdown for all benchmarks
```

Estimates use only the trailing, complete return observations strictly before the period
they are applied to. The scored period therefore needs enough earlier data for
`--min-observations`; `--lookback` controls the maximum estimation window. Weight bounds
are long-only and enforced, and the residual is cash if maximum bounds cannot invest the
full portfolio. `--cash-reserve` can explicitly reserve a minimum cash fraction.
Infeasible bounds, insufficient data and optimizer failures are errors.
The benchmark uses equal-weight rebalancing at the selected frequency; buy & hold begins
equal-weighted and does not rebalance. Fees apply to the sum of absolute risky-asset
weight changes (per unit of traded notional); cash earns the configured flat annual rate.
The reserve can be 100% when minimum-weight constraints permit it, in which case every
method explicitly holds all cash and risk-contribution percentages are undefined because
risky-asset portfolio volatility is zero.

The source is dividend/split-adjusted daily close data. Portfolio weights are computed
with prior observations and applied to the following indexed close-to-close return; this
return-only model cannot distinguish overnight from intraday fills. Price series are
aligned to the union of observation dates; a prior close is used as a stale mark when an
asset's market has no observation on a date, while gaps longer than 10 calendar days are
rejected, including stale trailing prices. For direct return inputs, dates missing any asset return are omitted from the
common scored window. Volatility, drawdown, Sharpe, Sortino, Calmar, correlations and risk
contributions are historical estimates, not predictions. Rolling risk uses only trailing observations.
Historical VaR uses the empirical inverted-CDF loss quantile and expected shortfall fractionally
weights the finite-sample boundary. A separate normal-parametric estimate assumes iid normal returns
and can understate tail risk. Benchmark beta and tracking error require aligned observed benchmark
returns. The maximum-Sharpe estimate uses the trailing arithmetic
mean above the flat cash rate and refuses to optimize when no asset has positive estimated
excess return. No method is an investment recommendation or guarantee.

### Strategy research and optimisation (`python stockforge.py optimise`)

`optimisation/` creates reproducible experiments over the existing strategies and backtest engine.

```bash
python stockforge.py optimise create --experiment-id my-exp --assets SPY \
  --strategy sma_crossover --space '{"short_window":[10,20],"long_window":[50,100]}'

python stockforge.py optimise run --experiment-id my-run --assets SPY \
  --strategy sma_crossover \
  --space '{"short_window":[10,20],"long_window":[50,100],"adx_min":[null,20.0],"min_gap_atr":[0,0.5],"use_rsi":[false],"use_macd":[false],"use_volume":[false]}' \
  --constraints '[{"type":"less_than","left":"short_window","right":"long_window"}]' \
  --objectives '[{"metric":"sharpe","direction":"max","weight":1.0},{"metric":"max_drawdown","direction":"max","weight":1.0}]' \
  --algorithm bayesian --budget 8 --seed 42 --test-start 2023-01-01

python stockforge.py optimise status my-run
python stockforge.py optimise show my-run
python stockforge.py optimise list
python stockforge.py optimise compare my-run other-run --metric sharpe --source test_metrics
python stockforge.py optimise export my-run --format markdown --output results/my-run.md
python stockforge.py optimise reproduce my-run
```

Key options:

- **Search space:** `{"param": [values]}` for choices, or `{"param": {"low": 5, "high": 50, "step": 5, "kind": "int"}}` for ranges. Strategies are the names in `strategies/registry.py`. Parameter names match each strategy's `signal()` function.
- **Algorithms:** `grid` (all valid combinations must fit the budget), `random` (seeded sample), `bayesian` (small Gaussian-process expected-improvement surrogate using numpy/scipy) and `walk_forward` (nested outer folds inside the research period; candidate search is grid if it fits the budget, otherwise seeded random).
- **Chronology:** the final test period is set by `--test-start` or `--test-fraction` (default 0.2). Validation folds are set by `--folds`, `--validation-size` and `--embargo`; `--rolling --train-size` switches from expanding history. The final test period is never used to select parameters.
- **Objectives:** any of `sharpe`, `sortino`, `calmar`, `total_return`, `annual_return`, `max_drawdown`, `volatility`, `turnover`, `transaction_cost`, `exposure`, `concentration`, `robustness`. Add `minimum`/`maximum` for hard feasibility bounds. Weights form an explicit weighted sum of direction-signed raw metrics; Pareto fronts are computed separately.
- **Offline input:** `--csv file.csv --asset NAME` reads a dated OHLCV file. Without `--csv`, prices come from the existing SQLite cache or `yfinance` through `data.fetch` and are cached with `save_prices`.
- **Database:** `--db path` selects another SQLite file (default `config.DB_PATH`). Tables `research_experiments` and `research_trials` store metadata, metrics, folds, errors and trial status.

`compare` refuses experiments with a different dataset fingerprint, asset set or final test period unless `--allow-mismatched` is given; mismatches are then printed. Validation and final-test metrics are always shown in separate columns or sections. `reproduce` reruns the stored configuration and compares selected parameters and metrics. Failed trials and failed experiments are recorded, not hidden.

### Forecasting and model tracking (`python stockforge.py forecast`)

`research/forecasting.py`, `research/forecasting_models.py`, `research/forecasting_evaluation.py` and `research/forecast_store.py` provide transparent forecasts, chronological comparisons and a prediction tracker. Forecasts are research outputs; no orders are created.

```bash
# Train/validate on cached data (or add --csv prices.csv --asset SYN for offline input)
python stockforge.py forecast generate SPY --model random_forest --target return --horizon 5 --train 252 --test 63
python stockforge.py forecast generate SPY --model logistic --target direction --horizon 5
python stockforge.py forecast generate SPY --model linear --target price --horizon 20
python stockforge.py forecast generate SPY --model ridge --target volatility --horizon 20

# Compare models and a validation-weighted ensemble on identical purged folds
python stockforge.py forecast compare SPY --target return --models ridge,linear,random_forest,gradient_boosting --horizon 5
python stockforge.py forecast compare SPY --target direction --horizon 5

# Compare all applicable models across horizons, with simple baselines and a final holdout
python stockforge.py forecast study --market India --asset RELIANCE.NS --csv prices.csv \
  --horizons 1,5,10,20 --targets return,direction --report reports/forecast.json

# Inspect recorded predictions and score matured ones
python stockforge.py forecast history --asset SPY
python stockforge.py forecast evaluate --asset SPY --csv prices_with_newer_bars.csv
```

Key options:

- **Comprehensive study:** `forecast study` is offline-only and requires explicit CSV OHLCV data. Choose `--market India` or `--market "United States"`, `--asset`, `--horizons`, `--targets`, and optionally `--models`. Existing mean, median and validation-weighted ensembles are included by default; `--no-ensembles` skips them. Reports include provenance, feature/model configuration, fold boundaries and counts, final-test baselines, all relevant metrics, uncertainty, limitations and a deterministic evaluation ID. `--universe-json file.json` applies the provided point-in-time membership intervals to that asset; it never substitutes a current index list. Full methodology and limitations are in [FORECASTING_EVALUATION.md](FORECASTING_EVALUATION.md).
- **Offline examples:** run `python -m research.forecasting_evaluation_examples` to regenerate the checked-in India and US synthetic evaluation reports. They are schema/workflow examples, not market evidence.
- **Models:** `ridge`, `linear`, `logistic` (direction only), `random_forest`, `gradient_boosting`. Classification models for `direction` are `logistic`, `random_forest`, `gradient_boosting`; the other targets use regression models.
- **Targets:** `return` (forward simple return), `direction` (up/down label), `price` (future close), `volatility` (forward return dispersion). The output states the conversion formula: for a return forecast `predicted_price = last_close * (1 + predicted_return)`; for a price forecast `predicted_return = predicted_price / last_close - 1`.
- **Horizons:** any positive integer trading-day horizon; 1, 5, 10 and 20 are the comprehensive study defaults. The walk-forward embargo always matches the horizon.
- **Study features:** lagged returns, moving-average distances, RSI, MACD, ATR, ADX, historical volatility, volume indicators and causal asset-local regime proxies. `FeatureConfig(include_technical_indicators=False)` disables the technical indicator subset.
- **Chronology:** the embargo purges immature labels between training and test rows; preprocessing is fit per training fold. `information_cutoff` is the last row used to build features. Model weights for `weighted_mean` ensembles use an inner validation window inside each training fold only; test rows never set weights.
- **Uncertainty:** direction forecasts report calibration curves, Brier score, log loss, expected calibration error and Platt calibration fitted on validation predictions only. Regression forecasts report empirical prediction intervals from validation residuals and the last-close price bounds.
- **Tracker:** `--db path` selects the SQLite file (default `config.DB_PATH`), table `forecast_predictions`. `history` prints pending/evaluated predictions; `evaluate` computes outcomes from bars strictly after each prediction cutoff and leaves immature predictions pending. `evaluate --json` includes both the newly evaluated counts and the evaluation summary. The tracker is not a trading account.

`compare` ranks models on identical chronological folds by RMSE (regression) or Brier score (direction). `WalkForwardConfig` tests verify fold chronology, embargo purging and that altering final-test labels does not change ensemble weights. Historical metrics are not guarantees.

### Market, portfolio and model intelligence (`python stockforge.py intelligence`)

```bash
python stockforge.py intelligence regimes SPY --last 10
python stockforge.py intelligence volatility SPY --window 20
python stockforge.py intelligence correlation --assets SPY,QQQ,TLT --window 60 --benchmark SPY
python stockforge.py intelligence summary SPY --benchmark QQQ --include-forecasts
python stockforge.py intelligence stress --assets SPY,QQQ,TLT --weights SPY=0.5,QQQ=0.3,TLT=0.2 --historical-window 20
python stockforge.py intelligence scenario --weights '{"SPY": 0.6, "TLT": 0.4}' --shocks '{"SPY": -0.15, "TLT": 0.05}'
python stockforge.py intelligence risk --assets SPY,QQQ,TLT --weights '{"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}'
python stockforge.py intelligence rebalance --current '{"SPY": 0.6, "TLT": 0.4}' --target '{"SPY": 0.5, "TLT": 0.5}' --fee 0.001 --max-weight 0.6
python stockforge.py intelligence monitor --asset SPY --window 20 --json
python stockforge.py intelligence report SPY --benchmark QQQ --models ridge,linear --model linear --output results/research.json
```

- **Inputs:** single-asset commands accept `--csv prices.csv --asset NAME`; multi-asset commands read the existing SQLite cache (`prices` table) or allow `--csv` for a single asset only. Use `--db path` to point forecast monitoring/reporting at another forecast database.
- **Regimes and volatility:** regime labels use existing ADX and volatility-percentile rules (`TREND`, `RANGE`, `CRISIS`, `NEUTRAL`, `WARMUP`) plus trend direction, volatility regime (`high`/`normal`/`low`) and transition flags. Volatility output includes annualized realized/rolling volatility, clustering autocorrelations and an EWMA estimate. These describe history; they do not forecast transitions.
- **Cross-asset:** returns are aligned on common complete dates before correlations, rolling correlations, beta and relative performance. Missing observations reduce the common sample rather than being filled silently.
- **Stress and scenarios:** `stress` runs broad/severe market declines, simultaneous historical worst asset moves, volatility doubling, correlation spike and largest-holding shock by default; supply custom JSON definitions with `--scenarios` and `--portfolio-value`. Scenario shocks are fractional price changes per asset; unallocated capital is cash at 0% scenario return. Results use documented assumptions and are not predictions.
- **Risk decomposition:** `risk` reports annualized volatility, concentration HHI/effective assets, cash weight, and per-asset weight, volatility, marginal contribution, component contribution (sum of components equals portfolio volatility), component percentage, correlation with portfolio, standalone volatility contribution and correlation adjustment. Contributions are Euler allocations of sample covariance.
- **Rebalancing:** `rebalance` is a research suggestion only (`executed: false`). It caps target weights at `--max-weight` by redistributing excess to under-cap assets (unallocated remainder stays cash), skips trades below `--min-trade`, and reports turnover, estimated cost (`turnover * fee_rate * portfolio_value`), concentration and optional risk comparison when `--assets` are supplied. It never places orders.
- **Monitoring:** `monitor` reads evaluated forecasts from the tracker and reports rolling MAE/RMSE/bias or Brier/log-loss/accuracy, a Welch one-sided degradation test that requires both p < alpha and a relative error increase above `--relative-increase`, calibration degradation for classification, prediction-distribution PSI/KS shift and optional feature drift (`--include-feature-drift`). Alerts require statistical and material evidence to avoid noisy triggers.
- **Reports:** `report` assembles market condition, forecast evaluation, prediction-versus-actual rows, optional model comparison and feature importance, optional risk/stress sections and data-quality warnings into JSON or Markdown (`--output`, `--format`). Feature importance uses a chronological 60/15/25 split and never evaluates on the final 25%. Every report lists limitations and a disclaimer.

These commands provide analytical output only. They do not connect to brokers, place orders, or automatically promote strategies or forecasts into paper trading.

### Lookback sensitivity

```bash
python -m research.lookback_sensitivity                      # asset-class ETFs
python -m research.lookback_sensitivity SPY QQQ ^NSEI --cash-rate 0.03
```

Runs the plain trend filter for windows of 50, 75, 100, 125, 150, 175, 200, 250 and 300 days (next-open fills, 10 bps costs, the same two periods as the robustness study) and prints per-ticker averages and an equal-weight portfolio for each window, with buy & hold alongside. **Look for a plateau:** neighbouring windows (say 150, 175, 200, 250) should give similar `sharpe` and `max_dd`. If only 200 looks good and its neighbours don't, treat it as luck. Short windows trade much more (`turnover/yr`), so costs hurt them most.

### Walk-forward test

```bash
python -m research.walk_forward                              # asset-class ETFs
python -m research.walk_forward SPY QQQ ^NSEI --cash-rate 0.03
python -m research.walk_forward --train-years 10 --rolling --step-years 2
```

The earlier studies are in-sample: they use the same history to choose and to judge. This test removes that. Every year it picks the best moving-average window (50 to 300 days, ranked by Sharpe in excess of cash) using **only the data before that year**, applies it to the year itself, and stitches those out-of-sample years together. It prints the window chosen each year, then walk-forward, fixed 100/150/200/250-day windows and buy & hold over exactly the same dates, and a paired bootstrap of the Sharpe difference (walk-forward minus fixed 200-day, and minus buy & hold).

How to read it: if walk-forward is not clearly better than the fixed 200-day window, re-tuning adds nothing and the benefit comes from the trend filter itself. If it is worse, tuning to the past is chasing noise. Look at `max_dd` against buy & hold too: that is the part the earlier studies found to be real. `--rolling` uses a fixed-length training window instead of an expanding one. It needs at least `--train-years` (default 8) of history before the first test year.

`--rule vote` re-chooses among 12 trend-vote rules each year (four lookback sets, 30/60/120, 50/100/200, 100/150/200 and 50/100/150/200/250, each with no, a 10% or a 15% volatility target). Its comparison with the 50/100/200 + 10% rule is historical and used data through 2026; it is not an untouched holdout. Current signal defaults are the unscaled 50/100/200 baseline.

### Band study

```bash
python stockforge.py bandstudy                       # asset-class ETFs
python stockforge.py bandstudy SPY QQQ ^NSEI --cash-rate 0.03
```

With a volatility target the live signal drifts a little every day, so "rebalance daily" (band 0, as in every earlier backtest) means tiny trades daily, which nobody does. A band holds the position until the target has moved by more than the band. The study runs bands of 0, 0.05, 0.10, 0.20 and 0.30 at 10 and 30 bps costs (next-open fills, the same two periods as the robustness study) and prints, per band, the equal-weight portfolio's annual return, Sharpe in excess of cash, max drawdown, exposure, turnover per year and **trade days per year**, next to buy & hold.

How to read it: pick the smallest band after which turnover and trade days stop falling meaningfully, and confirm Sharpe and max drawdown have not got worse, especially at 30 bps. Then set `LIVE_BAND` in `config.py`. A bigger band always trades less but reacts later.

### Strategy scorecard

```bash
python stockforge.py scorecard                                           # live_rule on the nine default ETFs
python stockforge.py scorecard --strategy live_rule --universe etf_assets --cash-rate 0.03
python stockforge.py scorecard --strategy buy_and_hold --ticker IWM       # append IWM to the ETF basket
```

Grades one registered strategy (`strategies/registry.py`) on the fixed nine-ETF basket (SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ, DBC), optionally appending repeated `--ticker` symbols: equal weight, next-open fills, the fee from `config.py`, from `--start` (default `EVAL_START`). Six checks: Sharpe at least 1.0; the low end of a 95% bootstrap range above 0; at least 100 trades; a random-timing p-value below 0.15 during development (0.05 is the final goal); at least two thirds of years positive; Sharpe still above 0 with costs doubled. `live_rule` is the rule `signals` uses, taken from `config.py`. With `--cash-rate`, every Sharpe is in excess of cash. The dashboard's *Scorecard* tab always uses the nine ETFs and appends symbols from the sidebar's Extra tickers field.

Read it with care:
- The fixed nine-ETF basket covers diversified asset classes; optional extra tickers are appended without replacing that base.
- It grades an **absolute edge**. A trend filter's value is mostly smaller drawdowns, which appear as "worst fall" in the information lines but are not graded, so a trend filter can fail checks and still do what it is for. Judge it with `research.robustness` and the walk-forward test.
- The thresholds are heuristics, not statistics. **Passing means worth paper trading, not will make money.**

---

## 7. Daily signals

Generates target weights for the next trading session for a trend-following basket. It places
no orders and connects to no broker.

```bash
python stockforge.py signals                         # basket and vol target from config.py
python stockforge.py signals SPY QQQ GLD TLT         # your own tickers
python stockforge.py signals --vol-target 0          # no volatility targeting
python stockforge.py signals --no-log                # look without appending to the log
```

(`python -m live.signals_today ...` is equivalent.) The defaults come from `LIVE_TICKERS` (SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ, DBC), `LIVE_LOOKBACKS` (50/100/200), and `LIVE_VOL_TARGET` (0.0, disabled) in `config.py`.

Run it **once a day after the market closes**. Each run:

- prints a table: `close`, `sma200_gap` (negative = below the 200-day average), `signal` (0–1 trend score), `weight` (portfolio share: `signal / number of assets`, halved by the drawdown guard when active);
- shows paper-equity drawdown and guard status; the guard stays inactive until 60 trading days are logged;
- prints `Invested` and `Cash` percentages (cash is the remainder; a mostly-cash result is normal when assets are in downtrends);
- appends to `results/signals_log.csv` and flags `changed` weights against the previous run (a move of more than 1 percentage point; change it with `--min-change`).

Check the `last_date` column. If it isn't the latest trading day, the data provider hasn't
published it yet. Full routine, tracking and caveats: [PAPER_TRADING.md](PAPER_TRADING.md).

### Paper tracker

```bash
python stockforge.py track                  # reads results/signals_log.csv
python stockforge.py track --cash-rate 0.03 # give uninvested cash a yield
```

Simulates following your logged signals and compares the result with an equal-weight, daily-rebalanced buy & hold of the same assets over the same days. Timing is realistic: the weights decided from the close on a logged `last_date` take effect at the **next** session's open (the old weights earn the overnight move, the new ones open-to-close) and every change pays the fee (`LIVE_FEE_RATE`, or `--fee-rate`). Days you didn't run `signals` keep the previous weights. It prints total return, annualised return (only after 60 trading days), max drawdown, average exposure and turnover, and says plainly when there are too few days to judge. The same view is in the dashboard's *Paper tracking* tab.

### Rebalance plan

```bash
python stockforge.py rebalance --capital 1000000                         # first purchase for a portfolio of 1,000,000
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv # trades from what you hold now
python stockforge.py rebalance --holdings holdings.csv --cash 50000      # capital = holdings value + cash
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv --output rebalance.csv
```

Reads the latest targets and last closes from `results/signals_log.csv` (no network). `holdings.csv` has one `TICKER,shares` per line (a header line is fine). The plan uses whole shares, skips trades smaller than `--min-trade` of your capital (default 0.005, i.e. 0.5%), shows the cash left over and estimates the cost at `LIVE_FEE_RATE`. It warns about prices older than four days and about holdings that are not in the basket. Prices are the last logged close, so real fills will differ, and one currency is assumed for every ticker. It places no orders; the same calculator is in the dashboard's *Today's signals* tab.

### The rebalance band

Set `LIVE_BAND` in `config.py` (or pass `--band` to `signals`) to hold the last *logged* signal until the new one moves by more than the band. A full exit always goes through, and the logged value is the held one, so the tracker follows what you were actually told to hold. The default is 0.05: on real data `bandstudy` showed it cuts trade days per ticker by about 80% with no measurable cost (see [METHODOLOGY.md](METHODOLOGY.md)). Set it to 0 to turn the band off.

---

## 8. Using StockForge as a Python library

Everything the CLI and dashboard do is available as plain functions. Run these from the
repository root, or with the repo on your `PYTHONPATH`.

### Portfolio API

`portfolio.allocation.allocate_weights()` provides the seven allocation methods and explicit
asset-group caps;
`portfolio.backtest.backtest_portfolio()` adds the lagged historical simulation and
benchmarks; `portfolio.risk.analyze_portfolio()` computes historical portfolio analytics,
including aligned benchmark-relative statistics. `rolling_risk_metrics()` provides trailing
volatility and empirical VaR/expected shortfall; `parametric_tail_risk()` is a separate iid-normal
estimate.
The `research.portfolio.prices_to_returns()` helper converts ticker-keyed adjusted-price
frames into aligned returns. These APIs do not download data; the CLI and dashboard use
StockForge's existing Yahoo Finance and SQLite data flow.

### Get prices

```python
from data.fetch import download_prices

prices = download_prices("SPY", "2005-01-01")        # open, high, low, close, volume
```

The result is a DataFrame indexed by date with lowercase columns, dividend- and split-adjusted.
To use the local cache instead: `from database.db import create_tables, save_prices, load_prices`.

### Run the full pipeline

```python
from backtesting.pipeline import run_pipeline

out = run_pipeline(
    prices, eval_start="2007-01-01", capital=100_000, fee=0.001,
    borrow=0.02, allow_short=False, fill="next_open",
)
out["summary"]      # total_return, annual_return, sharpe, max_drawdown, buy_hold_return, buy_hold_drawdown
out["result"]       # the full daily DataFrame (below)
out["trades"]       # entry, exit, side, days, return, regime_at_entry, strategy_at_entry
out["actions"]      # date, action, from, to, price, regime
out["stats"]        # trades, time_in_market, fees_drag, borrow_drag, win_rate, avg_win, avg_loss, avg_days_held
out["regimes"]      # per-regime table
out["contrib"]      # return of each strategy before fees
out["yearly"]       # strategy vs buy & hold by year
```

The `out["result"]` DataFrame has these columns: `open high low close volume`, `adx vol_rank regime`,
`sig_<name> on_<name>` per strategy, `signal`, `return` (the asset's daily return),
`position` (held today), `trade` (position change), `borrow`, `strategy_return`, `equity` and `buy_hold`.

**Choosing a strategy:**

```python
from strategies import trend_filter

# trend filter (long-only, 50/100/200-day vote)
run_pipeline(prices, "2007-01-01", 100_000, 0.001, fill="next_open", strategies=[trend_filter])

# trend filter + 10% volatility target
run_pipeline(prices, "2007-01-01", 100_000, 0.001, fill="next_open", strategies=[trend_filter],
             strategy_params={"trend_filter": {"target_vol": 0.10}})
```

With no `strategies` argument you get the original pair (`trend_breakout` + `mean_reversion`).
Per-strategy parameters go in `strategy_params={"<NAME>": {...}}`.

**Cash yield and Sharpe:** pass `cash_rate=0.03` (annual) to `run_pipeline` or `run_backtest` to credit the uninvested part of the portfolio. `summary()` and the luck tests then measure Sharpe in excess of that rate. For your own calculations: `sharpe_ratio(returns, rf=0.03)` from `portfolio.metrics`.

### Backtest your own signal directly

All the engine needs is a DataFrame with `close` and `signal` columns (and `open` for `fill="next_open"`):

```python
from backtesting.engine import run_backtest
from portfolio.metrics import summary

df = prices.copy()
df["signal"] = (df["close"] > df["close"].rolling(200).mean()).astype(float)   # 1 = long, 0 = cash
res = run_backtest(df.loc["2007-01-01":], 100_000, 0.001, fill="next_open")
print(summary(res))
```

Compute the signal on the **full** history and slice afterwards (as above), so the indicator is warmed up at the start of the scored period. The engine applies `signal.shift(1)` itself, so don't lag the signal manually.

For explicit execution costs, pass an `ExecutionCostModel` and set the legacy `fee_rate`
to zero. Spread, slippage and impact are reflected in the fill price; commission, fixed
and minimum fees are accounted separately and each cost is applied once:

```python
from backtesting.execution import ExecutionCostModel, LiquidityConstraints

res = run_backtest(
    df,
    initial_capital=100_000,
    fee_rate=0.0,
    fill="next_open",
    execution_cost=ExecutionCostModel(commission_percent=0.001, spread_bps=5),
    liquidity=LiquidityConstraints(max_participation=0.1),
)
```

### Point-in-time data, report migration and historical validation

The CLI has a separate workflow for explicit user-supplied research data:

```bash
python stockforge.py research-data universe \
  --csv membership.csv --name "Example universe" \
  --source "licensed archive" --verification-status verified \
  --coverage-start 2010-01-01 --coverage-end 2024-01-01 --asof 2016-05-02

python stockforge.py research-data benchmark --manifest benchmark.manifest.json \
  --market "United States" --currency USD --require-verified

python stockforge.py research-data report migrate legacy_report.json \
  --output migrated_report.json
```

`research-data historical --config study.json` runs predeclared transaction-cost
and slippage scenarios across chronological validation folds, then runs the
named holdout scenario once. The command accepts price/target CSVs and optional
benchmark and universe manifests; it makes no provider calls. See the dedicated
[historical validation guide](HISTORICAL_VALIDATION.md) for the configuration
shape and holdout restrictions. No supplied dataset is independently certified
by StockForge.

Nonzero `fee_rate` combined with `execution_cost` raises `ValueError` to avoid ambiguous
legacy-fee behavior. Execution audit records report requested and filled quantities,
requested and executed notionals, remaining quantity, and total simulated execution cost.

### Write your own strategy

Create `strategies/my_strategy.py`:

```python
NAME = "my_strategy"
REGIMES = ["TREND", "RANGE", "NEUTRAL"]       # regimes in which it may trade; add "CRISIS"/"WARMUP" to allow those

def signal(df, window=50, allow_short=False):
    # df already has adx, vol_rank and regime columns; return a Series aligned to df.index
    return (df["close"] > df["close"].rolling(window).mean()).astype(float)
```

Use it:

```python
from strategies import my_strategy
out = run_pipeline(prices, "2007-01-01", 100_000, 0.001, fill="next_open",
                   strategies=[my_strategy], strategy_params={"my_strategy": {"window": 100}})
```

Rules: use only past data (no `shift(-1)`, no whole-series statistics); return positions in `[-1, 1]`;
accept `allow_short`. To make it selectable by default, add it to `ALL_STRATEGIES` in `strategies/selector.py`. Then add a unit test in `tests/`.

### Parameter sweep

```python
from backtesting.pipeline import sweep_grid, SWEEP_PARAMS, SWEEP_METRICS

print(list(SWEEP_PARAMS))    # sweepable parameter names
print(list(SWEEP_METRICS))   # Sharpe, Total return, Max drawdown

grid = sweep_grid(
    prices, "2007-01-01", 100_000, 0.001, 0.0, False,
    "Breakout entry window", [10, 20, 40, 60],
    "Mean-reversion RSI entry", [5, 10, 15],
    metric="Sharpe",
)
print(grid)    # rows = Y values, columns = X values
```

`sweep_grid` varies Donchian and mean-reversion parameters; it no longer sweeps regime-label thresholds.

### Luck tests

```python
from portfolio.robustness import sharpe_ci, random_timing_test, sharpe_diff_ci

res = out["result"]
sharpe_ci(res["strategy_return"])                       # (low, high) 95% interval
random_timing_test(res, fee_rate=0.001)                 # Sharpe: actual_sharpe, median_random_sharpe, p_value;
                                                        # drawdown: actual_max_dd, median_random_max_dd, p_drawdown
sharpe_diff_ci(res["strategy_return"].fillna(0),        # (difference, low, high) vs buy & hold
               res["return"].fillna(0))
```

Interpretation: an interval containing 0 means "can't tell from nothing"; a `p_value` above about 0.1 means the timing isn't clearly better than random dates with the same exposure. `p_drawdown` is the same idea for the worst drawdown: a small value means the drawdown reduction is unlikely to be luck.

---

## 9. Recipes

**Is my idea any good?**
1. Implement it as a strategy module (see above) with parameters fixed in advance.
2. Add it to the `VARIANTS` dictionary in `research/robustness.py`.
3. Run `python -m research.robustness` and read the five tables. Judge it on the next-open rows, both periods, the diversified portfolio and the luck tests, not on one ticker.

**Test Indian stocks or ETFs**
- Put NSE symbols in `TICKERS` (`RELIANCE.NS`, `NIFTYBEES.NS`) or in the dashboard's *Extra tickers*. Remember `^NSEI` is an index and isn't directly tradable; ETFs have shorter histories.

**Compare long-only with long+short**
- Dashboard: toggle *Allow shorting* and press *Run backtest*, comparing the Overview table. Or in code: `allow_short=False` vs `True` in `run_pipeline`.

**Test a different date range**
- Dashboard: change *Scored from*. CLI: edit `START_DATE` and `EVAL_START` (leave at least a year of warm-up before `EVAL_START`).

**Model idle cash**
- Set `CASH_RATE` in `config.py`, use the dashboard's *Cash yield* box, pass `cash_rate=` to `run_pipeline` / `run_backtest`, or run `python -m research.robustness --cash-rate 0.03`. Low-exposure strategies (like the original, invested ~23% of the time) change a lot: most of the difference is simply the interest, so judge them on whether they beat plain cash plus buy & hold, not on the raw return.

**Stress-test costs**
- Raise the fee rate to `0.003` (30 bps) and re-run. If the result collapses, it was living on tiny edges.

**Export results**
- Dashboard: *Trades & export* tab. CLI: set `SAVE_FILES = True` and read `results/`. Code: `out["result"].to_csv("daily.csv")`.

**Refresh the data**
- Run `python main.py` (it overwrites cached prices). For a clean slate, delete `database/stockforge.db`; it's recreated on the next run.

**Follow the trend portfolio on paper**
- `python stockforge.py signals` each day after the close, `python stockforge.py track` to see how it is doing, then follow [PAPER_TRADING.md](PAPER_TRADING.md).

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `No data found, skipping` or an empty download | Check the symbol (`.NS` for NSE, `.BO` for BSE, `^` for indices). Check your connection. Yahoo sometimes rate-limits: wait a few minutes. Update the library: `pip install -U yfinance`. |
| `ModuleNotFoundError: No module named 'config'` (or `strategies`, ...) | Run from the repository root, and use `python -m package.module` for scripts in `research/` and `live/`. |
| PowerShell won't activate the venv | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `main.py` seems to hang at the end | The chart windows are open; close them. Or set `SHOW_CHARTS = False`. |
| No chart window on WSL | WSL needs WSLg or an X server for matplotlib windows. Set `SHOW_CHARTS = False` and use the dashboard. |
| Dashboard port already in use | `streamlit run dashboard.py --server.port 8502` |
| Dashboard shows stale prices | Prices are cached for an hour. Menu (⋮) → *Clear cache*, or restart the app. |
| Results are empty or look wrong | Make sure there is at least a year of data before *Scored from* / `EVAL_START`, and that the ticker has history that long. |
| `compare_variants` / `frequency_sweep` fail or print nothing | They read the local database. Run `python main.py` first so the tickers are saved. |
| `inf`, `NaN` or absurd drawdowns (−90% and worse) in results | Check `[data] TICKER: ...` warnings and compare suspicious prices with an independent source. Invalid OHLC rows, including missing or non-positive opens, are dropped; large moves that later revert are flagged but retained because deleting them would use future information. Previously cached data may predate these checks. |
| `track` says there is no signal log | Run `python stockforge.py signals` after a market close first; it creates `results/signals_log.csv`. |
| `track` says there is no price data after the first logged signal | Nothing has traded since your first signal yet. Run it again after the next session. |
| `rebalance` says it cannot plan | It needs a signal log (run `signals` first) and either `--capital` or a holdings file. |
| `signals_today` shows an old `last_date` | The provider hasn't published today's bar yet. Run it again later. |
| Numbers differ from an earlier run | Yahoo revises adjusted prices (dividends, splits) and adds new days. Small differences are normal. |
| The robustness study is slow | It runs thousands of backtests across ~20 years. Pass fewer tickers: `python -m research.robustness SPY QQQ GLD`. |
| A parameter sweep says "Pick two different parameters" or "Grid too large" | X and Y must differ, and the grid is capped at 150 cells: widen the step. |
| Tests fail after you edit code | `python -m pytest -q -x` stops at the first failure; read the assertion to see which behaviour changed. |

---

## 11. Common questions

**Does StockForge place trades?** No. It has no broker connection. `live.signals_today` only prints and logs target weights.

**Which strategy should I use?** The retired regime-gated strategy showed no edge in the historical tests. The trend filter, held as a diversified basket, is the only variant that held up, and as drawdown control, not extra return. See [METHODOLOGY.md](METHODOLOGY.md) for the evidence and its limits.

**Why is my strategy's return so much lower than buy & hold?** Strategies that go to cash miss rallies, and by default the engine pays 0% on cash (set `CASH_RATE` to model a yield). Judge them on drawdown and Sharpe as well as return.

**What's the difference between the two fill models?** The compatible `close` setting executes at the next available close, one bar after the signal close. `next_open` executes at the next day's open and separates the prior position's overnight return from the new position's intraday return. Neither executes at the close that generated the signal.

**Why do the heatmap's best cells not hold up later?** Because picking the best of many cells fits noise. Tune on earlier data, check on later data, and look for broad stable regions.

**Where do I report bugs or suggest features?** Open an issue on GitHub; see [CONTRIBUTING.md](../CONTRIBUTING.md).

---

See also: [README](../README.md) · [METHODOLOGY](METHODOLOGY.md) · [PAPER_TRADING](PAPER_TRADING.md) · [ROADMAP](ROADMAP.md) · [CHANGELOG](../CHANGELOG.md)
