# StockForge quick start

StockForge is a Python toolkit for historical strategy research, a web dashboard, and
paper-trading signals. It does **not** connect to a broker or place real orders.
Backtests and forecasts are hypothetical and are not financial advice.

## 1. Install

Use Python 3.12 or newer and run commands from the repository root (the folder containing
`stockforge.py` and `config.py`).

```bash
git clone https://github.com/localghosters/StockForge.git
cd StockForge
python -m venv .venv
```

Activate the environment:

```bash
# Linux, macOS, or WSL
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the application and check it:

```bash
pip install -r requirements.txt
python stockforge.py doctor
```

Add `--online` to `doctor` to also try a small Yahoo Finance download:

```bash
python stockforge.py doctor --online
```

## 2. Choose what you want to do

**Open the dashboard** for charts and interactive research:

```bash
python stockforge.py dashboard
```

The research tabs need you to run a backtest from the sidebar. Dashboard signal and
paper-tracking tabs use the live settings in `config.py`.

**Get today's paper signal** after the relevant markets close:

```bash
python stockforge.py signals
```

The default basket is `SPY QQQ EFA TLT GLD`. This downloads recent prices, prints target
weights and appends the run to `results/signals_log.csv`. It places no orders. Check the
printed `last_date`; the data provider may not yet have published the latest session.

Once you have signal history, you can inspect its hypothetical performance and create a
share-count plan:

```bash
python stockforge.py track
python stockforge.py rebalance --capital 1000000
```

`track` compares the logged signals with equal-weight buy & hold. `rebalance` uses the last
logged targets and prices to calculate amounts and whole-share trades. Both are simulations
or planning aids; neither sends orders. `rebalance` can also read a holdings CSV containing
one `TICKER,shares` pair per line:

```bash
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv
```

## 3. Run a backtest or research command

The original configured backtest downloads the tickers in `config.py`:

```bash
python main.py
```

To try a long-only portfolio study or inspect available commands:

```bash
python stockforge.py portfolio SPY QQQ TLT --method risk_parity --start 2023-01-01
python stockforge.py help
python stockforge.py portfolio --help
```

The portfolio example uses historical prices and a rolling allocation; it is not a
recommendation. StockForge also includes strategy validation, forecasting, market
intelligence, risk studies, scorecards, parameter optimisation and simulated paper
accounts. See [REFERENCE.md](REFERENCE.md) for all supported commands, examples, what
they do and their limitations. For exact options on a command, use
`python stockforge.py COMMAND --help`; for example, `python stockforge.py forecast --help`.

## 4. Important settings and practical notes

- `config.py` controls the default backtest tickers and dates, starting capital, fees,
  cash yield, shorting, chart display, and the live signal basket/lookbacks/volatility
  target/rebalance band.
- The first market-data request needs internet access. Prices are fetched from Yahoo
  Finance; StockForge also keeps local data in SQLite under `database/`.
- The original `main.py` backtest uses the original regime-gated strategy. It can open
  chart windows; set `SHOW_CHARTS = False` in `config.py` to disable those charts.
- A signal is calculated after a close for the next session. Paper tracking models the
  change at the next open and charges the configured simulated trading fee.
- Backtests, model forecasts, stress tests and rebalancing suggestions are analytical
  outputs. Historical performance does not predict future results.

For the full feature and command reference, continue to [REFERENCE.md](REFERENCE.md).
