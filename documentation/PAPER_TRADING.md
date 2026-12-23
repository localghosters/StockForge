# Paper trading guide

`live/signals_today.py` produces the trend-following portfolio's target weights for the next
session. It **places no orders** and has no broker connection. Use it to paper trade first:
follow the signals on paper (or in a spreadsheet), and only consider real money after you
have watched it behave for a meaningful stretch.

> Not financial advice. Backtests don't guarantee future results, and nothing here is a
> recommendation to buy or sell any security.

## Daily routine

1. **After the market closes** (and once your data source has the final bar), from the repo root:
   ```bash
   python stockforge.py signals
   ```
   The basket and volatility target come from `LIVE_TICKERS` and `LIVE_VOL_TARGET` in `config.py`. You can also pass your own tickers: `python stockforge.py signals SPY QQQ GLD`.
2. Check `last_date` in the output. If it is not the most recent trading day, the data
   provider hasn't published it yet; run it again later.
3. Read the table:

   | Column | Meaning |
   |---|---|
   | `close` | Last close used |
   | `sma200_gap` | Close vs its 200-day average (negative = below) |
   | `signal` | Trend score 0–1: the share of the 50/100/200-day averages price is above, scaled down by the vol target if used |
   | `weight` | Share of the portfolio: `signal / number of assets`. Each asset is capped at `1/N`. |
   | `prev_weight`, `changed` | Weight on the previous logged run, and whether it moved by more than 1 percentage point (`--min-change`) |

   Weights sum to at most 100%; the remainder is cash. A mostly-cash portfolio is normal
   when most assets are in downtrends: that is the mechanism that limited drawdowns in the backtests.
4. Each run is appended to `results/signals_log.csv` (git-ignored).
5. Execute on paper at **the next session's open**. That matches the `next_open` fill
   model the backtests assume. Record the fill price you would have got.

## Turning weights into trades

```bash
python stockforge.py rebalance --capital 1000000 --holdings holdings.csv
```

takes the latest logged targets and last closes and prints, for each asset, the amount and whole-share count to hold and the trade to get there from your current holdings (`holdings.csv` has one `TICKER,shares` per line). Trades smaller than 0.5% of your capital are skipped so you don't churn on crumbs, and the plan shows the cash left over and an estimated cost. It uses the last logged close, assumes one currency, and places no orders. The same calculator is in the dashboard's *Today's signals* tab.

## Tracking it automatically

```bash
python stockforge.py track
```

reads `results/signals_log.csv` and simulates following your signals with the same timing the backtests assume (weights decided at a close take effect at the next open, every change pays the fee `LIVE_FEE_RATE`). It compares the result with equal-weight buy & hold of the same assets and prints total return, max drawdown, average exposure and turnover. Until there are 60 trading days of history it says so and withholds annualised figures: a few weeks of results mean almost nothing. The dashboard's *Paper tracking* tab shows the same thing with charts.

Days you didn't run the script keep the previous weights, and running it twice for the same market day is harmless (the later run wins).

## What to track

A simple sheet with one row per day is enough:

- date, the target weights, your paper-trade fills, portfolio value
- the same portfolio's value under plain buy & hold of the same assets (equal weight)
- running max drawdown of each

Compare them regularly. The expected outcome from the research is *smaller drawdowns and
a similar-or-lower return than buy & hold*, not a higher return. If paper results behave
very differently from the backtest (for example much larger drawdowns, or constant
whipsawing), find out why before going further.

## Running it automatically (optional)

Pick a time after your basket's markets have closed **and** your data provider has the final bar. For US-listed ETFs that is early morning in India, and the time shifts with daylight saving. Adjust the paths and time below.

Windows (Task Scheduler), once, in a normal command prompt:

```
schtasks /create /tn "StockForge signals" /sc daily /st 06:30 /tr "cmd /c cd /d C:\path\to\StockForge && .venv\Scripts\python.exe stockforge.py signals"
```

Linux / macOS / WSL (cron, `crontab -e`):

```
30 6 * * 1-6  cd /path/to/StockForge && .venv/bin/python stockforge.py signals
```

Check `python stockforge.py track` now and then, and glance at the `last_date` column to confirm the data was current. Automation only produces signals: it never places orders.

## Persistent paper accounts

The persistent paper-trading API and CLI do not connect to a broker:

```bash
python stockforge.py paper create demo --cash 100000
python stockforge.py paper list
python stockforge.py paper balance demo
python stockforge.py paper order demo buy AAA 10 --type market
python stockforge.py paper cancel 1
python stockforge.py paper fills demo
python stockforge.py paper equity demo
```

Accounts, orders, fills, transactions and snapshots are stored in `database/stockforge.db`.
Market, limit and stop orders remain simulated. Supported accounting includes cash, long
positions, average entry price, realised and unrealised P&L, fees, slippage and equity.
Short positions are not enabled by the default account and remain unsupported unless the
account is explicitly configured otherwise by the Python API. No fill is a real market fill.

The Python API can persist execution assumptions when creating an account:

```python
account_id = store.create_account(
    "demo",
    100_000,
    execution_assumptions={
        "cost_model": {
            "commission_percent": 0.001,
            "spread_bps": 5,
            "slippage_bps": 5,
        },
        "liquidity": {
            "max_participation": 0.1,
            "require_volume": True,
        },
    },
)
store.process_pending_orders(
    account_id,
    {"AAA": {"price": 100.0, "volume": 5000}},
    timestamp="2025-01-02T14:30:00Z",
)
```

Prices can also be supplied as plain numeric marks when volume is not required. Explicit
execution costs are applied once: spread/slippage/impact worsen the simulated fill price,
while commission/fixed/minimum charges are recorded as fees. Liquidity limits can leave
an order partially filled and pending with its remainder intact. Repeating processing for
the same order and timestamp is idempotent; use a new timestamp to simulate a later bar.
These assumptions are deterministic research inputs, not predictions of real fills.

## Practical points

- **Rebalancing:** the backtests rebalance daily to the target weights. With a volatility target the weights drift by tiny amounts each day, so in practice you would trade only on meaningful changes. `LIVE_BAND` holds the last logged signal until the new one has moved by more than the band, and `rebalance` skips trades smaller than 0.5% of your capital. `LIVE_BAND` defaults to 0.05: on real data `bandstudy` showed it cuts trade days by about 80% with no measurable cost. Check it in paper trading rather than assuming it matches the backtests, and set it to 0 to turn it off.
- **Costs:** the backtests assume 10 bps per unit traded, and the results degrade at 30 bps.
  Real costs depend on your broker, the instrument, and (for non-US assets) local charges.
- **What you can actually buy:** `^NSEI` is an index, not a product. India-listed ETFs
  (for example NIFTYBEES.NS, GOLDBEES.NS) have shorter histories and different costs.
  Buying US-listed ETFs from India involves remittance and tax rules. Check these before assuming the basket is tradable.
- **Taxes:** a trend system trades several times a year, which can mean short-term gains.
  Check the current rules with a tax professional.
- **Cash:** by default the backtests pay 0% on cash. Real cash can earn a yield, and
  `CASH_RATE` (or `--cash-rate` in the robustness script) lets you model one as a flat rate.
  Real rates change over time, so treat any single number as an assumption.
- **Shorting:** the live script is long-only. Retail short selling in Indian cash equities
  is generally restricted, so don't add shorts without checking what your broker and the rules allow.

## When to stop and re-think

- The paper portfolio's drawdown is clearly worse than buy & hold's.
- Signals flip back and forth every few days (whipsaw) and costs would eat the returns.
- A change you make to the rules wasn't tested with `research.robustness`.
- You find yourself overriding signals by feel. If the rules aren't trusted, the system isn't usable.
