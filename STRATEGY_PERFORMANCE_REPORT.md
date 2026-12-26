# Strategy performance report

## Verdict
**No edge is demonstrated.** Long/cash loses much less than long/short, but trails Buy & Hold on every
asset tested over the full period.

## Coverage
Only SPY, QQQ and EEM are reported (2012-01-03 to 2021-03-31, QuantConnect Lean sample data with
split/dividend factors, not Yahoo). **EFA, TLT, GLD, IEF, VNQ and DBC were not run**: no price source
for them was reachable. To run all nine on Yahoo data:

    python -m research.main_py_study --yahoo

It stops if any asset is missing, and overwrites `reports/main_py/study.csv`.

## Assumptions
$100,000, signal at close, fill next open, 0.1% fee, no separate slippage, 2% borrow, 0% cash yield.
`breakout_long` is the documented default (`ALLOW_SHORT=False`); `breakout_ls` is long/short;
`trend_vote` is the 50/100/200 long/cash rule. Exposure-matched Buy & Hold uses each variant's average
exposure over that same period, with no fees (an after-the-fact benchmark, not a tradable rule).

## Execution path of `python main.py`
`config.py` -> `download_prices` (Yahoo, auto-adjusted) -> SQLite save/load -> `run_pipeline`
(signals -> evaluation calendar/validation -> next-open fills, fees, cash, borrow -> reconciliation)
-> console tables and `plot_overview`. With `--data-dir` the download and database are skipped.
Position size is 0 or 100% for the breakout. Buy & Hold is computed on the same evaluation rows.

## SPY accounting gap: explained
The earlier separate check ended at 186,080 against the engine's 186,907. The breakout was already
long at the last close of 2011. The check entered at the first 2012 open; the engine starts flat and
entered one day later. Replaying the engine's own start convention in shares and cash gives 186,914,
within 0.004%. Signals were identical on every day. The convention was left unchanged.

## Periods
Development 2012-2016, validation 2017-2018, holdout 2019-2021-03. Long/cash was chosen on
development Sharpe. **The holdout is not untouched**: it has been looked at in earlier rounds.
No parameter was changed in this round.

## Full period

| Asset | Variant | Total % | CAGR % | Max DD % | Vol % | Sharpe | Sortino | Exposure % | Trades | Win % | Exp.-matched B&H % | B&H % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | breakout_ls | -23.4 | -2.8 | -44.3 | 15.2 | -0.11 | -0.16 | 82 | 76 | 32 | 200.5 | 273.8 |
| SPY | breakout_long | 86.9 | 7.0 | -7.8 | 8.7 | 0.82 | 1.15 | 60 | 41 | 51 | 125.9 | 273.8 |
| SPY | trend_vote | 97.3 | 7.6 | -17.2 | 10.3 | 0.77 | 1.03 | 83 | 19 | 26 | 204.5 | 273.8 |
| QQQ | breakout_ls | -34.5 | -4.5 | -61.8 | 17.1 | -0.18 | -0.25 | 78 | 74 | 32 | 322.8 | 517.5 |
| QQQ | breakout_long | 107.6 | 8.2 | -15.7 | 10.5 | 0.81 | 1.13 | 58 | 43 | 49 | 199.9 | 517.5 |
| QQQ | trend_vote | 147.2 | 10.3 | -19.7 | 13.6 | 0.79 | 1.07 | 83 | 21 | 29 | 364.6 | 517.5 |
| EEM | breakout_ls | -14.7 | -1.7 | -53.2 | 19.0 | 0.00 | 0.01 | 78 | 80 | 35 | 52.7 | 64.4 |
| EEM | breakout_long | 40.1 | 3.7 | -14.9 | 11.6 | 0.37 | 0.53 | 45 | 41 | 39 | 31.5 | 64.4 |
| EEM | trend_vote | 20.3 | 2.0 | -26.6 | 12.2 | 0.23 | 0.31 | 60 | 66 | 24 | 41.3 | 64.4 |

## In-sample (development)

| Asset | Variant | Total % | CAGR % | Max DD % | Vol % | Sharpe | Sortino | Exposure % | Trades | Win % | Exp.-matched B&H % | B&H % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | breakout_ls | -29.2 | -6.7 | -40.5 | 11.3 | -0.56 | -0.76 | 80 | 45 | 27 | 71.6 | 94.9 |
| SPY | breakout_long | 21.1 | 3.9 | -7.8 | 7.4 | 0.56 | 0.81 | 54 | 23 | 43 | 44.8 | 94.9 |
| SPY | trend_vote | 30.4 | 5.5 | -17.2 | 9.7 | 0.60 | 0.82 | 83 | 9 | 22 | 75.4 | 94.9 |
| QQQ | breakout_ls | -34.0 | -8.0 | -47.8 | 12.9 | -0.58 | -0.78 | 78 | 44 | 34 | 87.5 | 121.5 |
| QQQ | breakout_long | 23.1 | 4.3 | -15.7 | 8.8 | 0.52 | 0.75 | 55 | 24 | 54 | 57.6 | 121.5 |
| QQQ | trend_vote | 32.9 | 5.9 | -18.4 | 11.5 | 0.55 | 0.76 | 81 | 13 | 23 | 92.9 | 121.5 |
| EEM | breakout_ls | -14.6 | -3.1 | -34.1 | 17.5 | -0.09 | -0.13 | 79 | 42 | 36 | 2.0 | 0.5 |
| EEM | breakout_long | 3.2 | 0.6 | -13.1 | 10.9 | 0.11 | 0.16 | 38 | 20 | 35 | 2.5 | 0.5 |
| EEM | trend_vote | -16.9 | -3.6 | -26.6 | 11.4 | -0.27 | -0.36 | 53 | 43 | 21 | 2.7 | 0.5 |

## Validation

| Asset | Variant | Total % | CAGR % | Max DD % | Vol % | Sharpe | Sortino | Exposure % | Trades | Win % | Exp.-matched B&H % | B&H % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | breakout_ls | -3.9 | -2.0 | -17.4 | 10.9 | -0.13 | -0.17 | 80 | 12 | 33 | 12.3 | 15.1 |
| SPY | breakout_long | 12.1 | 5.9 | -6.6 | 6.1 | 0.98 | 1.32 | 62 | 7 | 57 | 9.5 | 15.1 |
| SPY | trend_vote | 12.6 | 6.2 | -11.6 | 8.6 | 0.74 | 0.95 | 83 | 5 | 20 | 12.7 | 15.1 |
| QQQ | breakout_ls | -21.8 | -11.6 | -31.0 | 14.4 | -0.79 | -1.02 | 70 | 16 | 25 | 21.6 | 31.2 |
| QQQ | breakout_long | 1.4 | 0.7 | -13.5 | 8.4 | 0.12 | 0.16 | 57 | 11 | 36 | 17.5 | 31.2 |
| QQQ | trend_vote | 28.9 | 13.6 | -10.7 | 12.0 | 1.13 | 1.52 | 85 | 5 | 20 | 26.4 | 31.2 |
| EEM | breakout_ls | -20.8 | -11.1 | -29.2 | 14.2 | -0.75 | -1.02 | 68 | 18 | 28 | 10.2 | 14.2 |
| EEM | breakout_long | -0.9 | -0.4 | -14.9 | 9.4 | 0.00 | 0.00 | 45 | 11 | 36 | 7.0 | 14.2 |
| EEM | trend_vote | 14.7 | 7.1 | -21.1 | 11.4 | 0.66 | 0.91 | 63 | 15 | 33 | 9.5 | 14.2 |

## Holdout

| Asset | Variant | Total % | CAGR % | Max DD % | Vol % | Sharpe | Sortino | Exposure % | Trades | Win % | Exp.-matched B&H % | B&H % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | breakout_ls | 11.2 | 4.9 | -21.3 | 23.6 | 0.32 | 0.46 | 88 | 18 | 39 | 57.5 | 66.2 |
| SPY | breakout_long | 36.9 | 15.0 | -7.7 | 12.6 | 1.18 | 1.63 | 70 | 10 | 60 | 44.5 | 66.2 |
| SPY | trend_vote | 33.0 | 13.6 | -11.6 | 12.9 | 1.05 | 1.40 | 82 | 5 | 40 | 53.4 | 66.2 |
| QQQ | breakout_ls | 24.8 | 10.4 | -20.2 | 25.5 | 0.51 | 0.73 | 84 | 13 | 38 | 90.3 | 112.7 |
| QQQ | breakout_long | 65.5 | 25.2 | -12.4 | 14.7 | 1.60 | 2.22 | 65 | 7 | 57 | 66.5 | 112.7 |
| QQQ | trend_vote | 42.7 | 17.2 | -19.7 | 18.3 | 0.96 | 1.27 | 85 | 3 | 67 | 91.5 | 112.7 |
| EEM | breakout_ls | 27.4 | 11.4 | -16.9 | 25.2 | 0.55 | 0.87 | 86 | 19 | 42 | 36.3 | 41.9 |
| EEM | breakout_long | 36.9 | 15.0 | -9.2 | 14.5 | 1.04 | 1.52 | 61 | 10 | 50 | 26.0 | 41.9 |
| EEM | trend_vote | 25.4 | 10.6 | -13.3 | 14.4 | 0.77 | 1.09 | 72 | 8 | 25 | 30.5 | 41.9 |
