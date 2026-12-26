# Upgrade report

## `python main.py`: finding and fix

**Execution path:** `main.py` -> Yahoo daily adjusted prices -> SQLite -> `run_pipeline` with
ungated 20/10 breakout, next-open fill, 0.1% fee, 2% borrow, 0% cash yield, $100,000, scored from 2012
-> `plot_overview`.

**Cause of the losses reproduced here:** `config.ALLOW_SHORT` was `True`, although README, USAGE and
REFERENCE all said it was `False`. The short side lost money before costs as well as after.

**Fix:** `ALLOW_SHORT = False`. Breakout windows, fees and dates are unchanged.

**Data used:** SPY, QQQ, EEM only, 2012-01-03 to 2021-03-31, from QuantConnect Lean sample files with
split/dividend factors applied. This is not the Yahoo data you run on, so numbers will differ.
**Not reproduced:** EFA, TLT, GLD, IEF, VNQ, DBC, and 2021-04 onward (no data reachable).

| End equity | Before (long/short) | After (long/cash) | Buy & Hold |
|---|---|---|---|
| SPY | 76,635 | 186,907 | 373,842 |
| QQQ | 65,467 | 207,609 | 617,488 |
| EEM | 85,330 | 140,126 | 164,385 |

Charts, console output and summaries: `reports/main_py/before/` and `after/`.

**Accounting cross-check** (separate share/cash simulation, long/cash): SPY 186,080; QQQ 207,600;
EEM 140,129. QQQ and EEM agree within 10 dollars; SPY differs by about 0.4%, not explained.

## Chronological comparison (mean of the three assets)

Development 2012-2016, validation 2017-2018, holdout 2019-2021-03. Selection rule: best development
Sharpe. `python -m research.main_py_study sample_data` writes per-asset CAGR, volatility, Sortino,
Calmar, exposure, turnover and costs to `reports/main_py/study.csv`.

| Period | Variant | Return | Sharpe | Max DD | Exposure-matched return / Sharpe | Buy & Hold return / Sharpe |
|---|---|---|---|---|---|---|
| Dev | breakout long/short | -25.9% | -0.41 | -40.8% | 53.7% / 0.78 | 72.3% / 0.78 |
| Dev | **breakout long/cash** | 15.8% | 0.40 | -12.2% | 35.0% / 0.78 | 72.3% / 0.78 |
| Dev | trend vote | 15.5% | 0.29 | -20.7% | 57.0% / 0.78 | 72.3% / 0.78 |
| Val | breakout long/short | -15.5% | -0.56 | -25.9% | 14.7% / 0.65 | 20.1% / 0.65 |
| Val | **breakout long/cash** | 4.2% | 0.37 | -11.7% | 11.3% / 0.65 | 20.1% / 0.65 |
| Val | trend vote | 18.7% | 0.84 | -14.4% | 16.2% / 0.65 | 20.1% / 0.65 |
| Holdout | breakout long/short | 21.1% | 0.46 | -19.4% | 61.4% / 1.05 | 73.6% / 1.05 |
| Holdout | **breakout long/cash** | 46.4% | 1.27 | -9.8% | 45.7% / 1.05 | 73.6% / 1.05 |
| Holdout | trend vote | 33.7% | 0.93 | -14.9% | 58.4% / 1.05 | 73.6% / 1.05 |

Cash and no-trade baselines return 0% here (cash yield 0).

**What this does not show.** The strategy still trails Buy & Hold on all three assets and trails
exposure-matched Buy & Hold in development and validation. No edge is demonstrated. The holdout is
not pristine: all periods were printed together, and this repository has studied them before. Three
correlated, mostly rising equity ETFs favour long-only rules.

## Other changes
- `main.py`: `--data-dir`, `--save-charts`, `--short`.
- Alpaca: provider choice, key popup, local storage, test/replace/disconnect (Market data tab,
  Advanced dashboard), each with a ? guide. Mock-tested only; never run against Alpaca.
- Session-aware 15m/1h/4h candles for that viewer. Backtests remain daily.

## SecretShield
Already a dependency and active on import. Checked here with version 0.13.2: it redacted a labelled
or high-entropy Alpaca-style secret, but **missed an Alpaca-style key ID**. It is therefore only a
backstop; StockForge never prints either value. It does not store or encrypt keys. No network
import was found in its package by a simple source search; this is not an audit.

## Not done
No FOSS library integration (research incomplete), no intraday backtesting, no other dashboard
upgrades, no basic-dashboard Alpaca controls, no browser check of the popup, no lint run, PR
#130/#133 status unchecked. The OS keyring path was not tested against a real keyring.

## Test results
All 49 test files, run one file at a time after the final code changes: 526 passed, 0 skipped, 0 failed. compileall and git diff --check: passed. Live Alpaca: not tested.
