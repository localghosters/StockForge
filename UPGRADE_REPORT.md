# Upgrade report (26 December 2026)

## Changes by others since the previous delivery (kept)
Added `data/credentials.py` and `tests/*` to `.secretshieldignore`, and inline ignore comments in
`data/alpaca.py` and `visualisation/alpaca_section.py`.

## Implemented
- 15m/1h/4h/1d breakout backtests on Alpaca candles (Advanced dashboard) or CSV/Alpaca
  (`python -m research.candles_cli`), with per-timeframe annualisation through engine, reconciliation
  and metrics. Daily behaviour is unchanged (252).
- Candlestick chart, backtest controls with ? guides, spinners, gap refusal.
- Optional empyrical and PyPortfolioOpt cross-checks; `main.py --verify-metrics`.
- `research.main_py_study --yahoo` for all nine assets; trade count and win rate added.

## Fixed
- A candle whose source bars were **all** missing was skipped without being counted as dropped.
- `secretshield.toml` was not valid TOML (unquoted strings).
- An ignore comment was misspelled (`ingore`) and had no effect; it was not needed and was removed.
- Blanket ignores for `tests/*` and `data/credentials.py` replaced by line-level comments.

## Pull requests (no Git operations performed)
- #130 (accounting/integrity safeguards): reported merged by GitHub; its files are in this tree.
- #133 (integrity-status follow-up to reconciliation, dashboard, tests): its changes are present here
  and on `main`. Nothing to merge. If it still shows open, it looks safe to close after you confirm.
  Its merge flag could not be read (GitHub rate limit).

## Not done
- Six of nine assets not run (see STRATEGY_PERFORMANCE_REPORT.md).
- Intraday is one breakout rule on one symbol. Other strategies, optimisation, portfolio, live tabs,
  scorecard and the basic dashboard remain daily. No external benchmark for intraday.
- Exchange holidays and whole missing days are not detected; unscheduled closures are not modelled.
- Intraday saved reports are not labelled with their timeframe.
- No browser test. No live Alpaca or real OS keyring test. Lint covered new/changed modules only.

## Reliability follow-up (26 December 2026)
Data validation, anomaly log, warning de-duplication, SQLite read-back fix, Streamlit `width=`,
`research.data_audit`, CI for 3.12-3.14, OpenAlgo research. See the four new reports.
