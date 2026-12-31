# Validation pipeline

Yahoo -> `YahooFinanceProvider` (validates) -> `download_prices` (validates once more, needed for
custom providers; prints each unique message once per process) -> SQLite cache -> `load_current`
(only dates in the current download) -> backtest and signals.

- One rule set: `data/validate.py`, used by downloads, `main.py --data-dir` and candle backtests.
- Log: `data/anomalies.py` keeps ticker, date, provider, category, status (corrected, quarantined,
  rejected, retained), reason and original OHLCV. Shown under "Data quality" in the Advanced Market
  data tab; `main.py --save-charts` also writes `data_anomalies.csv`. It lasts for one process.
- Missing data: nothing is forward-filled. After quarantine, indicators count the remaining rows and
  the next return spans the gap.
- Caching: Streamlit data caches are keyed by ticker and date range and expire as before. A new
  download replaces cached dates inside its range.

## Not unified
Alpaca uses its own stricter check and rejects the whole response. Canonical evaluation checks only
open and close. Several research tools read the SQLite cache directly (`load_prices`) and can still
see older rows on an earlier adjustment basis. Missing sessions are not detected by the loader.
The basic dashboard has no data-quality panel.
