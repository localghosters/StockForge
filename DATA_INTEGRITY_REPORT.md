# Data integrity report (26 December 2026)

Yahoo could not be reached from the build environment, so **none of the 125 reported rows or your
exact warnings were reproduced**. Run `python -m research.data_audit` on the Ubuntu machine: it
classifies every finding and writes before/after backtests to `reports/data_audit/`.

## Root causes
| Issue | Status | Cause |
|---|---|---|
| Rows dropped as "inconsistent OHLC" | Likely, demonstrated on synthetic numbers | yfinance `auto_adjust` multiplies Open/High/Low by AdjClose/Close and uses AdjClose as Close. In a 200,000-row test with high equal to close, 3.6% ended up with high below close (largest relative error 2e-16). The old check compared exactly. |
| Same warning three times | Confirmed bug | The same frame was validated in `providers.py` once and in `fetch.py` twice, and each pass printed. |
| Old rows returning from SQLite | Confirmed design flaw | Loaders saved a download, then read back every cached row, including older rows on a different adjustment basis. |
| Combined range warning | Confirmed | Two different conditions shared one message. |

Some of the 125 may be real provider errors rather than rounding. Those remain quarantined.
Adjusted and unadjusted fields are **not** mixed in the download path: yfinance adjusts all four
price fields with one ratio per row. Volume comes from Yahoo as delivered.

## Fix
Differences up to 1e-6 (relative) are corrected and logged with original values. Larger ones are
quarantined as before. The basic rules (high >= open, close, low; positive; finite) are unchanged.

## Reported dates
| Observation | Verdict |
|---|---|
| BAC 2009-04-09 | Corroborated: a second source (QuantConnect Lean raw data) shows +37.3% |
| NVDA 2004-08-06, NFLX 2004-10-15, 2013-01-24, 2022-04-20, ORCL 2025-09-10 | **Unverified here.** From memory each matches a company announcement; retained |
| PG 2010-05-06 | **Unverified here.** From memory the date of the "flash crash"; retained |
| CRM 2004-07-21 | **Unverified**; retained |

The 35% threshold only warns. No extreme move is removed.
The 125 reported rows by ticker (SPY 1, EFA 15, TLT 8, IEF 20, EEM 15, VNQ 11, DBC 3, AAPL 1, MSFT 3,
HD 2, PG 17, JNJ 10, BAC 9, WMT 3, ORCL 5, CVX 2) await the audit. Lean raw SPY, QQQ, EEM, AAPL and
BAC (to 2021-03) contain no inconsistent rows, which does not prove anything about Yahoo's.

## Before and after
On Lean SPY, QQQ and EEM, old and new rules give identical rows and results
(`reports/data_audit/before_after.csv`), because that data has no rounding noise. The effect on Yahoo
data, including the other six assets and the stocks, is **not measured**.
