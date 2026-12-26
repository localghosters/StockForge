# Alpaca evaluation (25 December 2026)

**Verdict: viable as an additional provider for US stock/ETF research bars. Not a replacement for Yahoo.**
Status: implemented and mock-tested only. No live request was made.

## Checked against Alpaca's plan page
Source: https://docs.alpaca.markets/us/docs/about-market-data-api.md
- Basic (free): real-time coverage IEX only, history since 2016, latest 15 minutes of historical data restricted, 200 calls/min.
- Algo Trader Plus: all US exchanges, no recency restriction, 10,000 calls/min.
- History starting in 2016 cannot cover the 2012-2026 study.

## From prior knowledge, not re-verified
- Also offers options and crypto; only stocks/ETFs are integrated here.
- Bars endpoint pages with `next_page_token`, up to 10,000 rows; 429 on rate limit.
- Native minute, hour, day, week and month timeframes, including multi-hour ones. Hour bars are
  clock-aligned, so StockForge builds 1h/4h from 15-minute bars anchored at 09:30 New York.
- `adjustment=all` applies splits and dividends. Vendor revisions mean a later download can differ,
  so reproducible research needs saved snapshots (not implemented).
- IEX is a single venue with a small share of volume; SIP is the consolidated tape.

## Terms
Data-use and redistribution terms were **not reviewed**. Read your Alpaca agreement before sharing
downloaded data.

## Behaviour
Credentials come from `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`. There is no fallback to another
provider. Incomplete or unfinished candles are dropped and counted. Early closes follow regular NYSE
rules; unscheduled closures are not modelled, and an IEX interval with no trades drops its candle.
`alpaca-py` was not added: one read-only endpoint is covered with the standard library.

## Update: in-app credentials
Each user enters their own keys in the dashboard. They are validated against the latest-bars
endpoint and stored in the OS keyring, or an owner-only plain-text file in `~/.config/stockforge`.
Environment variables still work and take priority.

## Update 26 December 2026
Candles can now be backtested (see UPGRADE_REPORT.md). Fills are capped by bar volume, so the thin
IEX volume can limit positions. Still mock-tested only; real credentials are needed to verify.
