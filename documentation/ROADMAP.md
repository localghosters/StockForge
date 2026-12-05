# Roadmap

Ideas, not promises. ★ marks what would most increase trust in the results.

## Evidence
- ★ **Extend the walk-forward test** to the 50/100/200 vote and the vol-targeted variant that `signals` actually uses; the current script covers only the single moving-average window.
- ★ **A better data source for India-tradable instruments.** Yahoo's history for the Indian ETFs tried (NIFTYBEES, GOLDBEES, BANKBEES) was short (from 2009) and had bad prices around 2019-12-19, so no conclusion could be drawn from them. Exchange or fund-house price/NAV history would settle it.
- Costs of rebalancing *between* assets: the portfolio tables assume free daily rebalancing.
- Time-varying (historical) cash rates instead of one flat `CASH_RATE`.
- A slippage and spread model beyond a flat fee.

## Product
- Optional weight-change band for the live signals (act only on meaningful moves), evaluated in the backtest first, since the backtests rebalance daily.
- Notifications (email or chat message) when the target weights change.
- A portfolio view across tickers in the dashboard's research tabs.
- A dashboard screenshot in the README.
- Deliberately **not** planned: placing orders automatically. The tool produces signals; you decide what to do.

## Engineering
- Lint and formatting checks in CI.
- Type hints on the public functions in `backtesting/`, `portfolio/` and `live/`.
- Packaging (`pyproject.toml`) so StockForge can be installed with `pip`; the current flat layout would need renaming generic top-level packages such as `data` and `database` first.
