# Roadmap

Ideas, not promises. A star marks what would most increase trust in the results.

## Evidence
- ★ **Run and record the new studies on real data:** `python stockforge.py bandstudy`, `python stockforge.py walkforward --rule vote`, and `python stockforge.py scorecard --strategy live_rule --universe etf_assets --cash-rate R`. The scripts exist and are tested on synthetic data; their real-data results are not in the research log yet.
- ★ **A better data source for India-tradable instruments.** Yahoo's history for the Indian ETFs tried (NIFTYBEES, GOLDBEES, BANKBEES) was short (from 2009) and had bad prices around 2019-12-19, so no conclusion could be drawn from them. Exchange or fund-house price/NAV history would settle it.
- ★ **Point-in-time stock lists for the scorecard.** `us_small` and `us_large` are today's large companies chosen with hindsight, which flatters every strategy and buy & hold. Historical index constituents would remove that bias.
- A graded drawdown or benchmark-relative check in the scorecard, so risk-control strategies such as the trend filter are judged on what they are for.
- Costs of rebalancing *between* assets: the portfolio tables assume free daily rebalancing.
- Time-varying (historical) cash rates instead of one flat `CASH_RATE`.
- A slippage and spread model beyond a flat fee.

## Product
- Holdings import from a broker export (CSV) for the rebalance plan, plus lot sizes, currency conversion and broker minimums.
- Notifications (email or chat message) when the target weights change.
- A portfolio view across tickers in the dashboard's research tabs.
- A dashboard screenshot in the README.
- Deliberately **not** planned: placing orders automatically. The tool produces signals and plans; you decide what to do.

## Engineering
- One source of truth for strategy definitions: `research/robustness.py` now uses `strategies/registry.py`; the lookback, walk-forward and band studies could too.
- Lint and formatting checks in CI.
- Type hints on the public functions in `backtesting/`, `portfolio/` and `live/`.
- Packaging (`pyproject.toml`) so StockForge can be installed with `pip`; the current flat layout would need renaming generic top-level packages such as `data` and `database` first.
