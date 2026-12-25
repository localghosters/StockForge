# Roadmap

Ideas, not promises. A star marks what would most increase trust in the results.

## Evidence
- **Build verified point-in-time constituent histories for NIFTY 50/500 and S&P 500/Russell 3000.** The infrastructure is implemented, but these live lists must be populated only from licensed or authoritative historical sources; the repository does not fabricate membership.
- **Historical cross-asset slower-lookback check (completed, not an untouched holdout):** on IEF, EEM, VNQ and DBC (2012–2026, next-open, 10 bps, 3% cash), walk-forward selected 100/150/200 with a 15% volatility target in 8 of 15 folds. It returned 3.4% a year (Sharpe 0.083, max drawdown −11.6%) versus buy & hold at 4.7% (0.201, −24.9%). This is evidence for a drawdown trade-off, not extra returns; repeating on a genuinely independent period and universe remains useful.
- ★ **Repeat the band study on a different basket and at your real costs** to confirm that 0.05 is not specific to this one.
- ★ **A better data source for India-tradable instruments.** Yahoo's history for the Indian ETFs tried (NIFTYBEES, GOLDBEES, BANKBEES) was short (from 2009) and had bad prices around 2019-12-19, so no conclusion could be drawn from them. Exchange or fund-house price/NAV history would settle it.
- ★ **Point-in-time stock lists for the scorecard.** `us_small` and `us_large` are today's large companies chosen with hindsight, which flatters every strategy and buy & hold. Historical index constituents would remove that bias.
- A graded drawdown or benchmark-relative check in the scorecard, so risk-control strategies such as the trend filter are judged on what they are for.
- Time-varying (historical) cash rates instead of one flat `CASH_RATE`.
- A slippage and spread model beyond a flat fee.
- Point-in-time asset universes and delisting-aware total returns; the current portfolio research uses the selected current basket and common available adjusted-price observations.

## Product
- Holdings import from a broker export (CSV) for the rebalance plan, plus lot sizes, currency conversion and broker minimums.
- Notifications (email or chat message) when the target weights change.
- A dashboard screenshot in the README.
- Deliberately **not** planned: placing orders automatically. The tool produces signals and plans; you decide what to do.

## Engineering
- Bootstrap confidence intervals and pre-registered out-of-sample evaluation for the new portfolio allocation methods; the initial engine reports historical results without claiming optimizer superiority.
- Support for explicit next-open portfolio execution using OHLC price paths rather than the return-only close-to-close model.
- One source of truth for strategy definitions: `research/robustness.py` now uses `strategies/registry.py`; the lookback, walk-forward and band studies could too.
- Lint and formatting checks in CI.
- Type hints on the public functions in `backtesting/`, `portfolio/` and `live/`.
- Packaging (`pyproject.toml`) so StockForge can be installed with `pip`; the current flat layout would need renaming generic top-level packages such as `data` and `database` first.
