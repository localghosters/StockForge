# StockForge strategy research report

Historical audit snapshot. The regime-based strategies described below have
since been removed from the active registry; their reported results are retained
as research history, not as supported strategy choices.

## Scope and evidence status

This report audits the strategy and evaluation research already in StockForge and records the one implemented correction. It is an exploratory and reliability review, not a claim that any strategy is profitable. No final holdout, live result or future return is claimed.

## Existing strategy families

- `regime_long` and `regime_long_short`: retired ADX/regime-gated trend-breakout and RSI(2)/rolling-mean mean-reversion components.
- `trend_filter`: configurable lookback vote with optional volatility targeting and rebalance band.
- `live_rule`: the live-signal basket's (100, 150, 200) lookback vote, volatility target and band.
- `sma_crossover` and `sma_crossover_filtered`: raw and filter-assisted SMA crossover baselines.
- `sma200`, `buy_and_hold`: simple controls.
- `donchian_breakout`, `rsi2_mean_reversion`, `momentum_12_1`: standalone research baselines.

## Existing validation tools

StockForge includes chronological validation, cost and slippage sensitivity, block-bootstrap uncertainty, walk-forward parameter selection, nested optimisation, and out-of-sample final-test support. Existing docs correctly warn against promoting a result after repeated testing or interpreting a single historical sample as proof.

## Highest-priority strategy hypotheses

No new strategy experiment was promoted. The repository's own trend diagnostics suggest the following hypotheses remain to be tested, not results already established:

1. A confirmation buffer or delayed exit may reduce whipsaws, but it can delay exits during fast declines.
2. A faster re-entry rule may capture recoveries, but it can add false starts in bear markets.
3. Volatility targeting should be kept only if it improves or preserves Calmar/Sharpe after equal-risk comparison, not merely lower absolute drawdown.
4. Live trend signals should be compared against fixed-preperiod equal-risk and buy-and-hold benchmarks rather than full-period hindsight benchmarks.
5. Rebalance bands are primarily a turnover/cost control and require holdout and multi-asset confirmation before adoption.

These ideas are not implemented as strategy changes because the repository lacks a clean, reproducible real-market holdout for this audit.

## Implemented improvement

### Hypothesis

Next-open accounting should distinguish old exposure from new exposure on a rebalance session. Applying the target exposure and target cash fraction for the whole daily bar mixes overnight and open-to-close timing.

### Mechanism

The backtest and paper tracker now average the old and new idle-cash fractions for each session. This is a correction to measurement, not an entry or exit rule.

### Validation

- The existing full test suite passed at baseline: 378 tests passed, 1 SciPy warning.
- Focused tests pass for cash yield, next-open entry, steady partial exposure, fully invested, fully short and paper-tracking behavior.
- The change does not alter close fills or borrow-cost accounting.

## Results and limitations

No previous-versus-new real-market CAGR, Sharpe, Sortino, drawdown or turnover comparison is available. The correction should only change return attribution on rebalance sessions when `cash_rate` is nonzero. It does not create an historical edge.

Real-data validation is not complete because:

- Yahoo/network history was not available for a reproducible full-market run.
- The repository's current live universes and stock lists do not contain point-in-time constituent histories.
- Benchmarks and cost schedules require explicit, verified source assumptions.
- Survivorship, revisions, splits, dividends, holidays and slippage remain limitations.

## Honest conclusion

The implemented change improves accounting consistency. It provides no evidence that any StockForge strategy beats buy-and-hold or should be traded with real capital. Further strategy claims require chronological walk-forward evidence, a truly untouched test period, realistic costs and uncertainty across assets and regimes.
