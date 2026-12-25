# StockForge 3.0 Roadmap

StockForge 3.0 is an engineering and research-capability release. It does not promise future returns or promote any strategy without fair out-of-sample evidence.

## Completed in this implementation slice

- Established a public `PortfolioEngineV3` interface over the canonical aligned-OHLC multi-asset evaluator.
- Treats target rows as close-dated decisions and explicitly delays next-open execution to the next matched session.
- Added explicit portfolio configuration for market, fill mode, capital, cash/risk-free rates, periods and tail-risk confidence.
- Added historical VaR/CVaR reporting and methodology labels.
- VaR/CVaR uses one-observation loss quantiles, positive values for losses, the empirical inverted-CDF estimator and fractional boundary weighting for expected shortfall.
- Added final-equity, cash, gross/net exposure, turnover and transaction-cost reconciliation.
- Added focused synthetic tests for next-open portfolio execution, target validation and tail-risk reporting.
- Preserved existing strategy parameters and the 2.2.0 portfolio implementation.

## Next implementation priorities

1. Make `PortfolioEngineV3` the shared implementation behind portfolio CLI and dashboard calls, replacing local result shaping.
2. Add full rolling-portfolio weights and rebalancing policies to the V3 public interface.
3. Standardize experiment specifications for dataset fingerprint, split, embargo, parameter neighborhood, benchmark and cost assumptions.
4. Add effective-trial multiplicity reporting and cross-asset/cross-regime holdout comparisons.
5. Add an explicit point-in-time universe and immutable benchmark data contract.
6. Expand dashboard allocation, exposure, drawdown, turnover and tail-risk views without removing advanced functionality.
7. Add packaging metadata and public API typing only after the flat-layout compatibility path is verified.

## Strategy research backlog

- Improve trend following only with pre-registered volatility and cross-sectional hypotheses.
- Test 12-1 relative momentum, bounded short-horizon mean reversion and trailing volatility/market-regime risk scaling.
- Consider ensembles only after independent baseline and cost comparisons.
- Keep all candidate failures and ambiguous results in research reports.

## Release blockers

- A genuinely untouched, reproducible real-market final holdout.
- Point-in-time constituent and total-return benchmark data.
- Full reconciliation of dashboard, CLI and portfolio result objects.
- Complete test, CI, migration and documentation review.
