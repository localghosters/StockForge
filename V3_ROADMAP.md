# StockForge 3.0 Roadmap

StockForge 3.0 is an engineering and research-capability release. It does not promise future returns or promote any strategy without fair out-of-sample evidence.

## Completed in this implementation slice

- Added sourced, provider-neutral point-in-time universe manifests, dated membership snapshots, lifecycle-status handling, structural/missing-history diagnostics and target eligibility validation. No historical constituents are fabricated or bundled.
- Added benchmark definitions, provider-neutral price-index/return datasets, provenance manifests, fingerprints, compatibility checks and strict-by-default/intersection-only-when-explicit return alignment.
- Added a schema-v1 shared report envelope with strict serialization, Markdown output, explicit supported legacy adapters and full source-payload preservation.
- Added historical validation scenarios for commission, spread, slippage and impact; all scenarios run on chronological validation folds, while one named scenario is run exactly once on the final holdout.
- Integrated those contracts with PortfolioEngineV3, canonical evaluation, portfolio CLI/dashboard, report generation, research-data CLI and SQLite validation-report persistence.
- Added regression, numerical and integration coverage plus user guides for point-in-time universes, benchmarks, reporting/migration and historical validation.
- Established a public `PortfolioEngineV3` interface over the canonical aligned-OHLC multi-asset evaluator.
- Treats target rows as close-dated decisions and explicitly delays next-open execution to the next matched session.
- Added explicit portfolio configuration for market, fill mode, capital, cash/risk-free rates, periods and tail-risk confidence.
- Added historical VaR/CVaR reporting and methodology labels.
- VaR/CVaR uses one-observation loss quantiles, positive values for losses, the empirical inverted-CDF estimator and fractional boundary weighting for expected shortfall.
- Added final-equity, cash, gross/net exposure, turnover and transaction-cost reconciliation.
- Added focused synthetic tests for next-open portfolio execution, target validation and tail-risk reporting.
- Preserved existing strategy parameters and the 2.2.0 portfolio implementation.
- Added trailing cross-sectional momentum allocation. It uses only the supplied lookback, gives no score to non-positive trailing log returns, and remains in cash when no positive signal exists.
- Added custom risk-budget allocation alongside equal-risk parity. Target shares are normalized and optimized as covariance risk contributions subject to the same asset and group constraints.
- Added explicit asset-to-group classifications and maximum group exposure constraints to all allocation methods. Constraints apply to rebalance targets; market drift may temporarily change realized exposures between trades.
- Integrated group limits and momentum into the rolling portfolio API, CLI and portfolio dashboard. Classifications remain user supplied; StockForge does not infer sector or asset-class membership.
- Added one shared historical loss VaR / expected-shortfall implementation, a separately labeled normal-parametric estimate, trailing volatility/tail-risk series, drawdown durations, and aligned benchmark beta, tracking error, information ratio and arithmetic alpha.
- Added dashboard risk summaries and trailing-risk charts, plus CLI output for tail and benchmark-relative estimates.
- Added deterministic unit and integration coverage for allocator feasibility, causal momentum selection, grouped budgets, risk formulas, benchmark alignment, CLI usage and dashboard startup.

## Next implementation priorities

1. Make `PortfolioEngineV3` the shared implementation behind portfolio CLI and dashboard calls, replacing local result shaping.
2. Add full rolling-portfolio weights and rebalancing policies to the V3 public interface.
3. Standardize experiment specifications for dataset fingerprint, split, embargo, parameter neighborhood, benchmark and cost assumptions.
4. Add effective-trial multiplicity reporting and cross-asset/cross-regime holdout comparisons.
5. Connect authoritative, licensed point-in-time constituent and total-return benchmark histories; the new contracts accept and validate inputs but do not ship or independently verify those datasets.
6. Route remaining dashboard/CLI report families through the shared schema and expose source provenance for user-supplied group classifications.
7. Add packaging metadata and public API typing only after the flat-layout compatibility path is verified.

## Strategy research backlog

- Improve trend following only with pre-registered volatility and cross-sectional hypotheses.
- Test 12-1 relative momentum, bounded short-horizon mean reversion and trailing volatility/market-regime risk scaling.
- Consider ensembles only after independent baseline and cost comparisons.
- Keep all candidate failures and ambiguous results in research reports.

## Release blockers

- A genuinely untouched, reproducible real-market final holdout.
- Authoritative, licensed point-in-time constituent and total-return benchmark data (interfaces and validation exist, data does not ship).
- Full reconciliation of dashboard, CLI and portfolio result objects.
- Complete test, CI, migration and documentation review.
