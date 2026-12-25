# CHANGE_SUMMARY

## V3 portfolio and risk expansion on latest main

### Baseline architecture

This branch starts from the fork's actual `main` at `45895a349f` (the merged V3
portfolio engine and follow-up timing/risk fixes). The baseline already
contained long-only equal, inverse-volatility, minimum-variance, maximum-Sharpe
and equal-risk-parity allocators; a causal rolling rebalance simulator; next-bar
OHLC execution and partial fills; drawdown/loss/volatility controls; portfolio
stress utilities; walk-forward and parameter-search infrastructure; and a
portfolio dashboard. The implementation therefore extends those paths rather
than introducing duplicate execution, research, or data frameworks.

### Implemented

- Added momentum allocation from trailing average log returns. The allocator
  allocates only to positive signals and remains in cash when all signals are
  non-positive; all weight decisions in the rolling simulator use strictly
  prior complete observations.
- Added user-supplied asset group classifications and max group exposure
  constraints to score-based and covariance-based allocators. Group caps
  participate in the constrained optimization and reduce investable budget
  when necessary, leaving the remainder as cash. Constraints apply at
  allocation decisions; drift can move realized exposure between rebalances.
- Added custom covariance risk-budget allocation alongside equal risk parity.
  Target shares are normalized and optimized as covariance risk contributions
  under asset/group bounds.
- Added drawdown duration, normal-parametric tail estimates with explicit iid
  normal assumptions, rolling annualized volatility and empirical VaR/expected
  shortfall, plus aligned benchmark beta, tracking error, information ratio and
  arithmetic alpha. Historical tail risk now has one shared implementation
  used by V3 and the CLI/dashboard path.
- Integrated momentum, group constraints and risk budgets into the rolling
  portfolio API, CLI and dashboard. Added dashboard tail-risk summaries and
  trailing risk charts, with contextual help and documented formulas.
- Added V3 report outputs for parametric tail risk, rolling risk and aligned
  benchmark-relative metrics while preserving existing report fields.
- Added API/CLI/dashboard/methodology documentation and updated the changelog
  and roadmap. No market data or performance claims were added.

### Measured code expansion

Git staged diff counts (net additions = additions minus deletions):

| Subsystem | Net production Python lines |
|---|---:|
| Portfolio allocation and rolling-backtest integration | 235 |
| Risk analytics and shared V3 tail-risk refactor | 177 |
| CLI, canonical research adapter, dashboard and contextual help | 277 |
| **Total production Python** | **689** |

The staged diff also contains 399 net test lines and 257 net documentation and
changelog lines, excluding this report section. These are Git-diff line counts,
not estimates; test and documentation code is not included in production
totals.

The test-line breakdown is 131 for allocation/backtest, 158 for risk and V3
reporting, and 110 for CLI/dashboard integration. The full suite passed with
425 tests; the final added group-cap assertion also passed in a focused test.

### Performance and evidence

On one deterministic synthetic panel (1,100 business-date rows, eight assets,
900 scored rows, 126-observation lookback), the unchanged equal-weight rolling
backtest measured 0.363 seconds / 152,412 KiB peak RSS on baseline `main` and
0.354 seconds / 152,464 KiB on this branch. This single local run is a
regression check, not a statistically meaningful speedup claim. No
performance-oriented code rewrite was made.

No historical strategy was tuned or promoted. The new tests use deterministic
synthetic data; no untouched real-market final holdout was available or
consumed. Current Yahoo histories and current ticker lists still do not provide
immutable point-in-time universes.

### Remaining work

- Complete unification of CLI/dashboard reporting on `PortfolioEngineV3`.
- Add explicit provenance and point-in-time lifecycle for user-supplied group
  metadata and benchmark data.
- Validate allocator choices across a pre-registered independent universe and
  untouched final holdout at realistic market-specific costs.
- Finish package-wide public typing, packaging, and report-schema migration.

## Summary

This audit started from `main` at commit `fab32c8` and was implemented on a fresh feature branch. It found no confirmed strategy-profitability defect; it did find a next-open accounting inconsistency in idle-cash yield. The repository's existing 378-test suite passed at baseline, with one SciPy precision-loss warning.

## Repository audit findings

### High impact

- The strategy layer is broad, but no historical strategy result in this repository establishes future profitability.
- Universes and ticker lists can include survivorship and hindsight selection risk; the repository does not provide point-in-time constituent histories.
- Real-market historical data and benchmarks are not reproducible from the checked-in environment; fixture tests are not market evidence.
- Validation and optimisation tooling is extensive, but parameter search, repeated sweeps and multiple comparisons remain exposed to overfitting.

### Accounting and methodology

- The canonical strategy engine already shifts close-generated signals and preserves one-bar execution timing.
- The next-open engine, profit-stop engine and paper tracker previously applied the post-rebalance cash fraction to the whole session. This over- or under-credited idle cash on entry, exit and weight-change days.
- Borrow-cost conventions remain unchanged.
- Next-close execution, steady-state partial exposure and fully invested/fully short behavior remain unchanged after the correction.

### Reliability and maintainability

- The baseline test suite has strong coverage across strategies, engine accounting, CLI, dashboard, portfolio, forecasting, paper trading and validation.
- SciPy emits one precision-loss warning in rolling performance/degradation tests for numerically identical samples.
- Data cleaning, provider availability, Yahoo revisions and local calendar/holiday coverage remain external limitations.
- Forecast and predictive outputs remain research-only and are not connected to live order decisions.

## Modification

| Area | Change | Reason |
|---|---|---|
| `backtesting/engine.py` | Added an average of old and new idle-cash fractions on next-open sessions. | The prior exposure earned the overnight cash fraction; the post-rebalance exposure earned the intraday fraction. |
| `live/track.py` | Applied the same session split to paper-trading cash yield. | Kept paper-tracking accounting aligned with the backtest engine. |
| `tests/test_cash.py` | Added next-open entry and steady-state cash regressions. | Proved the correction and preserved fully invested/fully short behavior. |
| `tests/test_track.py` | Added paper-tracking rebalance cash regressions. | Prevented paper-tracking and backtest drift. |
| `CHANGELOG.md`, methodology and paper-trading docs | Documented the accounting change and assumptions. | Keep behavior and limitations explicit. |

## Strategy research

No strategy rule or parameter set was changed in this audit. Existing real-data findings show lower or uncertain returns and possible drawdown benefits, but not a robust demonstration of edge. A new rule was not introduced because no valid holdout data and preperiod benchmark were available locally.

## Before/after comparison

The changed behavior affects only the idle-cash component of next-open rebalance sessions. It is not a strategy-return improvement and does not claim higher CAGR or Sharpe.

| Case | Before | After |
|---|---|---|
| Flat-to-flat session | Full new cash fraction | Same average; unchanged |
| Fully invested steady state | 0 cash yield | 0 cash yield |
| Fully short steady state | 0 cash yield; unchanged borrow convention | 0 cash yield; unchanged borrow convention |
| 0 to 100% next-open entry | Final 0% cash fraction applied across the full day | 50% old/0% new fraction averaged for a daily-bar approximation |
| 100% to 0% next-open exit | Final 100% cash fraction applied across the full day | 0% old/100% new fraction averaged |

Fixture regressions cover entry, steady partial exposure, fully invested, fully short and paper-tracking behavior.

## Research limitations

- No reproducible live Yahoo history was available in the audit environment.
- No historical market backtest was promoted as a validation result.
- No final holdout parameter selection was performed.
- No higher profit or risk-adjusted improvement is claimed.
- Real-world cash rates, borrow rates, spreads, taxes and fills remain assumptions unless supplied and labeled.

---

# StockForge 3.0 change summary

## Previous baseline

StockForge 2.2.0 already contained a substantial canonical backtesting and research platform. It included causal next-bar evaluation, OHLC portfolio execution, strategy and portfolio risk controls, forecasting, optimisation, paper trading and basic/advanced dashboards.

The repository audit established that no historical strategy edge was proven, and highlighted point-in-time universes, immutable benchmarks, multiplicity-aware validation and canonical portfolio execution as the most important trust gaps.

## Implemented 3.0 slice

- Added `portfolio.engine_v3.PortfolioEngineV3`, with a frozen `PortfolioEngineConfig`.
- Added target-weight validation for missing assets, partial rows, negative weights, non-finite values and sums above 100%.
- Reused the existing canonical multi-asset OHLC evaluator rather than introducing a parallel order-simulation implementation.
- Added historical VaR and CVaR reporting with explicit method, confidence and horizon.
- Added portfolio-level reconciliation fields for initial/final equity, cash, invested/gross exposure, turnover and transaction costs.
- Added a schema-v3 report marker and engine name to the additive V3 evaluator's report; existing CLI and dashboard flows have not yet switched to this API.
- Added focused synthetic tests for engine output, invalid targets and tail-risk definitions.
- Fixed eager package exports that caused an import cycle when `backtesting.engine` loaded first.
- Excluded the initial zero-return seed observation from portfolio risk statistics, and explicitly report unavailable covariance attribution for short samples or all-cash portfolios.
- Changed empirical tail-risk calculations to loss-positive VaR/CVaR with exact fractional tail weighting and validated confidence/return ranges.
- Made the V3 next-open API consume close-dated target decisions and shift them one matched session before execution; the report records the timing contract and source-target fingerprint.
- Recomputed V3 evaluation fingerprints after adding its report fields.
- Resolved the baseline SciPy warning: the triggered degradation sample had a constant recent error window, so SciPy warned while computing its zero variance. The same Welch statistic and degrees of freedom are now calculated directly for that one-constant-sample case; tests confirm degradation remains detected without the precision warning.

## Fairness and compatibility

- Existing strategy parameters and engine behavior were not changed.
- Existing portfolio allocators and canonical evaluator remain in place.
- The V3 engine is additive and preserves existing APIs.
- Historical VaR/CVaR is descriptive and is not a forecast or guarantee.
- Risk attribution is a context diagnostic using latest weights and historical close returns, not causal realized strategy attribution.

## Remaining before release

- Add point-in-time and immutable benchmark data sources.
- Reconcile all CLI/dashboard result shaping through the V3 public interface.
- Complete multiplicity-aware final-holdout validation.
- Finish dashboard diagnostics and migration documentation.
- Run the full suite and open a PR without merging or publishing.
