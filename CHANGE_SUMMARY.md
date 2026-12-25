# CHANGE_SUMMARY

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
