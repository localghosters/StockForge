# Strategy equity curve investigation

The recovered chart defaults below describe the historical figure configuration. They were
subsequently retired because the 100/150/200 lookbacks and 15% volatility target had been selected
using the full 2012–2026 period. Current live and dashboard defaults use the fixed unscaled
50/100/200 baseline instead.

## Scope and reproducibility

The baseline is latest `main` before this change, commit `5c326ede22c50fcb464476b4b6319454b50c7746`
(post-PR #133, 2026-12-25). The dedicated work branch was created from that commit.

The dashboard defaults relevant to Figure 10 are:

| Setting | Value |
|---|---|
| Assets | SPY, QQQ, EFA, TLT, GLD, IEF, EEM, VNQ, DBC |
| Price history / scored period | 2004-01-01 onward / from 2012-01-01 through the latest downloaded date (`END_DATE=None`) |
| Initial capital | $100,000 per independently run ticker |
| Default chart strategy | Trend filter (live defaults), ungated and long-only |
| Trend vote | 100/150/200 sessions |
| Volatility target / rebalance band | 15% annualized / 0.05 |
| Fill / costs / cash yield | Next open / 10 bps commission / 0 bps spread / 0 bps slippage / 0% |
| Shorts | Sidebar toggle defaults on, but this trend-filter signal ignores it and remains long-only |
| Data source | Yahoo Finance through `yfinance`, `auto_adjust=True`; the precise downloaded snapshot is not persisted |

These are repository/widget defaults, not a recovered record of the exact UI state used to
render Figure 10. User-selected widget values and the historical price snapshot are absent.

The repository checkout contains no cached SQLite price database or raw historical ETF
prices; the committed market-data fixtures are tiny synthetic examples. `results/` is
ignored. A Yahoo Finance download was attempted through the release's own provider on
2026-12-25, but the environment could not resolve Yahoo's data hosts. Consequently, the
reported current-period charts cannot be reproduced from the available raw inputs here.
No historical endpoint, trade statistic, or before/after asset result is invented.

The repository does contain [`diagnostics.txt`](../reports/trend_diagnostics/diagnostics.txt),
produced by the trend-diagnostics work at commit `4e15b79`. It summarizes separate
2012–2017 development and 2018–2021 validation
windows using the live trend rule, but does not include the price files or trade/cost logs.
It is useful as prior evidence, not as a replay of the full dashboard period or a
reproduction of the reported 8-of-9 chart pattern. With $100,000 start equity, its recorded
returns imply these endpoints (each cell is end equity; total return; CAGR; maximum
drawdown):

| Asset | Development: strategy | Development: buy & hold | Validation: strategy | Validation: buy & hold |
|---|---|---|---|---|
| SPY | $175,359.83; +75.36%; 9.83%; -14.24% | $236,829.45; +136.83%; 15.49%; -13.02% | $139,063.06; +39.06%; 8.59%; -15.22% | $190,756.22; +90.76%; 17.52%; -33.72% |
| QQQ | $181,442.23; +81.44%; 10.46%; -20.30% | $293,607.48; +193.61%; 19.71%; -16.10% | $142,470.84; +42.47%; 9.25%; -18.62% | $262,442.76; +162.44%; 27.28%; -28.56% |
| EFA | $121,485.49; +21.49%; 3.30%; -23.80% | $166,179.59; +66.18%; 8.85%; -23.11% | $106,766.01; +6.77%; 1.65%; -18.07% | $126,116.59; +26.12%; 5.97%; -34.19% |
| TLT | $107,075.96; +7.08%; 1.15%; -21.43% | $124,423.89; +24.42%; 3.72%; -20.66% | $119,538.79; +19.54%; 4.56%; -11.90% | $126,558.89; +26.56%; 6.07%; -21.34% |
| GLD | $79,989.46; -20.01%; -3.66%; -26.11% | $79,474.60; -20.53%; -3.76%; -42.11% | $103,353.15; +3.35%; 0.83%; -26.74% | $138,261.22; +38.26%; 8.44%; -18.77% |
| IEF | $98,982.06; -1.02%; -0.17%; -9.97% | $112,249.12; +12.25%; 1.95%; -9.08% | $114,696.46; +14.70%; 3.49%; -5.67% | $116,019.74; +16.02%; 3.78%; -7.81% |
| EEM | $112,278.57; +12.28%; 1.95%; -20.58% | $137,580.29; +37.58%; 5.47%; -36.05% | $105,114.47; +5.11%; 1.25%; -18.92% | $112,908.09; +12.91%; 3.08%; -38.20% |
| VNQ | $114,696.54; +14.70%; 2.32%; -20.92% | $182,574.73; +82.57%; 10.58%; -17.97% | $133,346.67; +33.35%; 7.46%; -21.22% | $162,399.33; +62.40%; 12.89%; -42.40% |
| DBC | $88,888.09; -11.11%; -1.95%; -23.32% | $60,099.72; -39.90%; -8.15%; -60.11% | $113,749.90; +13.75%; 3.27%; -28.14% | $128,760.43; +28.76%; 6.52%; -41.71% |

Those stored windows show the strategy below $100,000 for 3 of 9 assets in development and
0 of 9 in validation, not 8 of 9. They also show strategy returns below buy & hold for most
assets despite the lower exposure. They do not establish what happened in the unprovided
full-period dataset. The stored table has no trade count, win rate, turnover, cash-time, or
transaction-cost breakdown, and cannot establish strategy/benchmark coverage for a newer
evaluation.

## Findings

**No accounting or chart-normalization defect explaining the reported pattern was confirmed.**
The historical default was a fractional long-only trend vote, scaled down further by
volatility targeting. It was selected after inspecting the full 2012–2026 period and held
less than 100% exposure, so low absolute returns and Buy & Hold underperformance are
consistent with its design. Negative performance alone is not evidence that signals should
be reversed.

The audited data-to-chart path is:

| Stage | Code | Finding |
|---|---|---|
| Price source and adjustment | `data/providers.py`, `data/fetch.py` | Yahoo prices use `auto_adjust=True`; strategy and per-asset buy & hold receive the same adjusted OHLC series. Data may be revised by the provider. |
| Validation | `data/validate.py` | Confirmed look-ahead issue fixed here: reverted-price windows used up to five future observations to delete earlier rows; invalid opens were replaced with the same day's close. |
| Default signal | `strategies/trend_filter.py`, `dashboard.py` | Close-based moving-average votes, volatility targeting and band; default dashboard selection is ungated and long-only. |
| Timing and positions | `backtesting/pipeline.py`, `backtesting/engine.py` | Signal is shifted one row and executed at the next open. Prior exposure earns the overnight move; the new exposure earns the intraday move. No signal-bar return or future close is used for the normal next-open path. |
| Returns, costs and equity | `backtesting/engine.py`, `backtesting/execution.py` | Returns are compounded. The dashboard supplies one 10-bps commission model; the engine disables the legacy fee when that model is present, avoiding double charge. |
| Benchmark and reporting | `backtesting/engine.py`, `portfolio/metrics.py`, `research/canonical_evaluation.py` | Buy & hold is generated from the same ticker prices, start capital, scored dates and fill model. It is fully invested, while strategy exposure varies. |
| Plotting | `dashboard.py`, `visualisation/overview.py` | Detail chart plots dollar equity against dollar buy & hold. Multi-asset overview rebases each strategy series to 100 and labels it accordingly; it does not select a different ticker's equity data. |

No evidence was found in these paths of inverted signal interpretation, unintended
shorting/leverage in the default rule, a return-compounding error, benchmark date
misalignment for the per-asset chart, or a display-only endpoint change. Corporate-action
history and live Yahoo revisions cannot be independently checked without the missing raw
dataset and provider provenance.

The separately committed trend-diagnostics snapshot confirms the prior rule's return deficit
was not solely a comparison against fully invested Buy & Hold: its average exposure-matched
constant benchmark also had higher mean CAGR in both stored periods. That benchmark was
computed using each scored period's own average exposure, so it is descriptive and not a
causal or tradable baseline. New diagnostics instead freeze development-period exposure.

## Confirmed fix

Two data-preparation behaviors could make historical backtests use prices unavailable at
the simulated decision time:

1. A zero/missing open was substituted with that day's close, although a next-open fill
   cannot know that close in advance.
2. A large move was removed only after observing that it reverted within five future
   sessions. A real fast crash/recovery could therefore be erased from history, and
   indicators could be recalculated on the altered series.

The validator now drops rows with missing, non-finite or non-positive opens and emits a
warning. It identifies possible reverted spikes for review but retains the rows. This is a
point-in-time consistency fix; there is no evidence it caused the reported equity curves.
If an apparent provider error is found, it must be resolved against an independent
authoritative source rather than guessed from its later path.

No strategy, execution-return, benchmark, cost, or chart calculation was changed. Since raw
historical inputs are unavailable, the effect of the validator change on the nine full
historical curves is unknown; no historical before/after comparison is claimed.

## Deterministic calculation checks

Focused tests now cover rising and falling long exposure, flat prices with no trades,
buy-and-hold-equivalent exposure including overnight gaps, short-only exposure, zero versus
nonzero fees, initial equity normalization, and return compounding. Expected synthetic
endpoints are $121,000 for a continuously invested 21% rising price path, $81,000 for its
falling counterpart, $100,000 for flat/no-trade data, $121,000 for a 1x short during the
falling path, and $99,000 after sequential +10% and -10% returns. A 1% entry fee on the
rising path records $1,000 in costs and ends at $119,900, versus $121,000 without costs.
These are arithmetic tests, not historical performance claims.

Focused engine, validator, pipeline, overview and provider tests: 46 passed, 3 skipped. The
skipped tests require Streamlit, which is not installed in the isolated test environment.
No full historical backtest, full-suite test run, dashboard screenshot comparison, or
remote validation run was possible from the available data/network conditions.

## Independent integrity repair

The repair branch adds a separate reconciliation module that independently reconstructs
the strategy and gross equity curves from daily return series, compares net return
components, reconstructs the configured Buy & Hold fill timing, validates data and
execution-cost audit totals, and rejects tampered or internally inconsistent results.
Verified canonical reports now expose these checks under `integrity`. The dashboard's
existing per-asset failure handling reports rejected backtests as skipped assets instead
of presenting them as valid curves.

Direct backtests also now reject duplicate and unsorted dates, and OHLC validation rejects
internally inconsistent open/high/low/close rows instead of passing them into accounting.
One deterministic manifest at `tests/fixtures/synthetic_equity_manifest.json` records the
synthetic stress-test setup and explicitly distinguishes it from historical data.
It does not create or claim any market-history provenance.

The separate reconciliation suite has 100 deterministic randomized accounting cases plus
tampered-equity, OHLC, duplicate-date, unsorted-date, rising, falling, flat, short,
no-trade and cost regressions. The full suite passes with 495 tests.

## Second-pass review hardening

The independent second review found and corrected three implementation gaps:

1. Positional indexes are no longer converted into invented business dates. Direct
   position-only close/next-open simulations remain supported, but the result explicitly
   identifies itself as positional and canonical historical reports still require a genuine
   `DatetimeIndex`. String indexes are rejected.
2. Transaction-cost reconciliation now distinguishes `passed`, `failed`, `unavailable` and
   `not_applicable`. Missing/empty execution audits are unavailable rather than passed;
   legacy fees and execution-cost audits are checked against the reported dollar costs.
3. Accounting now independently reconstructs daily gross P&L from previous/current positions
   and open/close session prices, independently reconstructing next-open and close-fill timing,
   cash and borrow effects, and executed cost deductions. Buy & Hold also has dedicated
   first-entry and subsequent-session timing checks.

The dashboard now partitions a multi-asset run into verified successes and explicit failures:
failed assets are reported by ticker and reason, excluded from aggregate/curve results, and
do not prevent unrelated valid assets from completing.

Follow-up status propagation ensures a failed reconciliation makes the enclosing integrity
status `failed`, while missing execution audits remain `unavailable` and checks with no
applicable trades remain `not_applicable`. Only `verified` results are collected: dashboard
collection also rejects a non-verified canonical report, preventing invalid runs from
appearing in performance tables or charts.

The full suite passes 504 tests after these additions. External historical OHLCV remains
unavailable, so no historical 8-of-9 before/after result is claimed.

## Remaining limitations

- The 8-of-9 current-period result remains unreproduced and unattributed until the exact
  nine OHLCV datasets (including retrieval times/adjustment metadata), UI selections and
  cached values are available.
- Per-asset trade count, win rate, turnover, total cost, long/short exposure, time in cash
  and current strategy/benchmark observation coverage require those daily inputs.
- Yahoo auto-adjusted price histories are mutable; an immutable dataset manifest and
  source files are needed for a repeatable historical comparison.
- A one-asset Buy & Hold curve is a price-series opportunity-cost reference, not a
  risk-matched benchmark or a diversified nine-asset portfolio result.
