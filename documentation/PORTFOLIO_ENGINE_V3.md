# Portfolio construction, simulation, and risk

This note documents the portfolio subsystem that exists in StockForge 3.x. It
describes the `portfolio.backtest` close-to-close research simulator and the
canonical OHLC evaluator used by `research.portfolio` and
`PortfolioEngineV3`. They share allocation decisions and reporting primitives,
but their fill and mark conventions are different.

## Architecture

| Component | Responsibility |
|---|---|
| `portfolio.allocation` | Estimates long-only target weights from a trailing return window; applies asset bounds, cash reserves, optional group caps, and covariance optimizers. |
| `portfolio.backtest` | Builds causal rolling allocations, applies scheduled rebalance and portfolio-risk controls, charges turnover costs, marks drifted weights and reports strategy/equal-weight/buy-and-hold streams. |
| `backtesting.execution` | Provides deterministic order fill, liquidity, commission, spread, slippage and impact models with fill audit records. |
| `research.canonical_evaluation` | Simulates OHLC portfolio execution and account equity using dated target-weight instructions. |
| `portfolio.engine_v3` | Validates public target-weight inputs, calls the canonical OHLC evaluator and adds a versioned report, tail risk and ledger reconciliations. |
| `portfolio.risk` | Implements historical portfolio statistics, benchmark-relative metrics, tail estimates, rolling risk and asset covariance attribution. |
| `research.portfolio` | Adapts price data and CLI/dashboard configuration to the shared allocation and canonical execution systems. |

No component submits a broker order. Results are simulations of specified data
and assumptions.

## Allocation methods

`allocate_weights(returns, method=..., ...)` expects a non-empty return
`DataFrame`, one column per asset, and enough complete finite observations.
Returns below -100%, infinite values, duplicate asset names, and materially
invalid covariance matrices are rejected. The estimator never fetches or reads
observations after the supplied history.

| Method | Estimate and assumptions |
|---|---|
| `equal_weight` | Equal scores projected to the feasible bounded allocation. |
| `inverse_volatility` | Scores are proportional to inverse sample standard deviation (`ddof=1`); zero-volatility assets are rejected. |
| `minimum_variance` | Minimizes `w'Σw` with a regularized sample covariance and the configured constraints. |
| `maximum_sharpe` | Maximizes estimated excess mean divided by estimated volatility; the risk-free rate is annual and converted to a daily rate by 252. |
| `risk_parity` | Minimizes squared deviations of normalized covariance risk shares from equal shares. Bounds can prevent exact equality. |
| `risk_budget` | Minimizes squared deviations of normalized covariance risk shares from user-supplied nonnegative risk budgets. Budgets are normalized to sum to one; constraints or covariance structure can prevent exact targets. |
| `momentum` | Uses positive trailing average log return as a cross-sectional score. Non-positive signals receive zero unless minimum-weight constraints require otherwise; when all scores are non-positive the target is entirely cash. This is a simple historical ranking rule, not evidence that momentum persists. |

For risk budgeting, the estimated share for asset `i` is
`w_i (Σw)_i / (w'Σw)` and the objective is the sum of squared deviations from
the normalized user budget. Equal-risk parity uses `1 / number_of_assets` for
each target share. This optimization does not guarantee exact achieved shares
when bounds or group constraints bind.

For optimizer methods, the covariance estimate is sample covariance plus a
small diagonal ridge. Optimization failures are errors rather than silently
accepted estimates. Scores are long-only. Residual weight is cash; the
allocator does not borrow or use leverage.

Volatility targeting is an existing portfolio exposure control rather than an
allocation score: `VolatilityTargetControl` scales the reference book by the
target divided by trailing realized annualized portfolio volatility, subject
to configured scale bounds. It uses prior portfolio returns and is available
through `--vol-target` and the advanced dashboard controls. The target is not a
forecast or a guarantee of realized volatility.

### Constraints and group data

`min_weight` and `max_weight` can be a scalar or a mapping keyed by asset.
`cash_reserve` caps the investable budget at `1 - cash_reserve`; asset caps can
leave additional cash. Optional `asset_groups` must explicitly classify every
selected asset, for example `{"SPY": "Equities", "IEF": "Rates"}`.
`group_limits` maps selected group labels to maximum portfolio weights. Caps
are incorporated into score projection and covariance optimization. A
portfolio whose aggregate caps cannot invest the full nominal budget holds the
remaining amount as cash; minimum weights that conflict with a cap fail.

StockForge does not infer sector, asset class, domicile, or issuer
classifications. Classification and its point-in-time validity are the user's
responsibility. A group cap is only as historically valid as the metadata
provided for that run.

The CLI accepts repeatable assignments:

```bash
python stockforge.py portfolio SPY QQQ IEF \
  --method momentum --lookback 126 --rebalance monthly \
  --asset-group SPY=Equities --asset-group QQQ=Equities \
  --asset-group IEF=Rates \
  --group-limit Equities=0.60 --group-limit Rates=0.50

python stockforge.py portfolio SPY QQQ IEF --method risk_budget \
  --risk-budget SPY=0.40 --risk-budget QQQ=0.35 --risk-budget IEF=0.25
```

In the dashboard, enter comma-separated `asset=group` and `group=weight`
assignments. Leave both fields blank for unconstrained group exposure.

## Causal rolling backtest

`backtest_portfolio` treats each return row as the period ending on that date.
At date `t`, allocation history is selected with `index < t`; that target is
held for the return at `t`. Scheduled rebalances can be daily, weekly, monthly,
quarterly, or yearly. Between scheduled rebalances, weights drift with realized
asset and cash returns. Thus constraints cap target weights when the portfolio
rebalances; realized weights may move outside a cap between rebalances as
prices change. They are restored at the next scheduled or risk-control trade.

Transaction cost is `fee_rate * sum(abs(target_weight - drifted_weight))`.
Cash receives `cash_rate / periods_per_year`. Missing cross-sectional return
rows are excluded rather than filled with synthetic asset returns. The
simulator includes equal-weight and initial-equal-weight buy-and-hold
comparators; both are contextual baselines, not independent evidence of
strategy quality.

The high-level `research.portfolio.evaluate_portfolio_prices` uses the
close-to-close series to choose dated targets, then passes those instructions
to the canonical evaluator for next-open OHLC fills. The target at a close is
not executed at that close. The prior holding earns the overnight move and the
new holding earns the open-to-close move. Optional spread, slippage, commission,
impact and volume constraints are applied in that execution layer. The
return-only rolling simulator is useful for fast allocation comparisons but
cannot separate intraday fills.

## Risk definitions

All risk values below are historical estimates or realized sample summaries;
none is a forecast or capital guarantee.

* **Annualized volatility:** sample standard deviation (`ddof=1`) times the
  square root of observations per year.
* **Historical VaR:** empirical inverted-CDF quantile of one-period losses
  (`-return`). Positive values indicate losses; negative values indicate gains.
* **Historical expected shortfall:** averages exactly the worst
  `1 - confidence` empirical probability mass, fractionally weighting the
  boundary observation. This makes the finite-sample estimator explicit.
* **Normal-parametric VaR / expected shortfall:** uses the sample mean and
  sample standard deviation under an iid normal-return assumption. This can
  materially understate risk for skewed, fat-tailed, or changing return
  distributions. It requires at least two observations.
* **Drawdown:** cumulative compounded wealth relative to the running peak,
  including initial capital as a peak. Drawdown duration counts consecutive
  observations below the previous peak; it is not calendar time.
* **Benchmark beta:** sample covariance of aligned portfolio and benchmark
  returns divided by sample benchmark variance. Zero benchmark variance makes
  beta and alpha unavailable.
* **Tracking error:** sample standard deviation of aligned active returns,
  annualized by the square root of observations per year. Information ratio is
  mean active return divided by active-return standard deviation, annualized
  the same way; it is unavailable when active-return variance is zero.
* **Jensen alpha:** annualized arithmetic mean of portfolio excess return less
  beta times benchmark excess return. It is a historical regression summary,
  not a forecast.
* **Risk contributions:** Euler covariance contributions use
  `w_i (Σw)_i / sqrt(w'Σw)`. Historical close-return covariance and latest
  weights are contextual; they are not a realized decomposition of an
  execution path with changing weights.
* **Rolling risk:** each row uses only the trailing configured window ending on
  that row. Incomplete windows are NaN. Rolling historical VaR and expected
  shortfall are one-observation loss estimates, not multi-period drawdown
  forecasts.

Benchmark metrics use the inner date intersection and require at least two
aligned observations. Benchmark data is not forward-filled by the risk
function. The price adapter and canonical evaluator remain responsible for
their own market-calendar and stale-mark policies.

## Reproducible research boundaries

Select `--start` before inspecting scored outcomes. The lookback history before
that date initializes weights; scored-period returns are not used to choose the
initial allocation. Within the scored interval each allocation only sees
strictly earlier complete observations. This prevents direct look-ahead in
weight estimation, but does not prevent selection bias from repeatedly trying
methods, asset baskets, windows, constraints, or scored dates.

Use the existing chronological validation and experiment tooling for parameter
selection. Preserve a final holdout until configuration and hypotheses are
fixed. The CLI's downloaded Yahoo history and current ticker lists are not
immutable point-in-time universes, and changing provider histories can change
results. The repository does not claim that any allocator is profitable or
superior.

## Public interfaces

```python
from portfolio.allocation import allocate_weights
from portfolio.risk import rolling_risk_metrics, analyze_portfolio
from research.portfolio import evaluate_portfolio_prices

weights = allocate_weights(
    trailing_returns,
    method="momentum",
    min_observations=60,
    asset_groups={"SPY": "Equities", "IEF": "Rates"},
    group_limits={"Equities": 0.60},
)
risk_budget_weights = allocate_weights(
    trailing_returns,
    method="risk_budget",
    risk_budgets={"SPY": 0.6, "IEF": 0.4},
)
rolling = rolling_risk_metrics(daily_portfolio_returns, window=63)
```

`PortfolioEngineV3` remains the target-weight/OHLC public evaluator and keeps
its existing report schema. Historical tail risk is implemented once in
`portfolio.risk` and re-exported by `portfolio.engine_v3` for compatibility.

## Universe and benchmark contracts

When supplied, `PortfolioEngineV3` can validate positive target weights against a
`PointInTimeUniverse` on each decision date. The engine requires verified
membership by default; this validates only the supplied records and does not
prove that a provider's history is complete. Membership intervals and
verification status are described in [POINT_IN_TIME_UNIVERSES.md](POINT_IN_TIME_UNIVERSES.md).

Benchmark inputs may be supplied as a `BenchmarkDataset`, which distinguishes
price-return from total-return data and carries source and verification
metadata. Strict alignment requires benchmark data for every portfolio return
date. Intersection mode is opt-in and returns coverage and excluded-date
diagnostics; metrics describe only the matched sample. No values are filled or
interpolated. See [BENCHMARKS.md](BENCHMARKS.md).

The portfolio CLI and dashboard expose the same `strict` and `intersection`
choice. Strict is the default. Historical scenario reports preserve the selected
policy and benchmark alignment diagnostics in the common report schema described
in [REPORTING_SCHEMA.md](REPORTING_SCHEMA.md).

## Testing and performance

Use synthetic deterministic return streams to verify allocation arithmetic,
group feasibility, lagged target selection, tail estimators, benchmark
alignment and ledger reconciliation. Dashboard tests run the Streamlit app
without requiring live market downloads. A local timing run is useful for
regression comparison, but synthetic runtime is not a market-data performance
claim. No optimization should change execution or return arithmetic without
separate deterministic accounting tests.
