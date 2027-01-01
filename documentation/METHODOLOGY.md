# Methodology: evaluating strategies without fooling yourself

Most backtests that look good are wrong. This page explains how StockForge tries not to
be, the protocol to follow before trusting a result, and a log of what has been tried.

## Principles built into the code

| Risk | What StockForge does |
|---|---|
| **Lookahead bias** | Indicators use only past data. Volatility rank is a rolling window. Channels use `.shift(1)`. A signal known at today's close is held from the *next* bar (`position = signal.shift(1)`). |
| **Signal/fill timing** | Signals use information available through a bar's close. `fill="close"` executes at the next available close; `fill="next_open"` executes at the next open. Neither fill uses the signal bar's close as its execution price. |
| **Ignoring costs** | Fees are charged on turnover (a long→short flip pays twice), shorts pay borrow. Stress the fee rate (10 bps vs 30 bps) to see how fragile a result is. |
| **Warm-up leakage** | Data before `EVAL_START` only warms indicators up; only the scored period counts. |
| **Bad data** | `data/validate.py` drops rows with unusable OHLC prices and reports them. It flags large moves that later revert, but retains those rows: using a future reversion to rewrite historical prices would leak information. Read `[data]` warnings and check suspicious prints against an independent source before interpreting results. |
| **Idle cash** | `cash_rate` credits the uninvested part of the portfolio with a yield (default 0). Whenever it is set, Sharpe is measured **in excess of it** (for the strategy and buy & hold alike); otherwise a mostly-cash strategy would look good purely from interest. Buy & hold is always fully invested. |
| **Luck** | `sharpe_ci`, `random_timing_test` and `sharpe_diff_ci` in `portfolio/robustness.py` (see below). |
| **Portfolio lookahead** | Portfolio targets are estimated from return rows strictly before the row where they are applied. Price series use the union of observed dates and carry a prior close on non-observation dates; price gaps longer than 10 calendar days are rejected. |
| **Portfolio trading costs** | Rebalances trade against drifted holdings and charge the configured fee on the sum of absolute risky-weight changes. Equal weight is rebalanced at the selected frequency; buy & hold is initialized equal-weighted and then allowed to drift. |

For next-open fills, the session-level cash yield now averages the old and new
uninvested-weight fractions because the old exposure remains in place overnight and the
new exposure takes effect at the open. This is an accounting approximation for a daily
bar and does not invent intraday cash timing. Close-fill and steady-state partial-exposure
cash accounting remain unchanged.

## Evaluation protocol

Follow this order before believing a result:

1. **Decide the idea and its parameters before looking at results.** Prefer conventional, documented parameters over fitted ones. Every variant you try raises the chance of a lucky winner.
2. **Test on a long history** (the robustness script uses ~20 years), not one stock over a few years.
3. **Test across many assets,** ideally diversified asset classes rather than hand-picked winners. Single stocks chosen with hindsight are survivor-biased.
4. **Split time into a tune period and a check period.** Choose settings on the first, report only the second. `research/strategy_tuning.py` uses data through 2011 for parameter selection, then checks candidates on the later scorecard period.
5. **Use realistic fills and costs.** Report `next_open`, and re-run at a higher fee.
6. **Compare against baselines:** buy & hold, and a simple rule such as "close above the 200-day average". If a complicated strategy can't beat a one-line rule, use the one-line rule.
7. **Run the luck tests** (below). A good-looking Sharpe whose confidence interval includes 0 is not evidence.
8. **Look at drawdown and exposure, not just return.** A strategy that is invested 24% of the time can't be judged on the same terms as buy & hold.
9. **Paper trade** (see [PAPER_TRADING.md](PAPER_TRADING.md)) before risking real money.

## Portfolio construction and risk

The portfolio research CLI and dashboard require strict benchmark coverage by
default for benchmark-relative results. `--benchmark-alignment intersection`
is an explicit alternative that reports matched-date coverage and excluded
observations; it must not be interpreted as a full-period comparison. See
[benchmark contracts](BENCHMARKS.md) and [historical scenario validation](HISTORICAL_VALIDATION.md).

Point-in-time membership is only as reliable as its supplied source. The
universe API validates intervals and checks decision-date membership but does
not infer constituents from present-day symbols or manufacture delisting
returns. Review [the point-in-time universe contract](POINT_IN_TIME_UNIVERSES.md)
before making historical-universe claims.

`portfolio.allocation.allocate_weights()` supports equal weight, inverse volatility,
minimum variance, maximum Sharpe and equal-risk-contribution (risk parity). All are
long-only. Bounds are checked per asset and outputs are normalized to the largest
feasible risky allocation; `cash_reserve` can reserve cash explicitly, and if the sum of
asset maximums is below the remaining budget the extra is also cash. Infeasible constraints
are rejected rather than silently relaxed.

- **Equal weight** divides the feasible allocation evenly, then respects per-asset bounds.
- **Inverse volatility** allocates proportional to inverse sample standard deviation over
  the trailing complete observations; a zero-volatility estimate is rejected because
  inverse volatility is undefined.
- **Minimum variance** minimizes `w' Σ w` with constrained SLSQP, using sample covariance
  and a small diagonal ridge for singular or nearly singular matrices. A zero-volatility
  asset is rejected rather than being mistaken for riskless cash.
- **Maximum Sharpe** maximizes `(μ' w - cash_rate / 252) / sqrt(w' Σ w)` with constrained
  SLSQP from several deterministic starting allocations. `μ` is the arithmetic mean of
  the trailing daily returns; the method errors if no asset's estimated return is above
  the configured flat cash rate, or if a zero-volatility asset has positive estimated
  excess return. This estimate is particularly noisy and can overfit.
- **Risk parity** minimizes the squared deviation of each asset's share of portfolio
  variance from equal contributions, subject to the same bounds. If the estimated
  covariance does not support positive contributions for all assets, or an asset has
  zero estimated volatility, it errors rather than reporting misleading parity.

The return-only backtest makes a decision at the previous period's close using only
history through that close, then applies the target to the next indexed close-to-close
return. It cannot model next-open execution, spreads, market impact or intraday price
paths. Turnover is `sum(abs(target weight - drifted weight))` over risky assets; the fee
is charged per traded notional at each rebalance. Residual cash earns a flat annual rate.
The equal-weight benchmark uses the same rebalance schedule and costs. Buy & hold starts
equal-weighted at the scored period and incurs initial transaction costs, then drifts
without further trades.

Price-to-return conversion aligns adjusted close series to the union of observation dates.
When an asset has no close on a date (for example a market holiday), its prior close is a
stale mark; gaps or trailing stale periods longer than 10 calendar days are rejected.
This assumes shorter gaps are market closures rather than feed failures, so inspect the
source data. For callers supplying
returns directly, rows missing any asset return are excluded and all benchmarks share the
same observations. Performance and risk calculations are historical descriptions, not
forecasts: annualized volatility uses sample standard deviation, drawdown includes initial
capital as a peak, Sharpe and Sortino use the configured cash rate, Calmar divides CAGR
by absolute maximum drawdown, and risk contributions use sample covariance at the latest
available trailing window (percent shares are undefined for a zero-risk all-cash portfolio).
Asset return means/covariances may be unstable, correlation
does not imply diversification in a crisis, and no optimized allocation is evidence of
future superiority.

## Predictive modelling

`research.predictive.make_features()` and `make_targets()` create lagged, rolling and
historical-only observations. Features include lagged returns, rolling means and volatility,
lagged momentum, prior ATR and lagged volume/change values. Targets are future horizon
returns, direction classes or realized volatility. The target and horizon shift are explicit;
contemporaneous and future values are never included in features.

`walk_forward_evaluate()` fits preprocessing and models only inside each chronological
training fold and scores later test observations. It supports expanding or fixed-window
walk-forward splits, Ridge regression, Logistic direction classification and baseline-style
metric comparison. Models require complete finite observations; insufficient history and
missing target classes are rejected rather than silently imputed or reported as successful.
No random train/test split is used.

Reported metrics are MAE/RMSE for regression, and accuracy, balanced accuracy, log loss and
Brier score for classification. Fold results are retained rather than replaced by an aggregate
only. The system does not claim that a high historical score predicts future profits, and it
does not add model forecasts to live signals automatically.

## Profit-activated trailing stops

`portfolio.stops.ProfitActivatedStopConfig` defines the profit activation threshold and
trailing methodology. A position starts inactive. Once the favorable mark is at or above
`entry * (1 + activation_threshold)`, the stop activates. Fixed trailing sets the level to
`highest_favorable_mark * (1 - distance)`. ATR trailing estimates
`ATR(previous bars) * multiplier / prior close`; rolling-volatility trailing estimates
prior trailing volatility * multiplier. Adaptive methods use observations before the current
decision bar and clip to configured minimum/maximum distances.

After activation, the stop level never decreases for a long position. Close-only simulation
checks closes and reports `close_trigger`; it cannot establish exact intraday fills or
overnight gap order. OHLC simulation checks activation highs, intraday lows and open gaps.
A gap through the stop exits at the opening price in the conservative gap policy implemented
by the state machine, not an assumed exact trigger fill. If one bar could both activate and
trigger and event order is unknown, the engine records `ambiguous_bar` instead of inventing
a fill sequence.

Stop controls are simulation features, not guarantees that loss is eliminated or that a result
can be replicated. Stop parameters must be selected outside the reported test period.

## Phase 3 validation and execution

`research.validation` separates chronological strategy parameters, validation and test
periods. Parameters are chosen only from validation data; test folds remain untouched
until the final fold evaluation. Block-bootstrap confidence intervals preserve local
time-series dependence only when the chosen block size is plausible, and the paired
comparison is descriptive rather than a guaranteed significance test.

`backtesting.execution` makes commission, fixed/percentage fees, spread, slippage and
impact assumptions explicit. Spread, slippage and market impact adjust the simulated fill
price once; `transaction_cost()` reports commission/fixed/minimum fees only. Backtests
deduct the commission and the adverse difference between reference and fill prices once.
When `execution_cost` is supplied to `run_backtest`, set the legacy `fee_rate=0`; mixing a
nonzero legacy rate with the explicit model is rejected rather than silently combining or
discarding costs. Partial fills incur costs only on the executed quantity, and reported
turnover is the actual position change; execution audits retain requested and filled
quantities and notionals separately. Strategy result frames expose
`gross_strategy_return` before transaction and borrow costs, `transaction_cost` in
currency units, `borrow` as a return fraction, `strategy_return` after those costs, and
separate gross and net equity curves. Cost amounts are sized from current marked equity;
partial fills charge only the executed amount.

`LiquidityConstraints` can impose participation, volume,
maximum-order and partial-fill limits. Volume is only available when the input data
contains it; missing volume produces a rejection or a clearly disclosed unavailable
assumption. Audit records distinguish requested quantity and price from simulated fill
quantity and price, costs, rejection reason and remaining quantity.

`block_bootstrap()` uses fixed-size circular moving blocks with wraparound; it is not a
stationary bootstrap. The Deflated Sharpe helper reports an approximate probability that
the observed annualized Sharpe exceeds a trial-adjusted null, based on a normal-order
statistic approximation and return-derived Sharpe uncertainty. It assumes independent,
approximately normal trial errors and an accurate count of all trials, and does not
correct leakage, dependent experiments or misspecified research choices. It is descriptive,
not a calibrated p-value.

Persistent paper accounts use SQLite and retain account configuration, orders, fills,
transactions and equity snapshots across restarts. Market/limit/stop simulation is
paper-only. Configured spread, slippage, commissions and liquidity limits affect simulated
fills. Reprocessing an already-filled order against the same timestamp does not consume
the same simulated liquidity twice. It does not model real exchange matching, broker
routing or guaranteed fills.

## Strategy research and optimisation

`optimisation/` formalises parameter research without replacing the backtest engine or validation helpers.

**Chronology and leakage.** An experiment reserves a chronological final test period (explicit start date or fraction). Within the earlier research period, parameter candidates are scored on sequential validation windows (`validation_size`, `embargo`, expanding or rolling history). Each evaluation builds the strategy signal from prices truncated at that window's end, so later observations cannot enter indicators. The parameter configuration is chosen only from validation-fold scores. The final test period is evaluated once after selection. The nested `walk_forward` algorithm additionally creates outer folds inside the research period, re-selects parameters on each outer validation window and scores the later outer test window. Final-test data are never passed to selection code. Tests alter final-test prices and verify identical selection and validation results.

**Objectives and Pareto analysis.** Every trial records raw metrics: Sharpe (existing `portfolio.metrics.sharpe_ratio`), Sortino, Calmar, total and annual return, maximum drawdown, volatility, turnover, transaction cost, exposure, concentration (mean squared absolute position) and `robustness` (worst validation-fold/asset Sharpe, populated by the chronological evaluator). An objective has a direction, weight and optional hard bounds. The scalar score is the weighted sum of direction-signed raw metrics divided by total weight, so it is not hidden behind normalisation. Hard-bound violations make a trial infeasible; it stays in the results with its violations and no score. Pareto dominance is strict: a trial dominates another only if it is at least as good on every objective and strictly better on one; equal vectors are both kept. Infeasible trials are excluded from the front.

**Search algorithms.** Grid search enumerates all combinations and fails clearly if valid combinations exceed the budget. Random search is seeded and deduplicated by a canonical JSON key. Bayesian optimisation uses a fixed-length-scale Gaussian process on [0, 1]-normalised mixed parameters with expected improvement over a deterministic candidate pool; it adds no dependency beyond numpy/scipy. Walk-forward-aware optimisation combines candidate search with nested outer validation/test folds. Patience-based early stopping (random, Bayesian and walk-forward algorithms) is a computational heuristic, not a statistical significance test. Invalid parameter values and constraint violations are rejected explicitly; duplicate configurations are never evaluated twice; expected strategy/backtest errors are recorded on the trial and other trials continue.

**Robustness.** Parameter sensitivity moves each selected parameter to adjacent allowed values and scores on the validation folds. Transaction-cost sensitivity scales `fee_rate`; slippage sensitivity builds `ExecutionCostModel` assumptions through the existing engine. Both run on the final test period to show assumption sensitivity descriptively (they do not change the selection). Market-period comparison splits the final test period by calendar year (or halves when shorter). Cross-asset consistency and validation-to-test degradation are reported without thresholds that would hide declines. Bootstrap Sharpe intervals reuse `research.validation.bootstrap_sharpe_ci`. The equal-weight portfolio context reuses `portfolio.risk.analyze_portfolio` and reports correlation and risk contributions. These are descriptive historical analyses.

**Persistence and reproducibility.** Experiments store configuration JSON, canonical config hash, random seed, objective definitions, dataset fingerprint, periods, selected parameters, validation and test metrics, fold metrics, trial records, errors, warnings and software versions in SQLite. The fingerprint covers the supplied dates, columns, dtypes and values (including OHLCV inputs), not just closes. Raw prices are not duplicated. `ExperimentStore.compare_experiments` rejects comparisons across different fingerprints, asset sets or test periods unless explicitly allowed. `reproduce_experiment` reloads the configuration and reruns it.

**Limitations.** Results are historical simulations, not forecasts. Validation windows can still be overfit; a held-out test is one sample. The Bayesian surrogate is deliberately small. Portfolio context is an equal-weight average of strategy returns rather than a full portfolio optimiser. Transaction-cost sensitivity treats `fee_rate` as a proportional commission when comparing with existing execution-cost models. No experiment places orders or promotes a strategy automatically.

## Quantitative intelligence and forecasting

**Targets and conversions.** `research.predictive.make_targets` defines four targets: `return = close[t+h]/close[t] - 1`, `direction = 1(close[t+h] > close[t])`, `price = close[t+h]`, and `volatility` as forward return dispersion (absolute one-day return for `h=1`, sample standard deviation of the next `h` daily returns otherwise), with the final `h` rows unlabeled. A return forecast converts to a price using `predicted_price = last_close * (1 + predicted_return)`; a price forecast converts to a return using `predicted_return = predicted_price / last_close - 1`. Return and price forecasts are therefore distinct outputs with explicit conversions.

**Models.** Existing Ridge (`fit_ridge`) and L2 Logistic (`fit_logistic`) implementations are reused; linear OLS mirrors Ridge with no penalty. The random forest and gradient boosting models are deterministic numpy implementations: bootstrap or shallow trees with seeded RNG, fixed candidate thresholds and explicit feature subsampling. Random forest classification averages binary tree means; gradient boosting classification fits logistic residuals from a prevalence logit and squares-error residuals for regression. All preprocessing (linear/logistic standardisation and tree medians) is fit on supplied training rows only. Tree feature importance is normalised impurity gain and is labelled as such.

**Chronology and leakage.** Every model evaluation uses the existing `walk_forward_splits` purged, embargoed walk-forward folds with expanding windows. The embargo must be at least the forecast horizon so training labels never overlap the test window. In `generate_forecast`, features are built on the full historical price frame using only rolling/backward indicators, the model is fit on complete labelled rows, and the latest feature row at the last price date is predicted. The recorded `information_cutoff` equals that date. The final model uses historical labels whose outcomes were known at the cutoff; no future bar enters features, targets, calibration or interval quantiles. Final-test labels from evaluation are not used to select ensemble weights: `walk_forward_ensemble_evaluate` creates a trailing inner validation window inside each training fold, separates it from inner training by the horizon, computes inverse-error weights from inner validation only, then refits on the full training fold for the outer test rows. Tests perturb the last fold's labels and verify identical fold weights.

**Calibration and uncertainty.** Baseline metrics are computed in every fold alongside each model (train-mean/zero or prevalence baselines). Classification calibration curves use equal-width bins with expected calibration error, Brier score and clipped log loss. Platt scaling is a one-dimensional logistic fit on chronological out-of-sample validation probabilities (never on the final test fold); if validation has only one class, calibration is skipped. Regression intervals are empirical residual quantiles at `(1-coverage)/2` from out-of-sample validation residuals, added to the point prediction. These quantify historical error, not a guarantee or a normal-theory confidence statement. Probability calibration describes reliability on validation data and is distinct from statistical certainty.

**Ensembles.** `combine_predictions` supports mean, median and validation-weighted mean. `validation_weights` uses inverse validation error to a configurable power with optional weight capping and renormalisation. `disagreement_summary` reports per-observation and aggregate cross-model dispersion. Model comparison runs all models on identical folds and ranks transparently by RMSE (regression) or Brier score (direction).

**Forecast tracking.** `ForecastStore` uses a separate SQLite table `forecast_predictions`. A record stores prediction ID, asset, model and model version hash, target, horizon, prediction/information timestamps, predicted value/probability/price, interval bounds, status, features, configuration/validation metadata and outcome fields. `evaluate_pending` requires the cutoff date to exist in supplied prices and reads closes strictly after it at position `cutoff + horizon`; predictions without enough later bars stay pending. Actuals replicate `make_targets`: simple return, binary direction, future close, absolute return for one-day volatility or sample standard deviation of the next `h` daily returns. Summary metrics reuse existing `classification_metrics` and `regression_metrics`, with interval coverage computed only for records that carry bounds. This table is separate from paper-trading tables.

**Market intelligence.** `classify_market_regimes` reuses `strategies.indicators.adx` and `vol_rank` with the existing TREND/RANGE/CRISIS/NEUTRAL/WARMUP convention, adds trend direction from a 200-day mean, a rolling volatility percentile (`high` >= 0.8, `low` <= 0.2) and transition flags when regime or volatility regime changes. `regime_summary` reports counts, transitions, latest values and an explicit note that labels are descriptive. Realized volatility is sample standard deviation times sqrt(252); rolling volatility uses the same annualisation; volatility clustering reports autocorrelation of returns and squared returns; EWMA volatility follows the RiskMetrics recursion `var_t = lambda*var_{t-1} + (1-lambda)*r_t^2` seeded with the first squared return. Cross-asset functions inner-align simple returns on common dates, then compute Pearson correlations, rolling correlations, beta as sample covariance/variance and relative cumulative performance over a trailing window. Missing dates reduce the aligned sample; non-finite prices are rejected. `market_condition_summary` reuses `data.validate.data_quality_report`, reports recent returns, trend, volatility, regime, correlation context, optional benchmark comparison and optional forecast summary, and always includes warnings and a disclaimer.

**Portfolio intelligence.** `scenario_analysis` applies fractional shocks to long-only risky weights; cash earns zero; value change and return are weight-weighted sums; after-shock weights and HHI are recomputed from post-shock values; drawdown is the negative portfolio return when negative. `stress_test` runs documented additive shock scenarios, a volatility shock (covariance scaled by multiplier squared), a correlation spike (correlations moved linearly toward one with volatilities unchanged), historical windows (buy-and-hold asset cumulative returns) and a largest-holding shock. Failed scenario definitions are recorded individually without aborting others. `worst_historical_window` selects the rolling window with the lowest weighted asset cumulative return and reports it as a buy-and-hold scenario with starting weights. `risk_decomposition` computes annualised sample covariance (`cov * 252`), portfolio volatility `sqrt(w'Σw)`, Euler component contributions `w_i (Σw)_i / σ` that sum to σ, marginal contributions `(Σw)_i/σ`, correlation with portfolio, standalone volatility `w_i σ_i`, correlation adjustment `component - standalone`, concentration HHI and cash weight, and reuses `portfolio.risk.risk_contributions` and `analyze_portfolio` for the 252-day tail. `suggest_rebalance` caps target weights at `max_weight` with proportional redistribution proportional to desired under-cap weights (iterating until excess is allocated or all remaining assets are capped, with any remainder as cash), skips trades below `min_trade_fraction`, computes turnover as the sum of absolute risky weight changes, estimates cost as `turnover * fee_rate * portfolio_value`, reports trade-offs and optional before/after risk, and never executes.

**Explainability and monitoring.** Coefficient importance reports standardised coefficients from ridge/linear/logistic models. Permutation importance shuffles one feature at a time on caller-supplied rows and reports the mean change in RMSE or log loss with seeded repeats and caveats. Tree impurity importance is normalised gain. `explain_prediction` performs local feature ablation: each feature is replaced by a training median or supplied baseline and the change in prediction is reported with direction, uncertainty, historical performance, model version and limitations; contributions are additive only for linear models and describe sensitivity, not causation. `rolling_performance` computes rolling MAE/RMSE/bias or Brier/log-loss/accuracy. `performance_degradation_test` compares recent absolute errors against earlier errors with a one-sided Welch test and requires both `p < alpha` and a relative increase above the effect threshold. `calibration_degradation` compares Brier/log-loss/ECE between first and second halves; `distribution_shift` combines PSI (reference-decile bins) with a two-sample KS test and alerts only when both thresholds are crossed; `feature_drift` applies this per feature. `monitor_model` orders evaluated records chronologically, computes rolling metrics, degradation alerts, calibration degradation for classification, prediction-distribution shift between earlier and later observations and optional feature drift. Reports reuse these outputs and state limitations plus a disclaimer.

**Limitations.** No model reliably predicts future prices; validation metrics are historical. Tree ensembles are deliberately small and deterministic, not tuned for maximum accuracy. Platt scaling and empirical intervals are only as good as the validation sample. Feature importance and ablation can mislead with collinear features and do not establish causation. Monitoring tests can miss gradual drift or produce occasional false alarms; effect thresholds reduce noisy alerts but are not proof of failure. Regime labels use simple indicator rules and do not forecast transitions. Stress scenarios, covariance-based risk and rebalancing suggestions rely on documented assumptions and historical covariance; they do not model liquidity, taxes or market impact beyond configured cost rates. No forecasting or intelligence command places orders or promotes strategies automatically.

## Additional reusable risk controls

`portfolio.risk_controls` provides position and gross/net exposure limits, drawdown
warning/reduction/reactivation, daily/weekly/monthly loss locks, volatility targeting,
concentration metrics and deterministic additive stress scenarios. Controls use historical
observations and reject invalid or unstable inputs. Loss thresholds suspend simulated
exposure and require explicit reset behavior when configured. Stress results disclose that
shocks are assumptions rather than forecasts.

## The luck tests

- **`sharpe_ci(returns)`:** block-bootstrap 95% interval for the annualised Sharpe ratio. If it includes 0, you can't tell the strategy from zero. With about 4 years of data the interval is roughly ±0.5 wide, so a Sharpe of 1.0 is hard to distinguish from 0.
- **`random_timing_test(result, fee)`:** keeps your exposure, holding periods and trade count, but circularly shifts the positions against the returns. The same shifts also test the drawdown: `p_drawdown` is the share of random timings whose worst drawdown was at least as shallow as the real one, so a small value means the drawdown reduction is unlikely to be luck. If the actual Sharpe sits inside the shifted distribution (high p-value), the timing added nothing; the return came from simply being invested. A p-value below about 0.10 is the minimum to be interested.
- **`sharpe_diff_ci(a, b)`:** paired bootstrap of Sharpe(a) − Sharpe(b) on the same dates. If the interval includes 0, the strategy's risk-adjusted return is not provably different from buy & hold. What it may still buy you is a smaller drawdown.

Multiple testing applies: with 14 tickers, one or two will look "significant" by chance alone.

## The scorecard

`python stockforge.py scorecard` is a quick screen: six pass or fail checks on one strategy over a list of stocks (Sharpe at least 1.0, bootstrap low estimate above 0, at least 100 trades, random-timing p below 0.15 during development (0.05 is the final goal), two thirds of years positive, Sharpe above 0 with costs doubled). The random-timing baseline shifts each stock's real position path in time, so exposure, holding periods and trade count match, and it scores the shifted paths with the same next-open timing and fees as the real backtest. p uses the add-one correction over 2,000 shifts, so it is never zero. It builds on the same tools as the protocol above (next-open fills, a cost stress, the bootstrap, random timing) but answers a narrower question: *does this strategy show an absolute edge?*

Each asset starts with an equal share of capital; the sleeve weights then drift, with no
periodic basket rebalance or associated rebalance costs. The aggregate return is computed
from those compounded sleeve equity curves. Buy-and-hold is evaluated through the same
next-open engine with the same commission assumption, and short borrow is included in
both the strategy and random-timing returns. The stress check doubles both commission and
short-borrow costs. Per-asset Sharpe, CAGR, drawdown, exposure,
turnover and cost-stressed Sharpe are shown alongside the aggregate score. Annual returns
in the scorecard are geometric CAGRs, and Sharpe uses sample standard deviation to match
the main performance metrics.

How it relates to the protocol:
- The thresholds are heuristics, not statistics. **QUALIFIES means worth paper trading, not will make money.**
- It does not grade drawdown. A trend filter's value is smaller drawdowns, which show as "worst fall" in the information lines, so such a strategy can fail checks and still do its job. Use `research.robustness`, which tests the drawdown against random timing.
- The scorecard now uses only the default nine diversified ETFs, with optional additional tickers; the former hindsight-picked US stock lists have been removed.
- Out of sample only counts if the settings were chosen before looking at the period, and every strategy you grade adds to the multiple-testing problem.
- With `--cash-rate`, every Sharpe is in excess of cash, as everywhere else.

## Metrics glossary

| Metric | Meaning |
|---|---|
| `total_return` / `annual_return` | Growth of equity over the scored period, total and annualised. |
| `sharpe` | Mean daily return ÷ its standard deviation × √252. Plain total-return Sharpe by default. If a cash yield is set (`CASH_RATE` / `--cash-rate`), it is computed in excess of that rate. |
| `max_drawdown` | Worst peak-to-trough fall in equity. |
| `current_drawdown` | Latest equity relative to its highest historical level, including initial capital. |
| `annualized_volatility` | Sample standard deviation of daily portfolio returns × √252. Historical, not forecast volatility. |
| `sortino` | Mean per-period return in excess of the per-period minimum acceptable return (MAR), annualized by √periods/year, divided by downside deviation `sqrt(mean(min(return − MAR, 0)²))`; the default MAR is 0. If there are fewer than two observations or no downside observations, StockForge reports 0 rather than infinity. |
| `calmar` | Annualized compound return divided by absolute maximum drawdown. |
| `exposure` | Average absolute position, i.e. the share of time (and size) you are invested. |
| `turnover/yr` | Total position change per year; multiply by the fee rate for the annual cost drag. |
| `risk_contribution` | Asset's marginal contribution `wᵢ(Σw)ᵢ / σₚ`; contributions sum to portfolio volatility. |
| `concentration_hhi` | Sum of squared risky-asset weights; `1 / HHI` is the effective number of equally weighted assets. |
| `buy_hold_*` | The same metrics for simply holding the asset over the same period. |

## Research log

Results are from the project's `research.robustness` runs (2006–now, next-open fills, 10 bps unless stated). Numbers will move as data refreshes.

| Question | Finding |
|---|---|
| Did the retired original regime-gated strategy have an edge? | Historical tests found no edge: about 0% a year as a diversified portfolio, negative after 30 bps, and no single ticker beat random timing at p < 0.10. It is no longer available for trading or scorecard runs. |
| Does shorting help? | No. Long+short lost money in every test, including on a stock that tripled (GOOGL, 2023→). |
| Why was the original so weak? | It was invested only ~23% of the time. Each sub-strategy traded in one regime only, about 20% of days were blocked as CRISIS by construction (percentile rank), and its position turned over about 16 times a year, so costs bite. |
| Does a simple trend filter hold up? | As a **portfolio** of diversified assets, yes, as drawdown control (roughly 30–85% of buy & hold's return depending on variant, far shallower drawdowns, similar or slightly lower Sharpe). On single stocks it beat buy & hold on Sharpe 0 of 14 times since 2015. |
| With cash earning a flat 5.88% (Sharpe in excess of it)? | The retired regime-gated strategy had a negative Sharpe everywhere and was significantly **worse** than buy & hold (ETF portfolio Sharpe difference −0.73, 95% interval [−1.17, −0.28]); its return was almost entirely the cash interest. For the trend filters (ETF portfolio, full history) the Sharpe difference versus buy & hold ranges from −0.02 (200-day) to −0.16 (vol-targeted) and every interval includes 0, so their risk-adjusted return is indistinguishable from buy & hold's. Since 2015 they trail on return (200-day: 8.0% vs 11.0% a year) and Sharpe (0.28 vs 0.47) while roughly halving the maximum drawdown. |
| Do trend filters beat random timing on Sharpe? | No: 1–2 of 14 tickers at p < 0.10 (chance alone gives about 1–2), at both 3% and 5.88% cash. |
| Does the drawdown reduction beat random timing? | Yes, clearly (3% cash run): 8–10 of 14 tickers at p < 0.10, where chance gives about 1–2. Median worst drawdown: 200-day filter −34% vs −52% for random timing with the same exposure; 50/100/200 −34% vs −49%; vol-targeted −15% vs −27%. The ETF portfolio still shows it since 2015 (200-day: −12.5% vs −21% for buy & hold), so it isn't only a 2008 effect. Caveats: the tickers share the same crashes, so 14 tickers are not 14 independent tests, and worst drawdown rests on a handful of episodes (2008, 2020, 2022). |
| Bottom line so far | A long-only multi-asset trend filter gives roughly buy-and-hold-like risk-adjusted returns (paired Sharpe difference indistinguishable from 0 at 3% and 5.88% cash) with substantially smaller drawdowns that are not luck. It does **not** show excess return, and since 2015 it has trailed buy & hold on return (200-day filter on ETFs: 7.1% vs 11.0% a year at 3% cash). The original regime-gated strategy is significantly worse than buy & hold. |
| Is the 5.88% cash rate realistic? | Only partly. A flat 5.88% across 2006–now flatters strategies on US-listed assets in the near-zero-rate years (roughly 2009–2015), and Indian and US short-term rates differ. Re-run at several rates (for example 0%, about 3%, and your own) and trust only conclusions that hold across all of them. |
| India-tradable ETFs (NIFTYBEES.NS, GOLDBEES.NS, BANKBEES.NS)? | **No usable result yet.** Earlier Yahoo runs showed zero opens and a suspicious price window around 2019-12-19 to 2019-12-23. The current validator drops invalid opens and reports possible reverted spikes without removing them; the older results using the previous look-ahead filter must be rerun against a pinned, independently checked dataset. Yahoo's history for these ETFs also appeared to start in 2009, so the "2006–2014" period was really 2009–2014 and omitted the 2008 crash. `^NSEI` (an index, not tradable) goes back further if you want India-specific evidence that includes 2008. |
| India only (`^NSEI`, 2007-09 to now, 5.88% cash)? | Same pattern as the global basket. The Sharpe difference vs buy & hold is indistinguishable from 0 for all three trend variants (200-day −0.07 [−0.51, 0.33]; 50/100/200 +0.03 [−0.37, 0.39]; vol-targeted −0.04 [−0.48, 0.39]). The drawdown reduction beats random timing: worst drawdown −23% (200-day), −15% (50/100/200) and −9.5% (vol-targeted) vs −53%, −49% and −37% for random timing at the same exposure (p = 0.016, 0.002, 0.012). In 2007–2014, which includes 2008, buy & hold fell −60% while the 200-day and 50/100/200 filters fell about −15% to −16% (vol-targeted −6.5%). Since 2015 they trail on return (200-day 6.0% vs 10.2% a year). Caveats: one series; the drawdown benefit rests largely on one crash; `^NSEI` is a price index (dividends excluded, which slightly understates buy & hold) and is not tradable. |
| Is 200 days a lucky window? (SPY, QQQ, EFA, TLT, GLD, ^NSEI; 3% cash; next-open, 10 bps) | No. As an equal-weight portfolio, windows from 100 to 250 days sit on a plateau: Sharpe 0.63–0.74 in 2006–14 and 0.49–0.68 in 2015–now, worst drawdown −8% to −13%, against buy & hold's −42% and −21%. The best window differs by period (150 days in 2015–now, 175–250 in 2006–14), so no single window is the answer and 200 is mid-plateau, not a spike. Short windows are worse (50 days: Sharpe 0.35 and 0.45, about 17–18 turnovers a year per ticker vs 7–8 for 200 days, so whipsaw and costs hurt); very long ones fade slowly (300 days: 0.67 and 0.50). Since 2015 no window beat buy & hold's Sharpe (0.73; the best was 150 days at 0.68). Exploratory and in-sample: do not retune to the best window of this sweep. |
| Walk-forward: re-choosing the window every year from past data only? (SPY, QQQ, EFA, TLT, GLD, ^NSEI; out-of-sample 2013 to 2026-12; next-open, 10 bps) | Re-tuning neither clearly helps nor hurts, and the drawdown advantage holds out of sample. With 3% cash and expanding 8-year training the same window (175 days) was chosen all 14 years: walk-forward 8.4% a year, Sharpe 0.77, max drawdown −10.7%, vs fixed 200-day 8.0% / 0.70 / −12.5% and buy & hold 11.5% / 0.80 / −21.0%. With 5.88% cash and rolling 8-year training the windows chosen were 125, 150 or 175 days (all inside the earlier plateau): walk-forward 9.6% / 0.52 / −9.9% vs fixed 200-day 8.9% / 0.41 / −11.4% and buy & hold 11.5% / 0.53 / −21.0%. Paired Sharpe difference, walk-forward minus fixed 200-day: +0.07 [−0.02, 0.16] and +0.11 [−0.01, 0.22]; minus buy & hold: −0.03 [−0.36, 0.29] and −0.01 [−0.34, 0.30]. Every interval includes 0: tuning adds nothing provable, and risk-adjusted return is indistinguishable from buy & hold, with about half the drawdown and a lower return. Caveats: it tests the single moving-average window, not the 50/100/200 vote or the vol-targeted variant that `signals` uses; the design and universe were chosen after earlier in-sample studies on the same history; 2013 to 2026 is a strong bull market, which is hard for trend filters. |
| Scorecard baseline (reported by a contributor; not reproduced here)? | The original regime-gated long-only strategy on 25 large US stocks from 2023 (equal weight, next-open, 10 bps) scored Sharpe 1.23 and passed 5 of 6 checks, failing random timing (p = 0.70): the Sharpe is exposure in a strong bull market, not timing skill. It returned 5.9% a year against 26.6% for buy & hold, with a worst fall of −7.0% against −18.8%. The stock list is hindsight-picked, which flatters both. |
| Does a rebalance band help the live rule? (SPY, QQQ, EFA, TLT, GLD, ^NSEI; 3% cash; next-open) | A small band removes most of the daily trading for free. Trade days per ticker per year: 186 (band 0) to 37 (0.05), 31 (0.10), 19 (0.20), 9 (0.30) in 2006 to 2014, and 174 to 40, 36, 25, 12 in 2015 to now. At 10 bps, band 0 vs 0.05: Sharpe 0.634 vs 0.649 and 0.464 vs 0.476, annual return 5.9% vs 6.0% and 5.1% vs 5.1%, max drawdown unchanged (−4.3%, −7.8%). Wider bands cut turnover further (8.1 to 3.7 a year at 0.30, 2006 to 2014) and look better at 30 bps costs (2015 to now Sharpe 0.017 at band 0, 0.185 at 0.30), but at 10 bps the effect on Sharpe changes sign between periods and drawdown is mixed (2006 to 2014 −4.3% to −5.2%, 2015 to now −7.8% to −6.4%); exposure falls from 0.43 to 0.39. Decision: `LIVE_BAND` defaults to the smallest band, 0.05, chosen for the operational gain and not for Sharpe. Buy & hold for reference: 9.7% / 0.53 / −41.6% and 10.9% / 0.72 / −21.0%. |
| Historical walk-forward on the retired `signals` rule (`--rule vote`)? (same basket; 3% cash; expanding 8-year training; 2012-01 to 2026-12; next-open, 10 bps) | Re-choosing among 12 trend-vote rules picked the slower 100/150/200 lookback set in all 15 years (no vol target 12 times, 10% target twice, 15% once). Walk-forward 7.2% a year, Sharpe 0.67, max drawdown −10.0%; fixed 50/100/200 with 10% target 5.4% / 0.53 / −7.8%; unscaled 50/100/200 7.0% / 0.62 / −11.5%; 100/150/200 with a 10% target 5.9% / 0.62 / −7.1%; buy & hold 11.6% / 0.82 / −21.0%. The interval for the Sharpe advantage over the old live rule touches zero. Because this full period informed the old defaults, none of these measurements is an untouched holdout; they do not establish an edge. Current defaults revert to the unscaled 50/100/200 baseline pending genuinely new out-of-sample data. |
| Scorecard on the live rule (ETF basket, from 2023, 3% cash, 5 assets)? | NOT YET, 2 of 6 checks. Sharpe 0.63 (needs 1.0), low estimate −0.29 (needs above 0), 75 trades (needs 100), random-timing p 0.757 (needs below 0.05): FAIL. Winning years 4 of 4 and Sharpe 0.45 with doubled costs: PASS. Buy & hold Sharpe 1.01. Worst fall −4.4% vs −12.4% for buy & hold; return 6.4% vs 15.3% a year. Reading: there is no absolute timing edge (consistent with every earlier study), and the rule did its actual job of cutting the worst fall to about a third, which the scorecard shows but does not grade. Only four years of data. |
| Does filtering the 20/50 crossover help? | Not tested on real data yet. The filtered variant (`sma_crossover_filtered`: ADX, ATR separation, RSI, MACD, volume entry gates; exits unfiltered) exists so the claim can be tested against the raw `sma_crossover` baseline with the scorecard and robustness tools. On synthetic data only, the gates cut entries sharply in mean-reverting chop (about 20 raw position changes down to 4 on one 800-day fixture) and delayed first entries in trends (trading lag for fewer whipsaws); the RSI, MACD and volume layers on their own barely changed trades, since they mostly echo the cross. Conventional thresholds fixed in advance (ADX 20 from `ADX_RANGE`, half an ATR of separation), deliberately not fitted to the fixtures. |
| Does volatility targeting help? | Per-ticker average drawdown falls to about −16% (from −30 to −36% for the plain trend filter), but return and exposure also fall sharply (34–39% exposure). Fine if smoothness is the goal; the gain is smaller at portfolio level since 2015. |
| Are the findings regime-dependent? | Yes. 2006–14 contains 2008, which favours trend following. 2015–now is mostly a bull market, which penalises it. |

Results above assume 0% on cash. Not yet done: a time-varying cash rate (it is currently one flat number), an India-tradable universe test, a held-out check of the slower lookback set on assets outside the basket (for example IEF, EEM, VNQ, DBC) and a repeat of the band study on a different basket, and a tune/check split inside the dashboard sweep. See [ROADMAP.md](ROADMAP.md).
