# Comprehensive forecasting evaluation

StockForge's forecasting evaluation is a research-only extension of the existing
`research.forecasting` models and chronological evaluation. It does not create trading
signals, connect to orders, or imply profitability.

## What is evaluated

`research.forecasting_evaluation` evaluates:

- Regression targets with Ridge, ordinary least squares, NumPy random forest and shallow
  gradient boosting.
- Binary direction targets with logistic regression, NumPy random forest and shallow
  gradient boosting. Logistic regression is deliberately not run for continuous targets;
  linear/tree regressors are not treated as calibrated classifiers.
- Existing weighted-mean, mean and median ensembles of the applicable base models. Weights
  for the weighted mean are selected on validation rows inside each training fold and on
  the development-period inner validation split for the final fit.
- Each requested trading-day horizon independently. The defaults are 1, 5, 10 and 20 days.
- Walk-forward folds on the development period and a separate, final chronological holdout.

Targets are forward close-to-close returns or the sign of those returns. Incomplete target
horizons are excluded by `make_targets`. At the start of the final holdout, training rows
whose target horizon would overlap the holdout are embargoed. The final model is fit only on
the remaining development rows; final-test observations are not used in feature fitting,
model fitting, preprocessing, calibration, or interval construction. Walk-forward
predictions earlier in the development period supply validation-only calibration and
residual quantiles.

The final test is exposed in the report. Re-running studies or changing model choices after
reviewing it can still contaminate a human-held-out period; the application does not enforce
pre-registration or one-time access. Reserve a separate dataset version for any confirmatory
study and do not tune against the final-test report.

## Features and timing

The default `FeatureConfig` uses lagged and rolling returns, historical volatility,
momentum, ATR, volume changes and a volume-to-moving-average ratio. Existing indicator
primitives are reused for RSI, MACD, ATR and ADX. Moving-average distances and two
asset-local regime proxies (ADX trend strength and a lagged rolling high-volatility flag)
are also available. The feature configuration can disable technical indicators.

Every feature at row `t` uses only OHLCV observations through the close at `t`; the
volatility-regime threshold is lagged. Feature warm-up rows remain present until the
chronological evaluator drops rows that cannot be computed. Preprocessing means/scales and
model parameters are fit inside the training portion of each fold. Missing feature rows are
excluded rather than filled from future observations. A configured volume feature is only
included when volume is present.

## Metrics and baselines

Regression reports MAE, RMSE, R², forecast bias, directional accuracy, prediction/actual
correlation and sample count. Undefined R²/correlation values remain `null`. Direction
classification reports accuracy, precision, recall, F1, ROC-AUC where both classes occur,
Brier score, log loss and equal-width-bin calibration errors. Undefined class metrics are
also `null`.

Every model result includes final-test baseline metrics:

- Zero future return.
- Training-period historical mean return.
- Persistence of the last observed horizon return, for return regression.
- Historical direction persistence, neutral probability and training-class prevalence,
  for direction classification.

Human-readable reports compare regression MAE and RMSE with the available baselines and
explicitly label metrics that underperform; lower MAE/RMSE is better. These comparisons
describe the reserved final test only and must not be used to select or retune a model
against that holdout. JSON metrics remain in their native numeric units (for return targets,
MAE/RMSE are decimal returns).

Regression prediction intervals use empirical residual quantiles from prior walk-forward
predictions and report final-test coverage and interval width. Classification calibration
curves distinguish validation and final-test observations. Reports include fold dates,
training/test counts, final-test counts, provenance, feature/model configuration, warnings,
and deterministic evaluation identifiers.

## Markets and point-in-time universes

The market profiles remain independent: India (INR; NSE/BSE) and United States (USD;
NYSE/NASDAQ). A multi-market call evaluates each supplied asset independently and never
pools currency or metrics. `PointInTimeUniverse` membership can restrict an asset's scored
dates while preserving its prior price history for causal feature warm-up.

The repository's NIFTY 50, NIFTY 500, S&P 500 and Russell 3000 registries still contain no
verified historical constituent records. StockForge will reject an empty named universe;
it will not substitute current constituents, infer delistings, or fabricate membership.
Users may supply a verified point-in-time universe JSON file. The current CLI study command
accepts one asset dataset at a time; broad multi-asset runs require the caller to load
versioned datasets and call `evaluate_multi_market_forecasts`.

## CLI and dashboard

The CLI study command is offline and requires an explicit CSV input:

```bash
python stockforge.py forecast study \
  --market India \
  --asset RELIANCE.NS \
  --csv prices.csv \
  --horizons 1,5,10,20 \
  --targets return,direction \
  --report reports/india_forecast.json
```

Existing ensembles are included by default. Add `--models ridge,linear,random_forest` to
restrict the base models, or `--no-ensembles` to skip ensemble runs,
`--universe-json verified_universe.json` to apply provided point-in-time membership, or
`--json` to print the complete report. The forecasting dashboard's comprehensive study
view provides market, target, model and horizon selection, fold details and JSON download.
Index-wide evaluation is unavailable until datasets and verified historical constituent
records are supplied.

## Examples and data provenance

Regenerate both deterministic offline reports:

```bash
python -m research.forecasting_evaluation_examples
```

The checked-in examples identify themselves as synthetic fixtures, not market observations.
They demonstrate schema, baselines, folds and reproducibility only. A user-supplied CSV is
labelled as provenance-unverified unless the caller supplies provenance metadata. No
genuine market-data evaluation was performed as part of this phase: no verified historical
price/constituent datasets were supplied for evaluation.

## Limitations and remaining roadmap

- Point-in-time index histories, delisted-asset prices, immutable market-data archives and
  provider verification remain external prerequisites for NIFTY 50/500, S&P 500 and
  Russell 3000 claims.
- The indicator set is intentionally small and fixed in advance; it is not evidence that
  any feature has predictive value. Asset-local regime labels are not substitutes for a
  broad-market benchmark regime.
- No bootstrap confidence interval or cross-asset pooled inference is provided. Reports
  show sample counts, fold-to-fold metrics, regime breakdowns and small-sample warnings;
  these do not establish significance or robustness across all assets/time periods.
- Missing observations are excluded by feature/target alignment. Sensitivity to missingness
  and reduced feature availability should be studied with separately versioned inputs;
  there is no imputation or automatic cross-market feature substitution.
- Repeated model selection against a visible final-test report can cause human-driven
  leakage. Use an externally reserved, preregistered dataset for confirmation.
- No forecast-to-trade conversion, live trading, performance guarantee or profitability
  claim is implemented.
