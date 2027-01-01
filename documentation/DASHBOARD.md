# Dashboard reference

Start the app with `python stockforge.py dashboard` from the repository root.
The dashboard retains its basic backtest workspace and places the broader
research views in **Advanced Dashboard** below it. Dashboard calculations use
the same portfolio and report APIs as the CLI where integrated; they do not
place broker orders.

## Basic experience

The basic dashboard keeps the existing single-asset backtest controls and
results: market/strategy inputs, scored date, capital and cost assumptions,
equity/risk summaries and per-asset diagnostics. Basic tabs include Backtest
Overview, Paper tracking and Scorecard. Monitoring is in Advanced Dashboard.

The Scorecard always includes the default nine ETFs; any symbols entered in the
sidebar's **Extra tickers** field are appended. The selectable backtest ticker
list does not replace the Scorecard base basket.

## Performance and overfitting ratios

The Backtest Overview table includes the Sortino and Calmar ratios next to the
Sharpe ratio. The Advanced Dashboard's **All metrics** tab adds a table of
overfitting and significance ratios for each backtested ticker:

- **Omega Ratio:** daily gains above the cash rate divided by daily losses below
  it. N/A when no day fell below the threshold.
- **Probabilistic Sharpe Ratio (PSR):** chance that the true Sharpe ratio is
  above zero, using the skewness and kurtosis of daily returns.
- **Deflated Sharpe Ratio (DSR):** PSR after allowing for the number of trials,
  using the built-in strategy registry as the family of trials.
- **Probability of Backtest Overfitting (PBO):** share of combinatorial splits of
  the scored period where the in-sample best candidate ranked below the
  out-of-sample median.
- **Sharpe t-statistic:** per-day Sharpe times the square root of the number of
  scored days.
- **Alpha t-statistic:** t-statistic of the alpha from a one-factor regression on
  buy & hold returns of the same ticker.

The formulas live in `portfolio/ratios.py`. They use daily strategy returns over
the scored period; PBO and the DSR trial family apply each built-in strategy
signal one bar late and ignore costs, because only the ranking of candidates
matters for those two ratios. Undefined values show as N/A.

## Advanced portfolio research

The Monitoring tab shows dated historical metric snapshots and alert-start
events for each backtested ticker across the scored period, plus persistent
paper-account status.

The Portfolio research view includes asset selection, allocator, lookback,
rebalance schedule, start date, cash, position bounds, explicit user-supplied
asset groups, group caps and risk controls. It displays daily performance,
allocation/rebalance details, portfolio risk measures, and comparisons with the
equal-weight and buy-and-hold baselines.

Benchmark date alignment defaults to **strict**. It rejects missing benchmark
observations across scored portfolio dates. **Intersection** is an explicit
alternative that reports matched coverage and excluded dates; the displayed
relative-risk metrics then describe only the shared observations. This setting
does not fill missing observations.

Asset-group labels are supplied by the researcher. StockForge does not infer
sector classification or historical label validity. The dashboard does not
currently edit or verify point-in-time universe files; use the `research-data`
CLI and review [point-in-time universe limitations](POINT_IN_TIME_UNIVERSES.md).

## Reports

The Research reports view assembles the current data-quality, market-condition
and recorded forecast sections. Its JSON download validates the shared
`stockforge.research-report` schema version and rejects non-finite or unsupported
values rather than coercing them. Markdown is a readable rendering, not a
replacement for the JSON report and its metadata. See
[report schema and migration](REPORTING_SCHEMA.md).

The dashboard does not yet expose the historical scenario runner as an
interactive form. Use the `research-data historical` CLI for reproducible cost
and slippage scenarios, saved reports and SQLite persistence:
[historical validation](HISTORICAL_VALIDATION.md).

## Data and interpretation

Price history may be downloaded from the configured provider and cached by the
existing application. Point-in-time membership and benchmark contracts are
separate inputs and are not populated automatically by the dashboard. Data
provider adjustments/revisions, benchmark return convention and portfolio
comparison dates should be reviewed before interpreting results.

Dashboard results are historical research. They do not establish profitability,
future risk, valid constituent history or executable real-world fills. Keep
validation periods separate from any final holdout and do not revise assumptions
after inspecting holdout results.
