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
Overview, Paper tracking, Monitoring and Scorecard. Existing strategy selection
and paper tracker behavior are unchanged by the research-infrastructure update.

## Advanced portfolio research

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
