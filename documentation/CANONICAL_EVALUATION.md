# Canonical multi-market evaluation

StockForge's `research.canonical_evaluation` module is the shared evaluation layer for
single-strategy and target-weight portfolio research. `backtesting.pipeline` and portfolio
research use this layer so the CLI, dashboard and research workflows share execution and
metric conventions. It supports independent India/INR and US/USD evaluations; portfolios
that mix inferred India and US symbols are rejected.

## Execution and costs

The default signal cutoff is the daily close and the default execution is the next available
open. The compatible API value `fill="close"` means the next available close; it never
executes at the close that generated the signal. Both fill modes use a one-bar signal
delay. Reports label these as `next_available_open` and `next_available_close`.
Cash yield, risk-free rate, short borrow rate, starting capital and liquidity limits are
explicit inputs. If OHLCV volume is unavailable, liquidity controls that require volume
fail rather than treating missing liquidity as unlimited.

`data.costs.MarketCostSchedule` defines effective-dated cost components by market and
currency. Components can represent brokerage, exchange fees, taxes based on notional or
other specified fees, and per-order costs; spread, slippage and market impact are separately
configurable. The package does not assert a universal or current fee schedule. Costs are
identified as simulated estimates unless the caller supplies and labels a historical
schedule. Historical schedule validity and tax treatment remain the caller's responsibility.

Example:

```python
from data.costs import CostComponent, MarketCostSchedule
from research.canonical_evaluation import EvaluationConfig, evaluate_strategy

costs = MarketCostSchedule(
    market="India",
    currency="INR",
    source="documented assumptions for this experiment",
    spread_bps=5,
    slippage_bps=3,
    components=(
        CostComponent("brokerage", "brokerage", 0.001),
        CostComponent("stamp_duty", "tax", 0.00015, applies_to="buy"),
    ),
)
evaluation = evaluate_strategy(
    prices, market="India", asset="RELIANCE.NS", signal=signals,
    config=EvaluationConfig("India", "INR", initial_capital=100_000),
    costs=costs,
)
```

Costs are charged on simulated executed quantities. Spread, slippage and impact affect fill
price; transaction-cost totals report explicit commissions/fees. The report retains a
component breakdown, cost-source label, assumptions and evaluation ID. Dataset fingerprints
identify the input dataset; they do not contain or replace its data.

## Benchmarks and metrics

`data.evaluation` defines NIFTY 50, NIFTY 500, S&P 500 and Russell 3000 benchmark choices,
including total-return variants when a configured source exists. Yahoo Finance symbols are
used only where defined. Some broad-market and total-return variants do not have a configured
Yahoo symbol; the registry marks these unavailable rather than substituting a price index or
inventing a symbol. Supply benchmark OHLCV data explicitly for reproducible comparisons.
Benchmarks must cover every scored session; evaluation fails on missing matched observations
instead of filling gaps. Comparisons use the same period, fill and cost assumptions.

Strategy reports include gross and net total return, CAGR, annualized volatility, Sharpe,
Sortino, maximum drawdown, Calmar, completed/open trade counts, average completed holding
period, win rate, profit factor, turnover, exposure, transaction costs, and
benchmark-relative return. Gross return excludes transaction and borrow costs; net return
deducts them. Still-open positions are identified and excluded from win rate and profit
factor. Portfolio reports expose gross/net returns, but use daily portfolio returns for
win rate and profit factor. Annualization uses scored return intervals, excluding the
initial equity anchor. Undefined metrics are `null` and named in `undefined_metrics`; they
are not replaced with zero or an arbitrary finite value. Returns, benchmark comparisons and
costs remain in the market's native currency—INR and USD are never combined or converted
implicitly.

## Walk-forward, reports and examples

`evaluate_walk_forward` uses chronological training, validation and test boundaries from
`WalkForwardStrategyConfig`. The selected parameters come from training/validation data;
the test window is evaluated afterward and not passed to parameter selection. Indicator
warm-up data remains available before each scored period. Reports retain explicit fold
boundaries and can be serialized as deterministic JSON; an evaluation ID is derived from
the report, configuration, costs and input fingerprint.

Regenerate the two checked-in offline example reports with:

```bash
python -m research.canonical_evaluation_examples
```

Portfolio CLI runs accept explicit cost and capital inputs, for example:

```bash
python -m research.portfolio AAPL MSFT --fee-rate 0.001 \
  --spread-bps 5 --slippage-bps 3 --initial-capital 100000
```

The India and United States examples use deterministic generated prices and user-authored
cost assumptions. They are schema and workflow examples only—not historical market data,
evidence of performance, or profitability claims.

## Coverage, limitations and remaining work

This phase provides daily OHLCV execution and evaluation plumbing, effective-dated simulated
cost assumptions, benchmark registration, deterministic offline fixtures, and independent
market reporting. It does not provide new historical market downloads or guarantee provider
coverage for delisted securities. Yahoo Finance availability, adjusted-price behavior,
corporate-action history, exchange calendars and benchmark total-return series vary by
symbol and date; users must validate dataset manifests and source revisions before relying
on results. Missing benchmark and price observations are not silently synthesized.

Before full-market evaluation, StockForge still needs verified point-in-time benchmark and
constituent histories, validated corporate-action-adjusted OHLCV coverage including
delisted/acquired securities, licensed-data-provider integrations where Yahoo coverage is
insufficient, and empirical calibration of market-specific costs and liquidity assumptions.
No live broker execution is implemented.
