# Capital utilization investigation

## Verdict on "about 96% of cash is idle"

**Not established as a general fact.** A real defect can produce a figure of that size in one
place, but it does not explain the single-asset charts.

| Path | Affected by the compounding defect? |
|---|---|
| `portfolio.backtest.backtest_portfolio` with the drawdown guard or volatility target | Yes: exposure decayed towards zero |
| Portfolio research shown by the CLI and dashboard | Indirectly: about half idle, guard stuck on |
| Single-asset charts (dashboard, `main.py`), live signals, paper tracker | **No** |

How the 96% was calculated is unknown, so it could not be reproduced exactly.

## Evidence and its limits

No real price history was available (only 3-row fixtures, no network). Every number below is
from **synthetic** data. It demonstrates mechanisms; it says nothing about how SPY, TLT, GLD,
VNQ or DBC actually performed. For the real per-asset report run:

The synthetic `live_rule` figures below used the retired 100/150/200 vote and 15% volatility
target. Current defaults use an unscaled 50/100/200 vote; the old figures are not results for
the current configuration.

```bash
python -m research.capital_utilization SPY QQQ EFA TLT GLD IEF EEM VNQ DBC
```

## Defects found and fixed

1. **Risk multipliers compounded.** Between rebalances the simulator multiplied the already
   scaled holdings again each day (100% to 50%, 25%, 12.5% ...). The guard then could not
   release, because a book in cash cannot recover.
2. **Mid-period risk actions were not executed** by the canonical engine behind the CLI and
   dashboard, which received scheduled rebalance rows only. A loss suspension did nothing
   unless it fell on a rebalance day, and then it lasted the whole period.
3. **The equal-weight benchmark inherited the risk controls** when the chosen method was
   equal weight, so strategy and benchmark were identical.

Behaviour that changes as a result:

- A loss suspension now ends after `cooldown_periods`, as the CLI help describes. Before, the
  book stayed flat until the next rebalance.
- With a volatility target, the displayed backtest now trades whenever the multiplier
  changes (often daily) and pays the cost.
- Results with no risk controls are unchanged (checked bit-for-bit on the simulator).

### Before and after (synthetic five-asset basket, equal weight, monthly, drawdown guard)

| Measure | Before | After |
|---|---|---|
| Displayed mean exposure | 51.7% | 73.0% |
| Displayed median exposure | 50.0% | 50.6% |
| Internal simulation mean / median exposure | 7.7% / 0.0% | 73.0% / 50.5% |
| Displayed total return | 21.9% | 39.2% |
| Displayed max drawdown | -10.7% | -13.4% |
| Equal-weight benchmark return | 21.9% (contaminated) | 50.2% |

The higher return comes with a deeper drawdown, and the strategy still trails equal weight.
Without the guard, exposure and return are the same before and after (100%, 50.2%).

## Why the single-asset strategies hold cash (intended design)

| Strategy | Cause | Synthetic mean exposure |
|---|---|---|
| `live_rule` | Mostly the trend vote being off; the 15% volatility target adds 1 to 6 points | 25% to 73% |
| `trend_filter` | Trend vote | 33% to 74% |
| `sma_crossover` | Long or flat | 39% to 69% |
| `regime_long` | NEUTRAL and CRISIS days are flat (35% to 39% of days); elsewhere it waits for a trigger | 15% to 30% |

- `live_rule` is above 74% invested when the asset is above its 200-day average and below 8%
  when under it. That is a trend filter working as written.
- In the live basket each asset is capped at 1/N and unused share is not redistributed, so
  idle cash at portfolio level is expected (49% mean exposure on the synthetic basket).
- A long-only, unlevered rule with average exposure well below 100% will usually trail buy and
  hold in a long rise, and can beat it in a long fall (the synthetic commodity profile).
  Compare with the `same_exposure_return` column, not only with buy and hold. In the synthetic
  run the trend rules beat that benchmark on some assets and lost to it on others.

## Accounting audit

- Multi-asset canonical engine: cash, shares, realized and unrealized P&L rebuilt from fill
  records reconcile with equity on every day of the test. Cash never goes negative.
- There is no reserved cash and no pending order carried between bars. `cash_reserve` is an
  explicit allocator setting, default 0.
- Single-asset engine: matches a share ledger for all-in/all-out signals within 0.2%.

Smaller points, measured or noted and **not changed**:

- The single-asset engine holds fractional positions at a constant weight without charging
  for the implied daily rebalancing. On synthetic data the total return differed from a
  trade-on-signal-change ledger by under 1 percentage point.
- Entry fees come out of equity while the position stays 100%, so cash is implicitly negative
  by about the fee.
- Single-asset buy and hold pays no fees or slippage, which slightly favours it.
- The strategy engine credits `cash_rate` on idle cash; with the default of 0, idle capital
  earns nothing.

## Open items for separate decisions

1. **The portfolio volatility target misses its target.** It measures the volatility of the
   already scaled portfolio, so it settles near the square root of (target x raw volatility).
   Synthetic check: target 7.0%, raw 13.5%, achieved 9.7%. Fixing it means estimating
   unscaled volatility. That would reduce exposure, so it is not a cause of idle cash.
2. **The drawdown guard can stay on for a long time**: recovery from half exposure is slow,
   and with a multiplier of 0 it can never release.
3. The guard decides from the close-to-close simulation, not from the traded next-open equity.
4. `regime_long` masks a strategy's state outside its regime without resetting it (already
   recorded in `ALGORITHM_AUDIT.md`).

## Suggested research (not implemented)

Fix the hypothesis before looking at results, and judge on held-out periods: a cash yield
from a historical short rate; redistributing unused 1/N share under a volatility limit;
a time limit on the drawdown guard. None of these should be tuned to make returns look better.
