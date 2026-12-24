# Trend rule opportunity cost: diagnostic report

Status: **part 1 of 2.** The benchmark audit and code findings are complete. The measurements
on real data are not: run the command below and add the results. No strategy code was changed.

## 1. What the reported figures show

Totals from the real-data capital utilization run, annualised here over about 15 years
(2012 to December 2026). Assumed to be `live_rule` rows.

| Asset | Strategy | Same exposure | Buy & hold | Cost of holding less | Further shortfall of the strategy |
|---|---|---|---|---|---|
| SPY | 8.5% | 11.5% | 14.4% | 2.9 points | 3.0 points |
| QQQ | 9.0% | 13.7% | 19.0% | 5.3 points | 4.7 points |
| VNQ | 1.5% | 5.2% | 7.6% | 2.4 points | 3.7 points |

For these three, roughly half of the gap to buy and hold goes with holding less, and the rest
with when the strategy held. Three assets do not establish this for the basket, and returns
alone say nothing about risk.

## 2. Audit of `same_exposure_return`

```
c        = mean |position| over the whole period
matched  = product over days of (1 + c * market_return + (1 - c) * cash_rate / 252)
```

The arithmetic is correct for a mix rebalanced to `c` every day. As a benchmark:

| Property | Effect |
|---|---|
| `c` is the full-period average, known only afterwards | Not tradable. It is a diagnostic |
| No fees | Slightly favours the benchmark (small: almost no trading) |
| Same average exposure, **not the same risk** | Switching between in and out is more volatile than holding `c` constantly. Synthetic check: 10.0% against 8.1% |
| With `cash_rate = 0` its Sharpe equals buy and hold's | So it adds no risk-adjusted information beyond `buy_hold_sharpe` |

Matching volatility instead means holding **more** than `c`, which in a rising market raises
the return hurdle. So the unfairness does not rescue the strategy on return. Whether it is
behind on risk-adjusted terms is decided by `strategy_sharpe` against `buy_hold_sharpe` and by
drawdown, which are in your `per_asset.csv`.

The new tool reports four benchmarks: buy and hold, same exposure (now with fees), same
volatility, and `past_exposure_only`, which uses only the exposure known at the time.

## 3. What the code already establishes

- **The rebalance band cannot stop trend whipsaw.** One average being crossed moves the vote by
  one third, far above the 0.05 band. The band only suppresses small volatility-scaling moves
  (except when the volatility scale is very low).
- **Exits and entries have no buffer or confirmation.** A close any distance across the 100,
  150 or 200-day average changes the position the next day.
- **Volatility targeting only reduces exposure.** It uses 60 days, so it stays low for a while
  after a spike, which can include the recovery.

These make early exits and late re-entries possible. They do not show how much they cost.

## 4. Chronology: what counts as out of sample

| Period | Dates | Use |
|---|---|---|
| Development | 2012 to 2017 | Form hypotheses, choose any setting |
| Validation | 2018 to 2021 | Confirm or reject |
| Test | 2022 onwards | Look once, after decisions are fixed (`--include-test`) |

**This is not a clean test set.** The README records that the live 100/150/200 lookbacks were
chosen from a walk-forward covering 2012 to 2026, and full-period results have now been seen.
Only data after today is untouched, so any change also needs forward paper tracking.

## 5. Measurements still to run

```bash
python -m research.trend_diagnostics --save-prices
```

| Question | File | What to read |
|---|---|---|
| Opportunity cost of entries and exits | `opportunity.csv` | `missed_upside`, `avoided_loss`, `costs`, split above and below the 200-day average. These are sums of daily returns, not compounded |
| Missed upside and late re-entry | `episodes.csv` | `days_to_reinvest`, `market_rebound_before_reinvest`, `strategy_recovery` against `market_recovery` |
| Sensitivity to ordinary pullbacks | `exit_summary.csv`, `exits.csv` | For exits within 10% of the high: how often the market was higher at re-entry, against how far it fell meanwhile |
| Trend, volatility target, band | `components.csv` | Effect of each on return, Sharpe, drawdown, exposure. The three add up to the gap from buy and hold |
| Asset classes | every file | `asset_class` column |
| Is the protection worth it | `benchmarks.csv` | Sharpe difference with its interval, `calmar`, `max_drawdown`, random-timing p-values |

Cash earns 0% by default, which understates a rule that holds about 40% cash. Also run with
`--cash-rate` set to a short-term rate you can justify, into a different `--output` folder.

## 6. Proposals, not implemented

Which of these is worth testing depends on section 5.

| Proposal | Test it only if | Risk |
|---|---|---|
| A. Buffer or confirmation days around the averages | Pullback exits usually re-enter higher and avoid little | Later exits in real bear markets |
| B. Faster re-entry than exit | Re-entry delay accounts for much of the gap | More false starts |
| C. Revisit the volatility target on high-volatility assets | Its effect on Sharpe is negative in both periods | Deeper drawdowns |
| D. Report with a historical cash rate | Always reasonable: it changes measurement, not the rule | None to the rule |
| E. Keep the rule and state that it is drawdown insurance | Drawdown is much lower and Sharpe is not clearly worse | Lower return in long rises |

Suggested pass criteria, to agree **before** looking:

1. Sharpe improves in both development and validation, in at least three of the five asset classes.
2. Maximum drawdown is no more than 2 points deeper on average.
3. The result survives doubled fees, and neighbouring settings give similar results.
4. Every variant tried is recorded, including failures.

How much return to give up for a shallower drawdown is your choice; the data cannot make it.
