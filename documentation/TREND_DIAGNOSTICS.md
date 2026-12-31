# Trend rule: diagnostic report

Historical measurements of the retired rule (100/150/200-day trend vote, 15% volatility target,
0.05 band) on the nine live ETFs. Those settings were selected after inspecting 2012–2026, so the
old validation period is not an independent holdout. Current defaults are the fixed, unscaled
50/100/200 vote. No claim is made that the new default will outperform Buy & Hold.

- Data: the saved prices from the `--save-prices` run, 2004 to 2021, dividend adjusted.
- Periods: development 2012 to 2017, validation 2018 to 2021. **2022 onwards was not read.**
- Next-open fills, 0.10% fee per unit traded, cash earns 0%.

The saved tables are legacy output. The current diagnostic code reports Buy & Hold, cash, a
constant exposure fixed from development data, and past-only exposure comparisons. It also
records turnover, fees, spread/slippage costs, cash and borrow return contributions. It no
longer reports constant exposure or volatility scaled to each scored period, because those
values use future information. New CLI runs default to a 2 bps quoted spread and 2 bps
slippage per side; pass `--spread-bps 0 --slippage-bps 0` to reproduce the legacy cost model.

Reproduce:

```bash
python -m research.trend_diagnostics --save-prices
python -m research.trend_investigation --csv-dir results/trend_diagnostics/prices
```

## 1. Main findings

1. The rule trailed buy & hold on CAGR in 7 of 9 assets in development and 9 of 9 in validation.
2. Holding less capital accounts for part of the gap, and the timing term for part, but **poor
   timing is not established**. The 1/N timing term is negative in both periods and its 95% range
   includes zero in both.
3. Historical fees cost about 0.9 points a year, mostly from the trend vote switching on and off.
4. **Lower drawdown is not reliable per asset.** It was shallower than buy & hold in only 3 of 9
   assets in development, against 8 of 9 in validation.
5. No Sharpe difference favours the rule outside its 95% range, and no random-timing p-value is
   below 0.05.

## 2. Corrections to the diagnostics

| Problem | Effect | Status |
|---|---|---|
| `above_200d` / `below_200d` opportunity rows joined returns across gaps | Those rows were wrong | Fixed before this report. Re-run matches the supplied tables exactly, and the two states add up to `all` |
| `further_fall_while_out` included the close of the re-entry day, after the position was back on | 42 of 387 completed exits changed, by up to 2.1 points | Fixed |
| `market_rebound_before_reinvest` included the re-entry day's move after the fill | 34 of 42 re-entries changed, by up to 2.8 points | Fixed |

The supplied `results_for_review.zip` therefore still holds the old values in `exits.csv`,
`exit_summary.csv` and `episodes.csv`. Its other tables are unaffected.

## 3. Where the gap to buy & hold comes from

### Held less, timing, fills and fees

Arithmetic (not compounded) points per year, mean of nine assets. The four parts add up exactly.

| Period | Held less | Timing | Next-open fill | Fees | Total gap |
|---|---|---|---|---|---|
| Development | -1.19 | -1.35 | -0.20 | -0.89 | -3.63 |
| Validation | -3.89 | -1.48 | -0.16 | -0.85 | -6.39 |

"Timing" is the covariance of daily exposure with the market's return. "Held less" uses the
average exposure of the whole period, so it is a description with hindsight.

95% range for the 1/N timing term (20-day block bootstrap, dates resampled together):
development -3.5 to +0.7, validation -6.0 to +3.6. Per asset it is negative in 8 of 9
(development) and 6 of 9 (validation). One of 18 ranges excludes zero (QQQ, validation), which
is about what chance gives.

### Trend filter, volatility target, band

Shapley effects, mean of nine assets (they add up to the gap from buy & hold). For drawdown, a
positive number is shallower.

| Period | Measure | Trend | Vol target | Band |
|---|---|---|---|---|
| Development | CAGR (points) | -2.7 | -0.7 | 0.0 |
| Development | Sharpe | -0.20 | -0.04 | 0.00 |
| Development | Max drawdown (points) | +5.4 | +0.9 | +0.1 |
| Validation | CAGR (points) | -3.4 | -2.2 | 0.0 |
| Validation | Sharpe | -0.10 | -0.04 | 0.00 |
| Validation | Max drawdown (points) | +6.7 | +4.6 | +0.1 |

**Interactions.** Trend and volatility target overlap: together they cost less CAGR than the sum
of each alone (by about 0.9 points in development and 2 in validation), and in validation their
drawdown benefits overlap by about 5 points. So "what volatility targeting costs" depends on the
trend filter being on. Band interactions are negligible. Full table: `interactions.csv`.

The band does almost nothing to returns because one vote step (0.33) is far above 0.05.

## 4. Timing behaviour

The exit and episode tables look backwards. They describe what happened and are not signals.

### Short spells out (whipsaws)

Exits are the trend vote falling below one half.

| Days out | Exits, dev / val | Back in higher, dev / val | Sum of market moves while out, dev / val |
|---|---|---|---|
| 1 to 5 | 149 / 91 | 89% / 84% | +140 / +86 points |
| 6 to 20 | 49 / 31 | 90% / 94% | +79 / +61 points |
| 21 or more | 39 / 31 | 31% / 52% | -130 / -38 points |

Netted and spread over nine assets, the market rose about 1.6 points a year (development) and
3.0 (validation) while the rule was out. Short spells are frequent in every asset class.

Two cautions. Re-entering higher is close to automatic, because price must climb back above an
average. And how long a spell will last is unknown at the exit, so the short ones cannot simply
be removed.

### Late exits, late re-entries, recoveries

43 market falls of 10% or more (20 development, 23 validation). Medians:

| | Development | Validation |
|---|---|---|
| Market fall | -16.9% | -15.7% |
| Already fallen when the vote left | -7.8% | -8.4% |
| Trading days from trough to re-entry | 32.5 | 24 |
| Market rebound before re-entry | +9.2% | +9.6% |
| Market recovery, trough to old high | +18.7% | +13.4% |
| Strategy over the same days | +2.7% | +5.5% |

The rule misses much of each recovery. Some lag is built into any trend rule, and troughs are
only known afterwards, so this is not by itself a fault. 7 of the 43 falls have no exit date
because the vote did not drop below one half before the trough.

### Sustained advances

On days when the previous close was above the 200-day average (about 68% of days), the rule was
88.7% invested in development and 85.5% in validation. Idle capital there: trend vote 6 points,
volatility target 5 and 9, band under 1. **Underexposure in advances is modest**. Most of the
idle capital sits in periods below the average.

### Asset classes

Gap to buy & hold (arithmetic points per year), with the timing term in brackets. One or two
assets per class, so treat these as descriptions of nine funds, not of asset classes.

| Class | Development | Validation |
|---|---|---|
| US equity | -6.9 (-3.0) | -13.4 (-6.7) |
| Real estate | -8.3 (-3.8) | -7.3 (-1.4) |
| International equity | -5.3 (-1.4) | -4.7 (-1.3) |
| Commodity | +2.4 (+0.6) | -5.9 (+0.4) |
| Bond | -2.6 (-0.4) | -1.2 (+1.7) |

## 5. The portfolio you would actually run

Nine 1/N sleeves, simulated with the paper tracker's fill model. Each period starts fresh, so
the drawdown guard's peak does not carry over.

| Period | Portfolio | CAGR | Volatility | Sharpe | Max drawdown | Invested |
|---|---|---|---|---|---|---|
| Development | Live rule | 2.8% | 4.7% | 0.60 | -9.1% | 63% |
| Development | Live rule with guard | 2.0% | 4.2% | 0.50 | -8.4% | 53% |
| Development | Equal-weight buy & hold | 6.3% | 8.1% | 0.80 | -13.9% | 100% |
| Development | Constant mix sized before 2012 | 2.2% | 2.7% | 0.80 | -4.8% | 34% |
| Validation | Live rule (guard never triggered) | 4.8% | 5.8% | 0.84 | -7.0% | 62% |
| Validation | Equal-weight buy & hold | 11.0% | 12.1% | 0.92 | -21.0% | 100% |
| Validation | Constant mix sized before 2012 | 3.7% | 4.1% | 0.92 | -7.5% | 34% |

- The constant mix was meant to match the rule's risk using only 2007 to 2011. It ended up with
  less volatility than the rule in both periods, so compare Sharpe, not CAGR or drawdown.
- Sharpe, rule minus buy & hold: development -0.20 (95% range -0.67 to +0.23), validation -0.09
  (-0.85 to +0.61).
- **Drawdown guard.** It triggered once, on 3 December 2015, and stayed on until 5 September
  2017 (29% of development days). It cut CAGR by 0.8 points and drawdown by 0.7. At half
  exposure, climbing back to -3.75% takes much longer. This is one episode.
- Equal weighting itself lowers volatility and drawdown compared with single assets. That is
  diversification, not the trend rule, so compare the rule with equal-weight buy & hold.

The historical simulation charged fees on changes in target weights, not on price drift, as
the tracker does. New diagnostic runs model commission plus explicit spread and slippage.

## 6. Audit of benchmarks and statistics

| Item | Result |
|---|---|
| Lookahead | None found. Signals on the nine real series are unchanged when later prices are removed |
| Test period | Cut before any calculation. Tests check this for both tools |
| Period boundaries | The rule carries positions across periods. The per-period constant benchmarks restart, losing one day and one entry fee. Negligible |
| `same_exposure` / `same_volatility` | The old diagnostic used the scored period's own average and volatility, so it used the future. New runs instead anchor constant exposure to development-period exposure and include zero-position cash. |
| `past_exposure_only` | Causal expanding-average target; distinct from the constant development-exposure benchmark |
| Sharpe ranges | Paired block bootstrap, not corrected for multiple comparisons. Half-width about 0.5 (development) and 0.7 (validation). Of 72 ranges, none is above zero and 7 are below, all in development |
| Random-timing p-values | Fill at the close, while the rule fills at the next open. **On real data the two Sharpe ratios differ by more than 0.02 in 13 of 18 cases, up to 0.21** (GLD, validation), more than the 0.02 earlier seen on synthetic data. Comparing like with like moves p by up to 0.28; still none below 0.05 |
| p-values in general | One-sided, 18 of them per test, assets correlated. Do not read one in isolation |
| Price cleaning | Can use up to five later days to drop a reversed move above 35%. No such move remains in the saved files; a dropped row cannot be detected from them |

## 7. Limitations

- The retired 100/150/200 lookbacks and 15% target were chosen using 2012 to 2026. **There is no
  untouched historical holdout for those choices.** The saved measurements below are historical
  evidence only; new data after the selection period is needed for a genuine holdout.
- The nine funds were picked with hindsight.
- Cash earns 0%. About 37% of the basket is idle, so each 1% of cash yield would add roughly 0.4
  points a year.
- Ablation effects and drawdown differences have no confidence ranges.
- One fee level, no spread or slippage, one currency.

## 8. Hypotheses, ranked (none implemented)

Ranked by strength of evidence that the mechanism matters, not by expected benefit.

| Rank | Hypothesis | Evidence | Trade-off |
|---|---|---|---|
| 1 | A buffer or confirmation days around the averages would cut costly short spells | Many spells of 5 days or fewer; fees of 0.9 points a year | Later exits and re-entries; deeper drawdown in fast falls |
| 2 | The guard's release level keeps the portfolio half-invested too long | One 21-month episode | Releasing sooner risks a second leg down |
| 3 | Volatility targeting costs more return than its protection is worth | Lower CAGR and Sharpe in both periods, but shallower drawdown | More exposure, larger losses in stress |
| 4 | Faster re-entry than exit would capture more recovery | About 9% rebound before re-entry | More false starts in bear markets |
| 5 | Keep the rule and describe it as exposure reduction, not a source of return | No demonstrated edge or harm in Sharpe | Lower return in long rises |

## 9. Future tests

**No pass/fail criteria have been approved, so no test that depends on them was run.** Two sets
of proposals exist and they differ. Both are left as written:

- [TREND_AUDIT.md](reports/TREND_AUDIT.md) section 8: a numeric screen on the equal-weight portfolio
  (Sharpe +0.10, bootstrap lower bound above -0.10, drawdown within 2 points, breadth 6 of 9,
  doubled fees, neighbouring settings, turnover at most 1.5 times).
- The earlier version of this file: Sharpe better in both periods in at least three of five
  classes, drawdown within 2 points on average, survives doubled fees, every variant recorded.

The owner should choose one, or write another, **before** any variant is run. Then:

| Test | Fixed in advance | Extra measure to record |
|---|---|---|
| Exit buffer or confirmation (hypothesis 1) | At most three settings | Turnover, fees, fall before exit |
| Guard release (hypothesis 2) | At most three release levels | Days reduced, number of episodes. Needs more than one episode to mean anything |
| No volatility target (hypothesis 3) | The one variant | Drawdown per asset |

Choose on development, run once on validation, open 2022 onwards only after a pass, and treat a
pass as permission to paper track for 12 months, not to adopt.
