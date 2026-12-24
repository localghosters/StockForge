# StockForge trend rule: research and audit report

Audited commit `96b0ffe` (main). Nothing was committed or changed in the repository.

## 1. Bottom line

**It is not yet shown that the strategy has a design problem.** It trails buy and hold on
CAGR, but a long-only rule that holds less will usually do that in rising markets. Whether
its *timing* is poor needs your result files, which are not in the repository (`results/` is
in `.gitignore`). Sections 2 to 4 come from the code and synthetic checks. Section 5 rests
only on your summary.

## 2. Implementation issues

### Confirmed

| # | Issue | Effect | Severity |
|---|---|---|---|
| 1 | `opportunity.csv`, rows `above_200d` and `below_200d`: market returns are computed across gaps between non-adjacent days | Missed upside, avoided loss and net gap are wrong, sometimes several-fold. **Do not use these rows.** | High. Fix in `fix.patch` |
| 2 | `all` rows for later periods: the first day's market return is set to zero | One day per period | Low. Same patch |
| 3 | The diagnostics test each asset as a standalone account. The live portfolio is 1/N sleeves **plus a drawdown guard**, used only by the signal script and dashboard | Neither diagnostic tool backtests the portfolio you would actually run | High, a gap in scope |

Example of issue 1 (synthetic equity, development, below the 200-day average): reported net
gap -1.04, correct -0.17. Other tables are not affected by this bug.

### Weaknesses to read results with

- **Random-timing p-values** apply each position to the close-to-close return, while the
  actual strategy fills at the next open. At zero shift the two Sharpe ratios differed by at
  most 0.02 on synthetic data, which has small gaps. The test also shifts trend and
  volatility timing together, so it cannot say which one adds value.
- **Sharpe intervals**: paired circular block bootstrap, 20-day blocks, 1000 draws, 95%,
  not adjusted for multiple comparisons. With 9 assets, 2 periods and 4 benchmarks there are
  72 intervals, so a few would exclude zero by chance. The assets also move together.
- **Ablation effects have no intervals at all.**
- **Drawdown episodes** restart at each period boundary, mix recovered and unrecovered
  falls, and count zero delay if the vote was still on at the trough.
- **Exits** mean the vote falling to one of three or lower. Steps from three to two are not
  counted, and re-entry costs are not included in the move while out.

### Checks that passed

- **Lookahead in signals:** none found. Signals use past closes, fill at the next open, and
  do not change when later prices are removed.
- **Test period:** without `--include-test`, later prices are cut before any calculation.
- **Annualisation:** CAGR uses 252 / days and Sharpe uses the square root of 252.

### Data and selection bias

- The 100/150/200 lookbacks were chosen from a walk-forward covering 2012 to 2026 (README,
  result 11). **Development and validation are therefore not independent of the current rule.**
- The nine ETFs were picked with hindsight. They survived, and several were strong performers.
- Price cleaning drops a move above 35% only if it reverses within five days, which uses later
  data. It is unlikely to fire on these ETFs; your saved prices can confirm it.
- Signals use dividend-adjusted prices, so crossing dates can differ from those on raw prices,
  most for bond and property funds.

## 3. Benchmarks

All run next-open with the same fee per unit traded. `s` is the strategy.

| Benchmark | Construction | Uses the future? | Limitation |
|---|---|---|---|
| `buy_hold` | Position 1 from 2012 | No | Much more risk than the strategy |
| `same_exposure_full_period` | Constant position equal to the mean of s's position in that period | **Yes** | Same exposure, less volatility than s |
| `same_volatility_full_period` | Constant position = vol(s) / vol(buy and hold), capped at 1, in that period | **Yes** | Matches risk only approximately and in hindsight |
| `past_exposure_only` | Position = average of s's own targets from 2012 to that day | No | Matches exposure, not risk. In the first weeks it nearly copies s |

`same_exposure` pays its entry fee again at the start of each period, while the strategy and
buy and hold carry over. The effect is negligible.

**Recommended primary comparison:** a constant mix whose weight is set **once, from data
before 2012**, to match the rule's 2004 to 2011 volatility, then held unchanged. It could
really have been run, and nothing from the scored period enters it. Keep buy and hold as the
opportunity-cost reference and the full-period versions as descriptions only.

## 4. Ablation: order and interactions

- **Order:** not an issue. Each effect is averaged over all six orders (Shapley values), and
  the three add exactly to the gap from buy and hold.
- **Interactions:** included, but split between the parts and not shown. On synthetic data
  band interactions were about zero, while trend by volatility target reached -2.8 CAGR
  points. So "volatility targeting costs x" depends on whether the trend filter is on.
- **The trend effect mixes two things**, holding less and choosing when. In rising markets
  the first alone makes it negative. A negative trend CAGR effect in all nine assets is
  therefore expected and is **not by itself evidence of bad timing**. Compare the trend-only
  variant with a constant mix of equal risk to separate them.

## 5. What your summary supports

| Finding | Strength |
|---|---|
| Lower CAGR than buy and hold in both periods, nearly all assets | Consistent, but largely expected from holding less |
| Trend part is the largest CAGR cost in all nine (development) | Real as arithmetic. Says nothing yet about timing quality |
| Volatility targeting costs less than the trend filter | Consistent with the design. Its benefit is unmeasured here |
| Band effect is small | Expected: one vote step is 0.33, the band is 0.05 |
| Drawdowns often lower | Partly expected from holding less. Compare at equal risk |
| Sharpe not consistently better; wide intervals | No demonstrated edge and no demonstrated harm |

An earlier three-asset look (SPY, QQQ, VNQ, full period) put about half the CAGR gap on
holding less and half on timing. It used a hindsight benchmark and does not cover the basket.

**Why the intervals are wide:** a rough standard error for a Sharpe difference is
`sqrt(2 * (1 - correlation) / years)`. At an assumed correlation of 0.8, the 95% range is about
plus or minus 0.5 over six years and 0.6 over four. Single-asset differences smaller than that
cannot be told apart from noise.

**Asset classes:** no class-specific conclusion is possible from the summary. Equity,
international, bond, commodity and property findings wait for the files. Entry and exit
signals on actual history, whipsaws, late entries and missed recoveries also wait.

## 6. Trend filter and risk controls: mechanisms to check

These follow from the code. None is yet shown to matter on your data.

| Mechanism | Where to look |
|---|---|
| No buffer or confirmation: any close across an average flips a third of the vote | `exits.csv`: short spells out with a higher re-entry price |
| Slow averages react late after sharp recoveries | `episodes.csv`: `days_to_reinvest`, rebound missed |
| 60-day volatility stays high after a crash, cutting size just as the vote returns | Trend by volatility interaction; exposure in the 60 days after each trough |
| Volatility target bites harder on volatile assets (QQQ, EEM, VNQ) | `components.csv`, `vol_target`, by asset |
| Cash earns 0% | Rerun with a historical cash rate |

There is no regime gating in the live rule: the trend filter is always on.

Volatility targeting "justifies its drag" only if, against the same rule without it, it lowers
drawdown by more than it lowers CAGR in proportion (Calmar not worse) and does not lower
Sharpe, in both periods. Keep it unless it fails that.

## 7. Ranked candidates (not implemented)

Ranked by how directly they address a plausible mechanism, **not** by demonstrated benefit.

| Rank | Candidate | Expected trade-off | Main risk | Test only if |
|---|---|---|---|---|
| 0 | Fix the measurement: patch, portfolio-level backtest with guard, cash rate | None to the rule | None | Always, first |
| 1 | Buffer around the averages, or N-day confirmation, on exits | Fewer whipsaws, later exits | Deeper drawdown in fast falls | Exits within 10% of the high usually re-enter higher |
| 2 | Faster re-entry than exit | More of recoveries | False starts in bear markets | Re-entry delay is a large share of the gap |
| 3 | Change how volatility targeting acts on volatile assets | More exposure | Larger losses in stress | It fails the test in section 6 |
| 4 | Keep the rule; describe it as drawdown control | Lower return in long rises | Users expect outperformance | Drawdown is lower at equal risk and Sharpe not clearly worse |

## 8. Testing plan, to fix before any test

**Protocol**

1. Apply item 0 and rerun. This is measurement, not tuning.
2. Choose at most one candidate and at most three settings, written down in advance.
3. Choose the setting on development only (2012 to 2017).
4. Run that one setting once on validation. No second attempt after seeing it.
5. Open 2022 onwards only after a validation pass.
6. A pass means eligible for 12 months of paper tracking, not adoption.

**Pass criteria**, against the current rule, on the equal-weight nine-sleeve portfolio. All
must hold in development and in validation.

| Criterion | Pass | Fail |
|---|---|---|
| Portfolio Sharpe difference | at least +0.10 | below +0.10 |
| Paired bootstrap 95% lower bound | above -0.10 | -0.10 or lower |
| Maximum drawdown | no more than 2 points deeper | more than 2 points |
| Breadth | Sharpe not worse in 6 of 9 assets and 3 of 5 classes | fewer |
| Doubled fees | Sharpe difference stays positive | zero or negative |
| Neighbouring settings | all improve | any worsens |
| Turnover | at most 1.5 times current | more |

These thresholds are proposals for you to accept or change **now**. They are a screen, not
proof: with this much data a true 0.10 improvement cannot be established statistically.
Validation results for the current rule have already been seen, and the lookbacks used the
whole history, so forward tracking is the only clean evidence.

## 9. Needed from you

Zip and attach the results from the project folder.

```powershell
Compress-Archive -Path results\trend_diagnostics, results\capital_utilization\per_asset.csv -DestinationPath results_for_review.zip
```

On macOS or Linux:

```bash
zip -r results_for_review.zip results/trend_diagnostics results/capital_utilization/per_asset.csv
```
