# Methodology: evaluating strategies without fooling yourself

Most backtests that look good are wrong. This page explains how StockForge tries not to
be, the protocol to follow before trusting a result, and a log of what has been tried.

## Principles built into the code

| Risk | What StockForge does |
|---|---|
| **Lookahead bias** | Indicators use only past data. Volatility rank is a rolling window. Channels use `.shift(1)`. A signal known at today's close is held from the *next* bar (`position = signal.shift(1)`). |
| **Optimistic fills** | `fill="close"` assumes you trade at the close that produced the signal. `fill="next_open"` trades at the next open and is the one to believe. Compare both. |
| **Ignoring costs** | Fees are charged on turnover (a long→short flip pays twice), shorts pay borrow. Stress the fee rate (10 bps vs 30 bps) to see how fragile a result is. |
| **Warm-up leakage** | Data before `EVAL_START` only warms indicators up; only the scored period counts. |
| **Bad data** | `data/validate.py` repairs unambiguous bad rows from Yahoo (zero opens, NaNs, price spikes that revert within 5 days) and prints what it did. Real crashes and splits are never removed, only flagged. Read the `[data]` messages and sanity-check buy & hold numbers before trusting a study. |
| **Idle cash** | `cash_rate` credits the uninvested part of the portfolio with a yield (default 0). Whenever it is set, Sharpe is measured **in excess of it** (for the strategy and buy & hold alike); otherwise a mostly-cash strategy would look good purely from interest. Buy & hold is always fully invested. |
| **Luck** | `sharpe_ci`, `random_timing_test` and `sharpe_diff_ci` in `portfolio/robustness.py` (see below). |

## Evaluation protocol

Follow this order before believing a result:

1. **Decide the idea and its parameters before looking at results.** Prefer conventional, documented parameters over fitted ones. Every variant you try raises the chance of a lucky winner.
2. **Test on a long history** (the robustness script uses ~20 years), not one stock over a few years.
3. **Test across many assets,** ideally diversified asset classes rather than hand-picked winners. Single stocks chosen with hindsight are survivor-biased.
4. **Split time into a tune period and a check period.** Choose settings on the first, report only the second. `research/frequency_sweep.py` does this for the original strategy; the dashboard's sweep tab warns about it.
5. **Use realistic fills and costs.** Report `next_open`, and re-run at a higher fee.
6. **Compare against baselines:** buy & hold, and a simple rule such as "close above the 200-day average". If a complicated strategy can't beat a one-line rule, use the one-line rule.
7. **Run the luck tests** (below). A good-looking Sharpe whose confidence interval includes 0 is not evidence.
8. **Look at drawdown and exposure, not just return.** A strategy that is invested 24% of the time can't be judged on the same terms as buy & hold.
9. **Paper trade** (see [PAPER_TRADING.md](PAPER_TRADING.md)) before risking real money.

## The luck tests

- **`sharpe_ci(returns)`:** block-bootstrap 95% interval for the annualised Sharpe ratio. If it includes 0, you can't tell the strategy from zero. With about 4 years of data the interval is roughly ±0.5 wide, so a Sharpe of 1.0 is hard to distinguish from 0.
- **`random_timing_test(result, fee)`:** keeps your exposure, holding periods and trade count, but circularly shifts the positions against the returns. The same shifts also test the drawdown: `p_drawdown` is the share of random timings whose worst drawdown was at least as shallow as the real one, so a small value means the drawdown reduction is unlikely to be luck. If the actual Sharpe sits inside the shifted distribution (high p-value), the timing added nothing; the return came from simply being invested. A p-value below about 0.10 is the minimum to be interested.
- **`sharpe_diff_ci(a, b)`:** paired bootstrap of Sharpe(a) − Sharpe(b) on the same dates. If the interval includes 0, the strategy's risk-adjusted return is not provably different from buy & hold. What it may still buy you is a smaller drawdown.

Multiple testing applies: with 14 tickers, one or two will look "significant" by chance alone.

## The scorecard

`python stockforge.py scorecard` is a quick screen: six pass or fail checks on one strategy over a list of stocks (Sharpe at least 1.0, bootstrap low estimate above 0, at least 100 trades, random-timing p below 0.05, two thirds of years positive, Sharpe above 0 with costs doubled). It builds on the same tools as the protocol above (next-open fills, a cost stress, the bootstrap, random timing) but answers a narrower question: *does this strategy show an absolute edge?*

How it relates to the protocol:
- The thresholds are heuristics, not statistics. **QUALIFIES means worth paper trading, not will make money.**
- It does not grade drawdown. A trend filter's value is smaller drawdowns, which show as "worst fall" in the information lines, so such a strategy can fail checks and still do its job. Use `research.robustness`, which tests the drawdown against random timing.
- `us_small` and `us_large` are today's large companies chosen with hindsight; that survivorship bias flatters every strategy and buy & hold. `etf_assets` (diversified asset classes) is the honest list.
- Out of sample only counts if the settings were chosen before looking at the period, and every strategy you grade adds to the multiple-testing problem.
- With `--cash-rate`, every Sharpe is in excess of cash, as everywhere else.

## Metrics glossary

| Metric | Meaning |
|---|---|
| `total_return` / `annual_return` | Growth of equity over the scored period, total and annualised. |
| `sharpe` | Mean daily return ÷ its standard deviation × √252. Plain total-return Sharpe by default. If a cash yield is set (`CASH_RATE` / `--cash-rate`), it is computed in excess of that rate. |
| `max_drawdown` | Worst peak-to-trough fall in equity. |
| `exposure` | Average absolute position, i.e. the share of time (and size) you are invested. |
| `turnover/yr` | Total position change per year; multiply by the fee rate for the annual cost drag. |
| `buy_hold_*` | The same metrics for simply holding the asset over the same period. |

## Research log

Results are from the project's `research.robustness` runs (2006–now, next-open fills, 10 bps unless stated). Numbers will move as data refreshes.

| Question | Finding |
|---|---|
| Does the original regime-gated strategy have an edge? | No. About 0% a year as a diversified portfolio. Negative after 30 bps. No single ticker beat random timing at p < 0.10. |
| Does shorting help? | No. Long+short lost money in every test, including on a stock that tripled (GOOGL, 2023→). |
| Why is the original so weak? | It is invested only ~23% of the time. Each sub-strategy trades in one regime only, about 20% of days are blocked as CRISIS by construction (percentile rank), and its position turns over about 16 times a year, so costs bite. |
| Does a simple trend filter hold up? | As a **portfolio** of diversified assets, yes, as drawdown control (roughly 30–85% of buy & hold's return depending on variant, far shallower drawdowns, similar or slightly lower Sharpe). On single stocks it beat buy & hold on Sharpe 0 of 14 times since 2015. |
| With cash earning a flat 5.88% (Sharpe in excess of it)? | The original strategy has a negative Sharpe everywhere and is significantly **worse** than buy & hold (ETF portfolio Sharpe difference −0.73, 95% interval [−1.17, −0.28]); its return is almost entirely the cash interest. For the trend filters (ETF portfolio, full history) the Sharpe difference versus buy & hold ranges from −0.02 (200-day) to −0.16 (vol-targeted) and every interval includes 0, so their risk-adjusted return is indistinguishable from buy & hold's. Since 2015 they trail on return (200-day: 8.0% vs 11.0% a year) and Sharpe (0.28 vs 0.47) while roughly halving the maximum drawdown. |
| Do trend filters beat random timing on Sharpe? | No: 1–2 of 14 tickers at p < 0.10 (chance alone gives about 1–2), at both 3% and 5.88% cash. |
| Does the drawdown reduction beat random timing? | Yes, clearly (3% cash run): 8–10 of 14 tickers at p < 0.10, where chance gives about 1–2. Median worst drawdown: 200-day filter −34% vs −52% for random timing with the same exposure; 50/100/200 −34% vs −49%; vol-targeted −15% vs −27%. The ETF portfolio still shows it since 2015 (200-day: −12.5% vs −21% for buy & hold), so it isn't only a 2008 effect. Caveats: the tickers share the same crashes, so 14 tickers are not 14 independent tests, and worst drawdown rests on a handful of episodes (2008, 2020, 2022). |
| Bottom line so far | A long-only multi-asset trend filter gives roughly buy-and-hold-like risk-adjusted returns (paired Sharpe difference indistinguishable from 0 at 3% and 5.88% cash) with substantially smaller drawdowns that are not luck. It does **not** show excess return, and since 2015 it has trailed buy & hold on return (200-day filter on ETFs: 7.1% vs 11.0% a year at 3% cash). The original regime-gated strategy is significantly worse than buy & hold. |
| Is the 5.88% cash rate realistic? | Only partly. A flat 5.88% across 2006–now flatters strategies on US-listed assets in the near-zero-rate years (roughly 2009–2015), and Indian and US short-term rates differ. Re-run at several rates (for example 0%, about 3%, and your own) and trust only conclusions that hold across all of them. |
| India-tradable ETFs (NIFTYBEES.NS, GOLDBEES.NS, BANKBEES.NS)? | **No usable result yet.** First attempt: infinite returns and −93% buy & hold drawdowns from zero opens and bad prices in the Yahoo data. After the zero-open fix two problems remained: (1) all three tickers show a bad price window around 2019-12-19 to 2019-12-23 (the −93% buy & hold drawdown), which the validator missed because it only handled one-day spikes (it now handles windows of up to 5 days); (2) Yahoo's history for these ETFs appears to start in 2009 (zero opens from 2009-01-02), so the "2006–2014" period is really 2009–2014, a bull run with no 2008 crash, which says nothing about crash protection. `^NSEI` (an index, not tradable) goes back further if you want India-specific evidence that includes 2008. |
| India only (`^NSEI`, 2007-09 to now, 5.88% cash)? | Same pattern as the global basket. The Sharpe difference vs buy & hold is indistinguishable from 0 for all three trend variants (200-day −0.07 [−0.51, 0.33]; 50/100/200 +0.03 [−0.37, 0.39]; vol-targeted −0.04 [−0.48, 0.39]). The drawdown reduction beats random timing: worst drawdown −23% (200-day), −15% (50/100/200) and −9.5% (vol-targeted) vs −53%, −49% and −37% for random timing at the same exposure (p = 0.016, 0.002, 0.012). In 2007–2014, which includes 2008, buy & hold fell −60% while the 200-day and 50/100/200 filters fell about −15% to −16% (vol-targeted −6.5%). Since 2015 they trail on return (200-day 6.0% vs 10.2% a year). Caveats: one series; the drawdown benefit rests largely on one crash; `^NSEI` is a price index (dividends excluded, which slightly understates buy & hold) and is not tradable. |
| Is 200 days a lucky window? (SPY, QQQ, EFA, TLT, GLD, ^NSEI; 3% cash; next-open, 10 bps) | No. As an equal-weight portfolio, windows from 100 to 250 days sit on a plateau: Sharpe 0.63–0.74 in 2006–14 and 0.49–0.68 in 2015–now, worst drawdown −8% to −13%, against buy & hold's −42% and −21%. The best window differs by period (150 days in 2015–now, 175–250 in 2006–14), so no single window is the answer and 200 is mid-plateau, not a spike. Short windows are worse (50 days: Sharpe 0.35 and 0.45, about 17–18 turnovers a year per ticker vs 7–8 for 200 days, so whipsaw and costs hurt); very long ones fade slowly (300 days: 0.67 and 0.50). Since 2015 no window beat buy & hold's Sharpe (0.73; the best was 150 days at 0.68). Exploratory and in-sample: do not retune to the best window of this sweep. |
| Walk-forward: re-choosing the window every year from past data only? (SPY, QQQ, EFA, TLT, GLD, ^NSEI; out-of-sample 2013 to 2026-12; next-open, 10 bps) | Re-tuning neither clearly helps nor hurts, and the drawdown advantage holds out of sample. With 3% cash and expanding 8-year training the same window (175 days) was chosen all 14 years: walk-forward 8.4% a year, Sharpe 0.77, max drawdown −10.7%, vs fixed 200-day 8.0% / 0.70 / −12.5% and buy & hold 11.5% / 0.80 / −21.0%. With 5.88% cash and rolling 8-year training the windows chosen were 125, 150 or 175 days (all inside the earlier plateau): walk-forward 9.6% / 0.52 / −9.9% vs fixed 200-day 8.9% / 0.41 / −11.4% and buy & hold 11.5% / 0.53 / −21.0%. Paired Sharpe difference, walk-forward minus fixed 200-day: +0.07 [−0.02, 0.16] and +0.11 [−0.01, 0.22]; minus buy & hold: −0.03 [−0.36, 0.29] and −0.01 [−0.34, 0.30]. Every interval includes 0: tuning adds nothing provable, and risk-adjusted return is indistinguishable from buy & hold, with about half the drawdown and a lower return. Caveats: it tests the single moving-average window, not the 50/100/200 vote or the vol-targeted variant that `signals` uses; the design and universe were chosen after earlier in-sample studies on the same history; 2013 to 2026 is a strong bull market, which is hard for trend filters. |
| Scorecard baseline (reported by a contributor; not reproduced here)? | The original regime-gated long-only strategy on 25 large US stocks from 2023 (equal weight, next-open, 10 bps) scored Sharpe 1.23 and passed 5 of 6 checks, failing random timing (p = 0.70): the Sharpe is exposure in a strong bull market, not timing skill. It returned 5.9% a year against 26.6% for buy & hold, with a worst fall of −7.0% against −18.8%. The stock list is hindsight-picked, which flatters both. |
| Does a rebalance band help the live rule? | The script exists (`python stockforge.py bandstudy`) but its real-data results are not recorded here yet. Expectation to check: a small band removes most trade days with little change in Sharpe or drawdown, at 10 and 30 bps. |
| Walk-forward on the rule `signals` uses (`--rule vote`)? | The script exists but its real-data results are not recorded here yet. Expectation to check: walk-forward is no better than the fixed live rule, and the drawdown advantage over buy & hold persists out of sample, as it did for the single moving-average window. |
| Does filtering the 20/50 crossover help? | Not tested on real data yet. The filtered variant (`sma_crossover_filtered`: ADX, ATR separation, RSI, MACD, volume entry gates; exits unfiltered) exists so the claim can be tested against the raw `sma_crossover` baseline with the scorecard and robustness tools. On synthetic data only, the gates cut entries sharply in mean-reverting chop (about 20 raw position changes down to 4 on one 800-day fixture) and delayed first entries in trends (trading lag for fewer whipsaws); the RSI, MACD and volume layers on their own barely changed trades, since they mostly echo the cross. Conventional thresholds fixed in advance (ADX 20 from `ADX_RANGE`, half an ATR of separation), deliberately not fitted to the fixtures. |
| Does volatility targeting help? | Per-ticker average drawdown falls to about −16% (from −30 to −36% for the plain trend filter), but return and exposure also fall sharply (34–39% exposure). Fine if smoothness is the goal; the gain is smaller at portfolio level since 2015. |
| Are the findings regime-dependent? | Yes. 2006–14 contains 2008, which favours trend following. 2015–now is mostly a bull market, which penalises it. |

Results above assume 0% on cash. Not yet done: a time-varying cash rate (it is currently one flat number), an India-tradable universe test, recorded results for `walk_forward --rule vote` and for `bandstudy` (both scripts exist), and a tune/check split inside the dashboard sweep. See [ROADMAP.md](ROADMAP.md).
