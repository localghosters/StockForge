"""Text for the dashboard's contextual help popovers (the small ? icons).

Pure data: no Streamlit import, so it can be tested on its own (tests/test_help_text.py).
Every entry describes what the code in this repository actually does. Defaults and
thresholds are read from config.py and the scorecard constants, so the text follows them if
they change. Entries explain terms; none of them is investment advice.

Each entry has a title, what the thing is or does, optionally a list of terms (for tables),
why you would use it (or how to read it, for metrics) and anything worth knowing.
"""

import secretshield

from dataclasses import dataclass

import config
from data.universe import UNIVERSES
from portfolio import scorecard as sc


@dataclass(frozen=True)
class Help:
    title: str
    what: str
    why: str = ""
    note: str = ""
    terms: tuple = ()          # ((term, explanation), ...) shown as a short list
    why_label: str = "Why use it"


def _metric(title, what, read, note=""):
    return Help(title, what, read, note, why_label="How to read it")


_LOOKBACKS = "/".join(str(n) for n in config.LIVE_LOOKBACKS)
_UNI = {k: len(v) for k, v in UNIVERSES.items()}
_DRAWDOWN_REDUCTION = abs(config.LIVE_DRAWDOWN_REDUCTION) * 100
_DRAWDOWN_REACTIVATION = abs(config.LIVE_DRAWDOWN_REACTIVATION) * 100

HELP = {
    # ------------------------------------------------------------------ whole app
    "app_start": Help(
        "Where to start",
        "Press Run backtest in the sidebar, then read Backtest Overview. A backtest replays a rule on past "
        "prices. Paper tracking, Monitoring and Scorecard sit beside it. The Advanced Dashboard section "
        "below holds everything else, including Today's signals (which, like Paper tracking, uses the "
        "basket in config.py), Ticker detail, Trades & export and Parameter sweep. The Scorecard has its own "
        "stock list and uses a few sidebar settings. Portfolio research is a separate multi-asset backtest "
        "with its own basket and allocation controls.",
        "Click any ? icon for a short explanation of the control, number or table next to it.",
        "Nothing here places orders, and past results do not guarantee future results. This is not financial advice.",
    ),

    # ----------------------------------------------------- predictive and risk
    "predictive_tab": Help(
        "Predictive and advanced-risk research",
        "Runs an interpretable chronological model study and shows stop/risk configuration for research.",
        "Use it to inspect out-of-sample fold behavior before considering whether a model or protective rule has any value.",
        "No model forecast or stop automatically changes a live signal or portfolio allocation.",
    ),
    "prediction_ticker": Help(
        "Prediction ticker",
        "The Yahoo Finance symbol used for lagged-price features and future targets.",
        "Choose one instrument and report its folds separately; pooled multi-asset forecasts need a later cross-sectional design.",
        "Data is historical and may contain missing observations or feed issues.",
    ),
    "prediction_target": Help(
        "Prediction target",
        "The future quantity to predict: return, direction or realized volatility.",
        "Targets are shifted by the horizon so each row uses only historically available feature data.",
        "Target definitions do not imply that future values are predictable.",
    ),
    "prediction_horizon": Help(
        "Forecast horizon",
        "Number of trading periods ahead represented by the target.",
        "Longer horizons need enough overlapping observations and may become harder to distinguish from baselines.",
        "There is no horizon for which a model is assumed reliable.",
    ),
    "prediction_train": Help(
        "Training observations",
        "The number of earliest complete observations used to fit each first fold.",
        "A larger training window can reduce variance, but expanding-window support can keep stale structure.",
        "Preprocessing is fit within each training fold, never from future test observations.",
    ),
    "prediction_test": Help(
        "Test observations",
        "The held-out chronological observations scored after each training fold.",
        "Fold scores expose time variation instead of one optimistic aggregate result.",
        "Test tuning repeatedly can recreate in-sample overfitting.",
    ),
    "run_predictive": Help(
        "Run predictive walk-forward",
        "Downloads or loads one ticker and reports chronological fold metrics for the selected target.",
        "Re-run only after deciding the model, horizon and fold sizes before reviewing results.",
        "Good fit does not establish practical trading value.",
    ),
    "prediction_metrics": Help(
        "Walk-forward aggregate metrics",
        "Mean fold-level regression or classification metrics.",
        "Use fold-level dispersion and baseline comparisons rather than the mean alone.",
        "Returns and probabilities are estimates, not forecasts guaranteed to recur.",
    ),
    "prediction_folds": Help(
        "Walk-forward folds",
        "The test period and metrics for each chronological model fit.",
        "Look for stable signs across folds and compare against simple baselines.",
        "A short test history is especially unstable.",
    ),
    "trailing_stop": Help(
        "Profit-activated trailing stop",
        "A position begins inactive, activates after a profit threshold, and only then places a trailing protective level.",
        "Adaptive ATR or volatility distance can respond to market conditions, but neither method is universally optimal.",
        "Close-only data cannot represent intraday trigger order or overnight gaps; stop-loss protection does not eliminate loss.",
    ),
    "stop_activation": Help(
        "Stop activation threshold",
        "The profit above entry required before the stop becomes active.",
        "A positive threshold avoids a protective stop being armed immediately after entry.",
        "It does not guarantee a lock-in or prevent an entry-period loss.",
    ),
    "stop_method": Help(
        "Trailing method",
        "Fixed, ATR or rolling-volatility stop distance.",
        "ATR and volatility distances use past observations only; fixed distance is simpler and arbitrary.",
        "Choice and bounds should be selected outside the reported test period.",
    ),
    "stop_distance": Help(
        "Fixed trailing distance",
        "Fallback or fixed percentage below the favorable high for the active stop.",
        "Controls how quickly the stop rises under a fixed methodology.",
        "No fixed value is guaranteed appropriate in every market regime.",
    ),
    "stop_execution": Help(
        "Stop execution data",
        "Choose close-only or OHLC stop processing.",
        "OHLC uses daily open/high/low/close for gap and intraday trigger checks; close-only cannot infer an intraday crossing.",
        "OHLC stop execution uses next-open position entries. Bar data cannot establish order between every intraday high and low; those cases are flagged ambiguous.",
    ),
    "stop_fee": Help(
        "Stop simulation fee",
        "Cost charged per unit of position turnover, including entry and stop exit.",
        "Costs can make a protective rule less attractive, especially when it repeatedly exits and re-enters.",
        "A flat fee is not a spread, market impact or broker-specific execution model.",
    ),
    "run_stop_sim": Help(
        "Simulate trailing stop",
        "Runs an always-long historical simulation on the selected ticker using the configured profit-activated stop.",
        "Inspect stop events, gaps and ambiguous bars alongside the equity result.",
        "Historical stop simulations do not guarantee loss limits or future fills.",
    ),
    "stop_results": Help(
        "Stop events and ambiguous bars",
        "Lists activations, stop exits and OHLC bars whose event order cannot be established.",
        "Ambiguous bars are not silently treated as exact trigger-price fills.",
        "Close-only results do not model intraday movements.",
    ),
    "portfolio_drawdown_guard_enabled": Help(
        "Enable portfolio drawdown guard",
        "Applies the portfolio-level exposure reduction rule to the allocation simulation.",
        f"The default guard halves exposure after a {_DRAWDOWN_REDUCTION:g}% drawdown and restores it above "
        f"{_DRAWDOWN_REACTIVATION:g}%.",
        "It uses prior simulated equity only; it is not a stop order and cannot prevent losses.",
    ),
    "advanced_risk_controls_enabled": Help(
        "Enable additional portfolio controls",
        "Applies optional exposure, periodic-loss, volatility-target and holding-period rules to the selected portfolio simulation.",
        "These controls can reduce exposure or suspend simulated positions when prior outcomes or configured limits warrant it.",
        "Controls use prior realized returns only. They are simulations, not guarantees, and can affect turnover and fees.",
    ),
    "risk_max_position": Help(
        "Risk max position",
        "Upper bound on each active asset weight after allocation.",
        "Caps single-asset exposure independently of the optimizer's allocation method.",
        "Risk controls override allocation sizing when the limits bind.",
    ),
    "risk_max_exposure": Help(
        "Risk max exposure",
        "Maximum total long exposure after risk controls.",
        "Leaves the residual in cash when the cap is below one.",
        "Any cash yield and turnover fees still follow the portfolio settings.",
    ),
    "risk_drawdown": Help(
        "Drawdown reduction threshold",
        "Drawdown from the highest historical simulated equity at which exposure is reduced.",
        "The multiplier below remains in force until drawdown recovers to half of the reduction threshold.",
        "Only prior equity is used for each decision; the trigger does not prevent losses.",
    ),
    "risk_reduced_exposure": Help(
        "Reduced exposure",
        "Fraction of the otherwise-selected exposure retained after drawdown protection activates.",
        "A value of 0.5 halves exposure while the drawdown lock is active.",
        "Exposure reduction changes turnover and incurs the configured rebalance costs.",
    ),
    "risk_daily_loss": Help(
        "Daily loss threshold",
        "Daily portfolio loss that suspends the next eligible simulated period.",
        "The loss is observed from a completed return before applying the suspension.",
        "Cooldown and week/month boundaries determine when exposure can resume.",
    ),
    "risk_weekly_loss": Help(
        "Weekly loss threshold",
        "Compounded return threshold for the current calendar week.",
        "A breach can suspend exposure until that calendar week ends.",
        "The portfolio engine uses only completed prior periods to decide.",
    ),
    "risk_monthly_loss": Help(
        "Monthly loss threshold",
        "Compounded return threshold for the current calendar month.",
        "A breach can suspend exposure until that calendar month ends.",
        "The portfolio engine uses only completed prior periods to decide.",
    ),
    "risk_vol_target": Help(
        "Portfolio volatility target",
        "Annualized trailing realized portfolio volatility used to scale exposure.",
        "Scaling is estimated from prior simulated returns and clipped by configured exposure limits.",
        "Volatility estimates are backward-looking and can change abruptly.",
    ),
    "risk_holding_period": Help(
        "Maximum holding periods",
        "Maximum consecutive simulated periods an individual asset remains held before a protective exit.",
        "The asset is kept flat for the configured cooldown before allocation can resume.",
        "This is a time-based rule, not an assessment of asset quality.",
    ),
    "risk_cooldown": Help(
        "Holding cooldown periods",
        "Number of periods an asset remains flat after reaching its maximum holding duration.",
        "Cooldown delays re-entry and is independent of the scheduled portfolio rebalance frequency.",
        "The cooldown applies in the backtest, not paper-trading execution.",
    ),
    "portfolio_risk_events": Help(
        "Protective risk-control events",
        "Dates and reasons when a portfolio risk limit scaled exposure, suspended trading, warned about concentration or exited after a holding limit.",
        "The log is useful for checking the control timing and turnover impact.",
        "Events are simulated using prior information; controls do not guarantee loss bounds.",
    ),

    # -------------------------------------------------------------------- sidebar
    "tickers": Help(
        "Tickers",
        "The stocks to backtest. The list comes from TICKERS in config.py "
        "(Yahoo Finance symbols; NSE-listed stocks end in .NS).",
        "Each ticker is backtested on its own, so you can compare how the same rules behave on different stocks.",
        f"Prices are downloaded from {config.START_DATE} and stored in a local database. Prices are adjusted "
        "for splits and dividends.",
    ),
    "extra_tickers": Help(
        "Extra tickers",
        "Additional Yahoo Finance symbols, separated by commas, added to the tickers picked above "
        "(for example TCS.NS, NVDA). They are converted to upper case and duplicates are ignored.",
        "Test a stock that is not in the default list without editing config.py.",
        "A symbol with no data is skipped with a warning when you run the backtest.",
    ),
    "scored_from": Help(
        "Scored from",
        "The first day that counts in the results. Data before this date is still used, but only to warm up "
        "indicators such as the 200-day average, so the rule has enough history on day one.",
        "Choose the period you want to judge. Results are measured only from here to the latest price.",
        "A strategy only counts as tested out of sample if you chose its settings before looking at this "
        "period. Adjusting settings until this period looks good is overfitting. The Scorecard tab also "
        "starts here.",
    ),
    "capital": Help(
        "Starting capital",
        "The amount the equity curve starts from, in whatever currency the stock trades in.",
        "Only changes how the equity numbers look.",
        "Positions are fractions of the portfolio and fees are percentages, so changing this does not change "
        "returns, Sharpe or drawdowns.",
    ),
    "fee": Help(
        "Fee rate",
        "The cost charged on every change in position, as a fraction of the amount traded. "
        "0.001 means 0.1%. Moving from fully invested to flat pays it once; flipping from long to short "
        "pays it on both legs.",
        "A proportional transaction-fee assumption. Active rules trade often, so costs can turn a "
        "good-looking result into a poor one.",
        "It is not a model of your broker or taxes. Configure spread and slippage separately; try "
        "doubling each assumption to stress the result.",
    ),
    "spread_bps": Help(
        "Spread (basis points)",
        "Adds half the configured spread against the trade on each side of the fill.",
        "A larger spread makes simulated execution less favorable.",
        "Zero by default. This is a simulated estimate, not a measured historical spread.",
    ),
    "slippage_bps": Help(
        "Slippage (basis points)",
        "Adds an adverse price adjustment on each simulated trade, separate from the fee rate.",
        "A larger value reduces simulated results.",
        "Zero by default; configure a market- and liquidity-appropriate estimate.",
    ),
    "shorting": Help(
        "Allow shorting",
        "Lets the original regime-gated strategy bet on a price falling (a short position, shown as "
        "-1) as well as rising.",
        "Shows whether the original strategy does better or worse when it can profit from declines.",
        "It only affects the original strategy. The trend filters are long-only and ignore it. A short can "
        "lose more than the amount invested, and it pays the short borrow rate below.",
    ),
    "strategy": Help(
        "Strategy",
        "The rule that decides how much to hold each day. It applies to Backtest Overview, Ticker detail and "
        "Trades & export.",
        "",
        "",
        terms=(
            ("Regime-gated (original)",
             "Detects the market regime from the stock's own prices. In a TREND regime it uses a breakout rule; "
             "in a RANGE regime it uses a mean-reversion rule; in other regimes it stays out."),
            ("Trend filter 50/100/200",
             "Long-only. The position is the share of the 50, 100 and 200-day averages the price is above "
             "(0, one third, two thirds or fully invested)."),
            ("Trend filter + 10% vol target",
             "The same trend vote, scaled down when the stock's recent volatility is above 10% a year. It "
             "never goes above fully invested."),
        ),
    ),
    "fill": Help(
        "Fill model",
        "The price at which the simulated trades happen after a signal.",
        "Decides how realistic the backtest is.",
        "",
        terms=(
            ("Next close",
             "A signal generated from one day's close is filled at the following available close. This supports "
             "close-only data without using the signal bar's price as its fill."),
            ("Next open",
             "Trades at the next day's opening price, which is what you could actually do after seeing the close."),
        ),
    ),
    "cash_yield": Help(
        "Cash yield (annual)",
        "The yearly interest earned on the part of the portfolio that is not invested. "
        "0.03 means 3%.",
        "Fair comparison for strategies that sit in cash often. Buy & hold is always fully invested, so it "
        "earns no cash yield.",
        "Sharpe is then measured in excess of this rate. The default is CASH_RATE in config.py. "
        "Use a short-term rate for the stock's own currency.",
    ),
    "borrow": Help(
        "Short borrow rate",
        "The yearly cost of holding a short position, charged daily on the size of the short.",
        "Short sellers borrow shares and pay to do so, so it is a real drag.",
        "Only available when Allow shorting is on.",
    ),
    "regime_thresholds": Help(
        "Regime thresholds",
        "The rules that label every day as a regime. TREND: ADX at or above the trend threshold. "
        "RANGE: ADX at or below the range threshold. CRISIS: volatility at or above the cap, which overrides "
        "the others. Days in between are NEUTRAL, and the first days are WARMUP.",
        "Regimes switch strategies on and off in the original strategy and colour the price chart.",
        "They also colour the chart and fill the regime table for the trend-filter strategies, which "
        "do not use them to trade. Keep the range threshold below the trend threshold.",
    ),
    "adx_trend": Help(
        "ADX trend",
        "ADX (Average Directional Index, 14 days) is a 0 to 100 measure of how strong a trend is, whatever its "
        "direction. A day is labelled TREND when ADX is at or above this number.",
        "Raise it to call fewer days a trend and be pickier; lower it to allow weaker trends.",
        "The breakout strategy only trades in TREND regimes. ADX says nothing about whether the trend is up or down.",
    ),
    "adx_range": Help(
        "ADX range",
        "A day is labelled RANGE (sideways market) when ADX is at or below this number.",
        "The mean-reversion strategy only trades in RANGE regimes.",
        "Days with ADX between the two thresholds are NEUTRAL and the original strategy holds nothing.",
    ),
    "vol_cap": Help(
        "Volatility cap (percentile)",
        "Volatility is the size of the stock's recent daily moves. Each day's 20-day volatility is ranked "
        "against the past year (252 trading days). If the rank is at or above this cap, the day is labelled "
        "CRISIS. At 0.80, the days when volatility is among the highest 20% of the past year are CRISIS.",
        "Keeps the original strategy out when markets are unusually turbulent.",
        "It is a relative ranking against the stock's own recent history, not a fixed volatility level. "
        "CRISIS overrides TREND and RANGE.",
    ),
    "entry_window": Help(
        "Breakout entry window",
        "In a TREND regime the rule buys when the close rises above the highest high of the previous N days "
        "(and shorts below the lowest low when shorting is allowed). This sets N in trading days.",
        "A longer window waits for a bigger breakout, so it trades less and enters later.",
        "Original strategy only.",
    ),
    "exit_window": Help(
        "Breakout exit window",
        "A breakout long position is closed when the close falls below the lowest low of the previous N days. "
        "This sets N in trading days.",
        "A shorter window exits faster and protects gains sooner, but is shaken out more easily.",
        "Original strategy only. A change of regime can also close the position.",
    ),
    "rsi_entry": Help(
        "Mean-reversion RSI entry",
        "In a RANGE regime the rule buys after a sharp dip: when the 2-day RSI (a 0 to 100 gauge of very "
        "recent buying versus selling pressure) falls below this number. With shorting it sells when RSI "
        "is above 100 minus this number.",
        "Lower values wait for a deeper dip, so there are fewer but more extreme entries.",
        "Original strategy only.",
    ),
    "mr_exit": Help(
        "Mean-reversion exit window",
        "A mean-reversion long position is closed when the close rises above its average of the last N days.",
        "A short window takes small bounces quickly; a longer one waits for a fuller recovery.",
        "Original strategy only.",
    ),
    "run_backtest": Help(
        "Run backtest",
        "Runs the strategy on every selected ticker with the current sidebar settings and fills the "
        "Backtest Overview, Ticker detail, Trades & export and Parameter sweep tabs.",
        "",
        "Changing a setting does nothing until you press this. The first run for a ticker downloads its "
        "prices, which can take a while. Each press replaces the previous results.",
    ),

    # ---------------------------------------------------------- Today's signals
    "today_tab": Help(
        "Today's target weights",
        "For each asset in the basket the dashboard checks whether its price is above its moving averages "
        f"({_LOOKBACKS} days by default). The share of averages it is above becomes the asset's trend score "
        "(0 to 1) and each asset gets up to an equal share of the portfolio, scaled by that score and the "
        "volatility target. After 60 paper-trading days, a portfolio drawdown of "
        f"{_DRAWDOWN_REDUCTION:g}% halves target weights until recovery above "
        f"{_DRAWDOWN_REACTIVATION:g}%. What is not invested is cash.",
        "Gives a rule-based target allocation to follow on paper.",
        "Run it after the market closes. No orders are placed.",
    ),
    "basket": Help(
        "Basket",
        "The default (LIVE_TICKERS in config.py) is nine US-listed ETFs: SPY and QQQ (US stocks), "
        "EFA and EEM (developed and emerging markets), TLT and IEF (long- and intermediate-term US "
        "Treasuries), GLD (gold), VNQ (US real estate) and DBC (commodities).",
        "A basket of different asset types is what the trend-filter research in this project is based on.",
        "Each asset gets an equal share of the portfolio, so adding or removing assets changes every weight.",
    ),
    "live_extra": Help(
        "Extra tickers",
        "More Yahoo Finance symbols, separated by commas, added to the basket for this run.",
        "Include an instrument you trade that is not in the default basket.",
        "A ticker needs about a year of price history (250 trading days), otherwise it is skipped.",
    ),
    "vol_target": Help(
        "Vol target (0 = off)",
        "Volatility is how much an asset's price swings. A volatility target of 0.10 aims for about 10% a "
        "year. If an asset has been more volatile than the target over the last 60 days, its score is scaled "
        "down in proportion.",
        "Holds less of assets that have become jumpy.",
        "It only ever reduces exposure and never goes above fully invested. Enter 0 to switch it off. "
        "The default is LIVE_VOL_TARGET in config.py.",
    ),
    "band": Help(
        "Rebalance band (0 = off)",
        "Without a band the score can drift by tiny amounts every day. With a band, the score logged last "
        "time is kept unless the new score has moved by more than this amount (on the 0 to 1 scale).",
        "Cuts small trades and the fees that come with them.",
        "It works from your signal log, so it needs earlier logged runs. A full exit (score 0) always goes "
        "through. Held assets are marked in the band_held column. The default is LIVE_BAND in config.py.",
    ),
    "log_it": Help(
        "Append to the signal log",
        "Saves each asset's result for this run to results/signals_log.csv, with the date.",
        "The Paper tracking tab follows this log, so signals have to be logged to be tracked. It also adds the "
        "prev_weight and changed columns.",
        "Every press of Compute adds rows, so running it several times a day logs it several times "
        "(the tracker uses the latest run for each date).",
    ),
    "compute_signals": Help(
        "Compute today's signals",
        "Downloads about two years of recent prices for each asset, computes the trend scores and target "
        "weights, and optionally logs them.",
        "",
        "Prices are cached for 15 minutes. Run it after the market closes, otherwise the latest price may "
        "be from the previous day.",
    ),
    "m_invested": _metric(
        "Invested",
        "The part of the portfolio the rule wants in assets, which is the sum of all target weights.",
        "100% means fully invested. A lower number means the rule is holding back, because some assets are "
        "below their averages or have been volatile.",
    ),
    "m_cash": _metric(
        "Cash",
        "The part of the portfolio left uninvested: 100% minus Invested.",
        "A high figure means many assets are below their trend averages.",
    ),
    "signals_table": Help(
        "Target weights table",
        "One row per asset.",
        "",
        "",
        terms=(
            ("ticker", "The instrument."),
            ("last_date", "The date of the newest price used."),
            ("close", "The last closing price."),
            ("sma200_gap", "How far the close is above (positive) or below (negative) its 200-day average, "
                           "as a fraction. 0.05 means 5% above."),
            ("signal", "The trend score from 0 to 1 (after any volatility target and band)."),
            ("weight", "The target share of the whole portfolio: signal divided by the number of assets."),
            ("prev_weight", "The weight in the previous logged run. Shown when logging is on."),
            ("changed", "True if the weight moved by more than 1 point since the previous run."),
            ("band_held", "True if the rebalance band kept last time's score."),
        ),
    ),
    "weights_chart": Help(
        "Target weights chart",
        "A bar for each asset showing its target weight.",
        "A quick view of where the rule wants the portfolio.",
        "The bars add up to the Invested figure, not 100%.",
    ),
    "sizing": Help(
        "Position sizing",
        "Turns the target weights into money amounts and whole-share trades. Enter your portfolio value "
        "(cash plus holdings) and optionally what you hold now, one TICKER,shares per line.",
        "Shows roughly what moving to the targets would involve.",
        "Uses last-close prices and assumes one currency for every ticker. Shares are rounded down to whole "
        "shares, trades smaller than 0.5% of the portfolio are ignored, and the cost estimate uses "
        "the live fee rate in config.py. If you give holdings but no value, the value is worked out from the holdings. "
        "Holdings that are not in the basket are left out of the plan. No orders are placed.",
        terms=(
            ("target_weight / target_amount", "The target share and its money value."),
            ("current_shares / current_weight", "What you hold now and its share of the portfolio."),
            ("target_shares", "Whole shares needed to match the target."),
            ("trade_shares / trade_amount", "Shares and money to buy (positive) or sell (negative)."),
            ("action", "BUY, SELL, hold, or below min trade."),
        ),
    ),

    # ----------------------------------------------------------- Paper tracking
    "paper_tab": Help(
        "Paper portfolio vs buy & hold",
        "Replays the signals you have logged as if you had followed them, and compares the result with "
        "equal-weight buy & hold of the same assets.",
        "Shows how the rule does on data it has not seen, with no money at risk.",
        "Weights decided at a close take effect at the next open, and every change pays the fee. Days when "
        "you did not log signals keep the previous weights. A few weeks of results say almost nothing, so "
        "judge over months.",
    ),
    "p_fee": Help(
        "Fee rate (tracker)",
        "The cost charged on every change in weights in the paper simulation, as a fraction of the amount "
        "traded. 0.001 means 0.1%.",
        "Keeps the paper result honest about trading costs.",
        "Separate from the sidebar fee, which belongs to the backtest tabs. The default is LIVE_FEE_RATE in config.py.",
    ),
    "p_cash": Help(
        "Cash yield (tracker)",
        "The yearly interest the simulation credits on the uninvested part of the paper portfolio.",
        "Fairer when the rule holds a lot of cash.",
        "Buy & hold is always fully invested and earns none. Separate from the sidebar setting.",
    ),
    "update_tracker": Help(
        "Update tracker",
        "Reconstructs daily targets from the configured live trend rule before your first logged signal, "
        "then follows your logged signals and runs the paper simulation.",
        "",
        "The reconstructed period is hypothetical, not actual paper-trading performance. Historical drawdown-guard "
        "adjustments cannot be recovered from the log. A signal log is still required, so run Compute today's "
        "signals with logging on first.",
    ),
    "m_paper_total": _metric(
        "Paper total return",
        "How much the paper portfolio gained or lost over the displayed period, after fees. "
        "The small number underneath is the difference from buy & hold, in percentage points.",
        "Positive means a gain. Compare it with buy & hold, but only over a long enough period.",
    ),
    "m_bh_total": _metric(
        "Buy & hold total",
        "The return of holding all the same assets in equal weights over the same days, rebalanced daily.",
        "The yardstick for the paper return. A trend rule often earns less in a rising market and tries to lose less in a falling one.",
    ),
    "m_paper_dd": _metric(
        "Paper max drawdown",
        "The biggest fall of the paper portfolio from a previous high point to a later low.",
        "-10% means at worst it was 10% below its best value so far. Smaller falls are easier to live with.",
        "A short history may not include a real market fall.",
    ),
    "m_bh_dd": _metric(
        "Buy & hold max drawdown",
        "The same measure for equal-weight buy & hold.",
        "Compare it with the paper drawdown. Limiting drawdowns is the main aim of a trend filter.",
    ),
    "paper_chart": Help(
        "Equity and drawdown chart",
        "The top panel shows the value of the paper portfolio and of buy & hold, both starting at 1. "
        "The bottom panel shows how far each is below its previous high.",
        "Shows when and how deeply each one fell.",
        "Hover for exact values. Click a legend name to hide or show a line. Drag to zoom and double-click "
        "to reset.",
    ),
    "paper_line": Help(
        "Summary line",
        "A short recap under the chart.",
        "",
        "",
        terms=(
            ("trading days", "Days in the simulation, from the first signal to the latest price."),
            ("logged signal dates", "Number of different dates in your signal log."),
            ("average invested", "The average share of the portfolio held in assets, the rest being cash."),
            ("turnover per year", "The total of all weight changes per year. 1.0 means the equivalent of "
                                  "trading the whole portfolio once a year; higher means more trading and more fees."),
        ),
    ),
    "paper_weights": Help(
        "Current target weights",
        "The latest target weight for each asset in your signal log.",
        "The allocation the paper portfolio is following now.",
        "It is a record of the last logged run, not a new calculation.",
    ),

    # ------------------------------------------------------- Portfolio research
    "portfolio_research_tab": Help(
        "Portfolio research",
        "Constructs and simulates a multi-asset portfolio from historical adjusted prices.",
        "Compare allocations, risk and benchmarks without changing the existing single-asset backtests.",
        "This is historical research, not a forecast or investment recommendation.",
    ),
    "portfolio_assets": Help(
        "Assets",
        "The instruments included in this portfolio. The default basket combines LIVE_TICKERS and TICKERS.",
        "Adjusted closes are aligned by observed date. The last close is carried on dates when a market has no observation, "
        "so portfolio returns can be compared on the union of trading dates.",
        "Price gaps over 10 calendar days are rejected; inspect data quality before interpreting results.",
    ),
    "portfolio_extra": Help(
        "Extra tickers",
        "Additional Yahoo Finance symbols, separated by commas, added to the selected portfolio basket.",
        "Include an asset not shown in the default list.",
        "Every requested asset must have usable price history.",
    ),
    "portfolio_method": Help(
        "Allocation method",
        "The rule used to assign asset weights or covariance risk shares from trailing return observations.",
        "Compare methods on a scored period chosen before reviewing results.",
        "Minimum variance, maximum Sharpe, risk parity and custom risk budgets use constrained numerical optimization; no method is a recommendation.",
    ),
    "portfolio_frequency": Help(
        "Rebalance frequency",
        "How often the simulator trades back to newly estimated target weights.",
        "More frequent rebalancing can keep allocations near target but increases turnover and fees.",
        "Weights drift with asset returns between scheduled rebalances.",
    ),
    "portfolio_benchmark_alignment": Help(
        "Benchmark date alignment",
        "How portfolio returns are matched with benchmark observations for benchmark-relative metrics.",
        "Strict mode is the default and rejects a benchmark that misses any portfolio return date. "
        "Intersection mode is an explicit opt-in that compares only dates observed in both series.",
        "Intersection results include excluded-date and coverage diagnostics and do not represent the "
        "full portfolio period when coverage is incomplete.",
    ),
    "portfolio_lookback": Help(
        "Lookback observations",
        "The maximum number of prior complete return observations used for each weight estimate.",
        "A shorter window reacts faster but estimates risk less precisely. Risk methods reject zero-volatility inputs.",
        "The current period's return is never part of its allocation estimate.",
    ),
    "portfolio_min_obs": Help(
        "Minimum history",
        "The minimum number of complete earlier return observations required before allocating.",
        "Avoids presenting a covariance estimate from only a few samples.",
        "The scored-from date needs at least this much usable history before it.",
    ),
    "portfolio_start": Help(
        "Portfolio scored from",
        "The first return date included in the portfolio performance comparison.",
        "Data before this date is used only to estimate allocations.",
        "Choose the date before inspecting performance to reduce selection bias.",
    ),
    "portfolio_fee": Help(
        "Fee per traded notional",
        "The transaction fee charged at each rebalance, multiplied by the sum of absolute risky-weight changes.",
        "Makes frequent turnover reduce net portfolio returns.",
        "A flat fee does not model spreads, market impact, taxes or broker-specific charges.",
    ),
    "portfolio_spread": Help(
        "Portfolio spread (basis points)",
        "Adds half the configured spread against each portfolio fill.",
        "A larger spread makes simulated execution less favorable.",
        "Zero by default and treated as an assumption, not realized trading cost.",
    ),
    "portfolio_slippage": Help(
        "Portfolio slippage (basis points)",
        "Adds an adverse price adjustment to each portfolio fill.",
        "A larger value reduces simulated portfolio results.",
        "Zero by default; this does not model historical quote-level spreads or market impact.",
    ),
    "portfolio_cash": Help(
        "Annual cash yield",
        "The flat annual yield credited to the portfolio's uninvested cash allocation.",
        "Use a realistic rate for the currency and period being studied.",
        "Actual cash rates vary over time; this setting does not model historical rates.",
    ),
    "portfolio_min_weight": Help(
        "Minimum asset weight",
        "The minimum weight allowed for each risky asset at an allocation decision.",
        "A positive minimum forces a holding in every selected asset.",
        "If the combined bounds cannot form a feasible portfolio, the optimizer reports an error.",
    ),
    "portfolio_max_weight": Help(
        "Maximum asset weight",
        "The maximum weight allowed for each risky asset at an allocation decision.",
        "Limits concentration in any one instrument.",
        "If all maximum weights sum to less than 100%, the remainder stays in cash.",
    ),
    "portfolio_cash_reserve": Help(
        "Minimum cash reserve",
        "The minimum share of the portfolio kept as cash at every allocation decision.",
        "Reserve cash even when the asset weight caps would otherwise allow full investment.",
        "If the combined asset maximums are lower than the remaining investment budget, cash will be higher than this reserve.",
    ),
    "portfolio_asset_groups": Help(
        "Asset groups",
        "Optional explicit ticker=group assignments used to define portfolio-level exposure limits.",
        "Supply a classification for every selected asset when using any group limit.",
        "StockForge does not infer sector or asset-class membership; labels and their historical validity are your responsibility.",
    ),
    "portfolio_group_limits": Help(
        "Maximum group weights",
        "Optional group=weight caps applied to target allocations for each constrained group.",
        "Caps can leave additional portfolio weight in cash; other groups remain uncapped.",
        "Limits apply at allocation decisions. Market movements can change realized exposures between rebalances.",
    ),
    "portfolio_risk_budgets": Help(
        "Target risk shares",
        "Optional nonnegative ticker=share inputs for the risk-budget allocation method.",
        "Shares are normalized to sum to one; optimizer and position constraints may prevent exact contributions.",
        "A risk budget describes estimated covariance risk, not a return target or guarantee.",
    ),
    "run_portfolio": Help(
        "Run portfolio research",
        "Loads adjusted prices, converts them to close-to-close returns and runs the selected portfolio and benchmarks.",
        "",
        "The first run for an asset downloads data. Optimizer errors and insufficient history are shown explicitly.",
    ),
    "portfolio_comparison": Help(
        "Portfolio vs benchmarks",
        "Historical performance and risk statistics for the selected allocation, equal-weight benchmark and buy-and-hold benchmark.",
        "Compare returns and risk together; a higher historical Sharpe does not prove future superiority.",
        "Sharpe and Sortino are measured in excess of the configured cash yield. Exposure and concentration summarize historical weights.",
    ),
    "portfolio_weights": Help(
        "Latest simulated allocation",
        "Target risky-asset and cash weights on the latest simulated date.",
        "Inspect concentration and uninvested cash alongside the performance table.",
        "Weights may drift between scheduled rebalances.",
    ),
    "portfolio_risk_contributions": Help(
        "Latest asset risk contributions",
        "Each asset's covariance-based marginal contribution to portfolio volatility using the latest trailing window.",
        "Positive contributors add risk; diversification can make some contributions negative.",
        "These are historical estimates and can change sharply in new market conditions.",
    ),
    "portfolio_correlations": Help(
        "Historical correlation",
        "Sample correlations between the assets over the latest allocation-estimation window.",
        "Use it to inspect historical co-movement, not to assume correlations will persist.",
        "Correlation can rise during market stress.",
    ),
    "portfolio_relative_risk": Help(
        "Benchmark-relative and drawdown risk",
        "Shows aligned benchmark beta, tracking error, information ratio, alpha, tail estimates and underwater durations when available.",
        "Metrics use historical returns and the current benchmark alignment.",
        "The normal-parametric tail estimate assumes iid normal returns; beta and alpha are unavailable when benchmark variance is zero.",
    ),
    "portfolio_equity": Help(
        "Equity and drawdown",
        "Portfolio equity curves start at 1; the lower panel shows each curve's historical drawdown.",
        "Compare the selected method with both benchmarks over the same scored dates.",
        "Past equity paths do not predict future results.",
    ),
    "portfolio_rolling_risk": Help(
        "Rolling historical risk estimates",
        "Plots trailing annualized volatility and one-observation empirical loss VaR and expected shortfall.",
        "Each estimate uses only observations through that date; empty warm-up windows are omitted.",
        "Historical tail estimates are descriptive and are not forecasts.",
    ),
    "portfolio_rolling_risk_note": Help(
        "Rolling risk note",
        "Clarifies the trailing observation window and one-session loss horizon of the chart.",
        "Compare how estimates changed across the scored dates.",
        "Past risk regimes do not determine future losses.",
    ),
    "portfolio_rebalances": Help(
        "Rebalancing history",
        "Target risky weights and turnover recorded at each scheduled allocation decision.",
        "Shows allocation changes and the amount traded.",
        "Transaction costs are applied to absolute asset weight changes.",
    ),
    "portfolio_assumptions": Help(
        "Portfolio assumptions",
        "Summarizes the estimation window, rebalancing schedule, cash yield and transaction fee.",
        "",
        "Targets use only prior complete close-to-close returns. The model cannot separate overnight and intraday execution.",
    ),

    "quality_ticker": Help(
        "Data ticker",
        "The market-data series to inspect for missing, duplicate, invalid and stale observations.",
        "Use a provider-returned symbol and a period with enough history.",
        "A data-quality report does not repair questionable financial observations.",
    ),
    "data_quality_check": Help(
        "Inspect data quality",
        "Runs the non-mutating validator against the selected downloaded price frame.",
        "Review warnings before relying on the historical or backtest result.",
        "Yahoo-adjusted prices and provider outages can affect interpretation.",
    ),
    "export_research_report": Help(
        "Export research report",
        "Writes the current historical assumptions and results to a reproducible JSON file.",
        "Use it to keep strategy settings, costs, backtest output and limitations together.",
        "This is a record of historical simulation, not a profitability claim.",
    ),
    "download_research_markdown": Help(
        "Download Markdown report",
        "Downloads a human-readable snapshot of the same research assumptions and results.",
        "Markdown is convenient for sharing or archiving the report.",
        "It does not add out-of-sample evidence or future forecasts.",
    ),

    # ---------------------------------------------------------------- Scorecard
    "card_tab": Help(
        "Scorecard",
        "Grades a strategy with six pass or fail checks across a list of US stocks. Every stock gets an "
        "equal share, trades happen at the next open, and results are measured from the Scored from date "
        "in the sidebar. The sidebar fee, borrow rate, cash yield and regime thresholds apply.",
        "A stricter test than one backtest, asking whether a result looks like skill or luck.",
        "Passing means a strategy is worth paper trading, not that it will make money.",
    ),
    "card_strategies": Help(
        "Strategies to grade",
        "The rules to test. Choose several to compare them side by side.",
        "",
        "buy_and_hold and sma200 are controls: if a strategy cannot beat them it adds little.",
        terms=(
            ("regime_long / regime_long_short",
             "The original regime-gated strategy, without and with shorting."),
            ("trend_filter", "Long-only vote across the 50, 100 and 200-day averages."),
            ("trend_filter_vol10", "The same vote scaled down by a 10% volatility target."),
            ("live_rule", "The rule Today's signals uses, with the lookbacks, volatility target and "
                          "rebalance band from config.py."),
            ("sma_crossover", "Raw 20/50-day moving-average crossover with no filters. A baseline to beat."),
            ("sma_crossover_filtered", "The same crossover with extra entry filters (ADX, gap between the "
                                       "averages, RSI, MACD and volume)."),
            ("sma200", "Hold while the close is above its 200-day average."),
            ("buy_and_hold", "Always fully invested."),
        ),
    ),
    "card_universe": Help(
        "Stock list",
        "The group of instruments the strategy is graded on, all given equal weight.",
        "",
        "us_small and us_large are today's large companies, picked with hindsight, which flatters every "
        "strategy and buy & hold. etf_assets is the more honest list.",
        terms=(
            ("us_small", f"{_UNI['us_small']} large US stocks (the first {_UNI['us_small']} of us_large)."),
            ("us_large", f"{_UNI['us_large']} large US stocks."),
            ("etf_assets", f"{_UNI['etf_assets']} funds covering different asset classes (the live basket)."),
        ),
    ),
    "card_save": Help(
        "Save these runs to the history table",
        "Stores each graded run in the local database.",
        "Lets you compare ideas over time in the Past scorecard runs table at the bottom.",
        "Saved runs record the results, not the sidebar regime thresholds.",
    ),
    "run_scorecard": Help(
        "Run scorecard",
        "Grades each selected strategy on every stock in the chosen list.",
        "",
        "The first run downloads prices for every stock, which can take a few minutes. Later runs are faster "
        "because prices are stored locally. It does not use the sidebar tickers or the Run backtest button.",
    ),
    "card_comparison": Help(
        "Comparison table",
        "One row per graded strategy.",
        "",
        "Each result is explained under the checks below. The verdict is QUALIFIES only if all six pass.",
        terms=(
            ("stocks", "How many stocks were tested."),
            ("sharpe", "Return earned per unit of up-and-down risk, per year."),
            ("sharpe low", "Lower end of a 95% range for the Sharpe."),
            ("trades", "Total trades entered across all stocks."),
            ("random p", "Share of random timings that did as well. Lower is better."),
            ("winning years", "Years with a positive return."),
            ("sharpe, costs x2", "Sharpe if fees were doubled."),
            ("checks passed", "How many of the six checks passed."),
            ("verdict", "QUALIFIES or NOT YET."),
        ),
    ),
    "card_checks": Help(
        "The six checks",
        "Each is pass or fail against a fixed threshold, and the strategy's results are averaged "
        "across the stocks with equal weights.",
        "",
        "Thresholds were fixed in advance, not fitted. The scorecard measures an absolute edge; a trend "
        "filter's main benefit, smaller falls, is shown below but not graded.",
        terms=(
            ("Sharpe ratio", f"Return per unit of risk, annualised, must be at least {sc.TARGET_SHARPE}. "
                             "Higher means a smoother ride for the return."),
            ("Sharpe low estimate", "The Sharpe is re-estimated 1,000 times on reshuffled 20-day blocks of "
                                    "the results. The lowest 2.5% edge must still be above 0, so the "
                                    "result is not just a fluke of one path."),
            ("Number of trades", f"At least {sc.MIN_TRADES} entries across all stocks, because a handful of "
                                 "trades proves little."),
            ("Random timing p", "The strategy's positions are shifted randomly in time "
                                f"{sc.RANDOM_TIMING_RUNS:,} times, which keeps how much and how long it is "
                                "invested but destroys the timing. Each random version pays the same fees "
                                "under the same next-open fills. p is the share of random versions that did "
                                f"at least as well. It must be below {sc.LUCK_P_DEVELOPMENT} while strategies "
                                f"are still in development; {sc.LUCK_P} is the final goal. A value near 0 also "
                                "counts as good."),
            ("Winning years", "Calendar years with at least 60 trading days that ended in profit: "
                              "at least two thirds must."),
            ("Sharpe, costs doubled", "The Sharpe after doubling the fee must still be above 0, so "
                                      "thin edges that vanish with costs fail."),
        ),
    ),
    "card_info": Help(
        "Compared with buy and hold",
        "Information only, not graded.",
        "Shows what the market alone delivered over the same period.",
        "A real strategy should be judged against these figures.",
        terms=(
            ("Buy and hold Sharpe", "The Sharpe of simply holding the same stocks equally."),
            ("Worst fall", "The largest drop from a previous high, for the strategy and for buy & hold."),
            ("Return per year", "Average daily return times 252 trading days: a simple, not compounded, estimate."),
            ("Cash yield", "Shown when a yield is set; the Sharpe figures are then in excess of it."),
        ),
    ),
    "card_history": Help(
        "Past scorecard runs",
        "The latest 50 saved scorecard runs, newest first (times are UTC).",
        "Compare how different strategies, stock lists or start dates scored.",
        "Only runs saved with Save these runs to the history table appear here. Each row shows the "
        "settings and the main results (stocks, sharpe, sharpe_low, trades, random_p, checks passed).",
    ),

    # ------------------------------------------------------------------ Overview
    "overview_allocation": Help(
        "Capital allocation",
        "How much of the money the strategy had in the market, and how much it kept in cash.",
        "A strategy that holds less will usually rise less and fall less than buy and hold.",
        "Each ticker is backtested on its own, so this is an average of separate backtests, not the "
        "allocation of one portfolio.",
    ),
    "overview_invested": Help(
        "Invested",
        "The average share of capital held in positions over the scored period, averaged equally across "
        "the backtested tickers.",
        "",
        "With shorting on, a short position counts as invested too.",
    ),
    "overview_cash": Help(
        "Cash",
        "The share of capital not held in positions: 100% minus Invested.",
    ),
    "overview_table": Help(
        "Performance by ticker",
        "One row for every ticker selected for the last backtest, with fees applied.",
        "",
        "All returns and risk figures are over the scored period. Volatility and Sharpe are annualised "
        "with 252 trading days.",
        terms=(
            ("Sharpe Ratio", "Return per unit of risk, after the cash yield."),
            ("Sortino Ratio", "Return per unit of downside risk, after the cash yield."),
            ("Calmar Ratio", "Yearly growth divided by the size of the worst drawdown."),
            ("Maximum Drawdown", "Biggest fall from a previous high."),
            ("Win Rate", "Share of completed trades that made money."),
            ("Profit Factor", "Total gains of winning trades divided by total losses of losing ones. "
                              "N/A when there were no losses."),
            ("Turnover", "Total amount traded, in multiples of the portfolio, over the whole period."),
            ("Average Holding Period", "Average trading days a completed position was held."),
        ),
    ),
    "overview_summary": Help(
        "All metrics",
        "One row per backtested ticker, measured from the Scored from date, with fees applied.",
        "",
        "Returns, drawdowns and exposures are percentages; Sharpe, Sortino, Calmar and profit factor are ratios. "
        "Turnover is shown in portfolio multiples, costs in the asset's currency, and unavailable metrics as N/A.",
        terms=(
            ("total return", "Gain or loss of the strategy over the whole period."),
            ("annual return", "The same, expressed as a steady yearly growth rate (compounded)."),
            ("sharpe", "Return per unit of risk, annualised. Higher is better; below 0 means it lost money "
                       "relative to cash. Only meaningful over a long period."),
            ("max drawdown", "Biggest fall from a previous high. -30% means the strategy at worst "
                             "lost 30% from its peak."),
            ("buy hold return", "What holding the stock the whole time returned."),
            ("buy hold drawdown", "Biggest fall for buy & hold, to compare with the strategy's."),
        ),
    ),
    "overview_ratios": Help(
        "Overfitting and significance ratios",
        "Six extra ratios for each backtested ticker: Omega, PSR, DSR, PBO and the t-statistics of "
        "Sharpe and of alpha. They sit on the same scored period as the metrics above.",
        "Check whether a good backtest is more than luck or one of many guesses.",
        "DSR and PBO treat the built-in strategy registry as the family of trials. PSR and the "
        "Sharpe t-statistic assume returns are independent over time.",
        terms=(
            ("Omega Ratio", "Gains above the cash rate divided by losses below it. Above 1 is good."),
            ("PSR", "Chance the true Sharpe ratio is above zero, allowing for skew and fat tails."),
            ("DSR", "PSR after allowing for the number of strategy variants tried."),
            ("PBO", "Share of splits where the in-sample best strategy fell below the out-of-sample "
                     "median. Lower is better."),
            ("Sharpe t-statistic", "Sharpe ratio divided by its standard error. Above 2 is a common bar."),
            ("Alpha t-statistic", "t-statistic of the alpha against buy & hold of the same ticker."),
        ),
    ),
    "overview_equity": Help(
        "Strategy equity chart",
        "The value of the strategy for each ticker, rebased so that every line starts at 100.",
        "Lets you compare tickers with different prices on the same scale.",
        "It shows the strategy, not the stock. Click a legend name to hide a line.",
    ),
    "overview_compare": Help(
        "Strategy vs buy & hold chart",
        "Bars comparing each ticker's strategy total return with its buy & hold total return.",
        "Shows where the strategy beat or trailed simply holding the stock.",
        "Total return alone ignores risk. Check the drawdowns in the summary table too.",
    ),

    # ------------------------------------------------------------ Ticker detail
    "detail_tab": Help(
        "Ticker detail",
        "A closer look at the backtest of one ticker: key numbers, a price chart with the strategy's trades, "
        "and tables that break the result down.",
        "Understand why a ticker's result looks the way it does.",
        "Pick another ticker to switch. The numbers come from the last Run backtest.",
    ),
    "m_total_return": _metric(
        "Total return",
        "The strategy's gain or loss over the scored period, after fees.",
        "+25% means 100 became 125. It says nothing about the risk taken.",
    ),
    "m_annual_return": _metric(
        "Annual return",
        "The total return expressed as a steady yearly rate (compounded, assuming 252 trading days a year).",
        "Lets you compare periods of different length.",
        "Over a short period it can look very large or small.",
    ),
    "m_cagr": _metric(
        "Compound annual growth rate (CAGR)",
        "The total growth over the scored period expressed as an equivalent compounded yearly rate.",
        "A positive CAGR means the ending value is higher than the starting value on an annualized basis; "
        "a negative CAGR means it is lower.",
        "It smooths the path into one rate, so it does not show volatility, drawdowns or the timing of gains "
        "and losses. Short periods can produce extreme values, and historical CAGR does not predict future returns.",
    ),
    "m_annualized_volatility": _metric(
        "Annualized volatility",
        "The standard deviation of daily returns scaled to a yearly estimate.",
        "Higher values mean returns varied more from day to day.",
        "It treats upside and downside variation alike and annualizes observed history; it is not a forecast.",
    ),
    "m_sortino_ratio": _metric(
        "Sortino ratio",
        "Annualized excess return divided by downside deviation.",
        "Higher values mean more return relative to downside variation.",
        "It depends on the selected period and can be undefined when there is no downside variation.",
    ),
    "m_calmar_ratio": _metric(
        "Calmar ratio",
        "Compound annual growth rate divided by the absolute maximum drawdown.",
        "Higher values indicate more annualized growth relative to the worst peak-to-trough loss.",
        "It is sensitive to the period and may be undefined when there is no drawdown.",
    ),
    "m_omega_ratio": _metric(
        "Omega ratio",
        "Gains above the cash rate divided by losses below it, over the scored period.",
        "Above 1 means gains above the threshold outweighed losses below it. Higher is better.",
        "N/A when no daily return fell below the threshold. A few large days can move it a lot.",
    ),
    "m_probabilistic_sharpe_ratio": _metric(
        "Probabilistic Sharpe Ratio (PSR)",
        "The chance that the strategy's true Sharpe ratio is above zero, given the track record, "
        "its skew and its fat tails.",
        "Near 100% means the result is less likely to be luck. Near 50% means it could easily be noise.",
        "It assumes daily returns are independent over time. It does not allow for how many "
        "strategies were tried; the Deflated Sharpe Ratio does.",
    ),
    "m_deflated_sharpe_ratio": _metric(
        "Deflated Sharpe Ratio (DSR)",
        "The PSR after allowing for the number of strategy variants tried on the same data.",
        "It raises the hurdle: with many trials, the best Sharpe is higher by luck alone. Higher is better.",
        "Uses the built-in strategy registry as the trials, so it is a guide and not a full "
        "correction for every choice that was tested.",
    ),
    "m_probability_of_backtest_overfitting": _metric(
        "Probability of backtest overfitting (PBO)",
        "Share of in-sample and out-of-sample splits where the in-sample best strategy ranked "
        "below the out-of-sample median.",
        "A low value means the winner tended to stay good on unseen data. Lower is better.",
        "Computed over the built-in strategy registry on the scored period, without fees.",
    ),
    "m_sharpe_t_statistic": _metric(
        "Sharpe t-statistic",
        "The Sharpe ratio divided by its standard error: per-day Sharpe times the square root "
        "of the number of scored days.",
        "A value above about 2 suggests the Sharpe is unlikely to be zero. Higher is stronger evidence.",
        "It assumes returns are independent and ignores skew and fat tails. A long track record helps.",
    ),
    "m_alpha_t_statistic": _metric(
        "Alpha t-statistic",
        "t-statistic of the alpha from a one-factor regression of the strategy's daily returns "
        "on buy & hold returns of the same ticker.",
        "Above about 2 suggests the strategy beat simply holding the stock by more than chance.",
        "It is only as good as the benchmark: buy & hold is a simple stand-in for the market.",
    ),
    "m_win_rate": _metric(
        "Win rate",
        "The share of evaluated trade outcomes that were positive.",
        "A higher value means more outcomes were positive, but says nothing by itself about the size of wins or losses.",
        "A high win rate can still lose money if losses are larger than wins.",
    ),
    "m_profit_factor": _metric(
        "Profit factor",
        "Gross positive trade outcomes divided by the absolute gross negative trade outcomes.",
        "Above 1 means gross wins exceeded gross losses in this sample.",
        "It does not include the number of trades or show how results may change in another period.",
    ),
    "m_turnover": _metric(
        "Turnover",
        "The total traded portfolio weight over the scored period.",
        "Larger values indicate more trading and potentially greater transaction costs.",
        "It is a cumulative portfolio multiple, not a return percentage.",
    ),
    "m_average_exposure": _metric(
        "Average exposure",
        "The average absolute portfolio position over the scored period.",
        "A value near 100% means the strategy was usually fully exposed; a lower value means it held less.",
        "Exposure does not indicate whether positions were profitable.",
    ),
    "m_transaction_costs": _metric(
        "Transaction costs",
        "The estimated currency amount charged for simulated trades.",
        "Higher costs reduce the result available to the strategy.",
        "The estimate depends on the configured fee and execution assumptions; it is not a broker quote.",
    ),
    "m_borrow_costs": _metric(
        "Borrow costs",
        "The estimated currency cost of borrowing shares for simulated short positions.",
        "Higher costs reduce the result when short positions are held.",
        "It depends on the configured borrow rate and simulation assumptions.",
    ),
    "m_gross_total_return": _metric(
        "Gross total return",
        "The strategy's total return before simulated transaction and borrow costs.",
        "Compare it with net total return to see the effect of modeled costs.",
        "It is a historical backtest result, not a forecast.",
    ),
    "m_net_total_return": _metric(
        "Net total return",
        "The strategy's total return after modeled transaction and borrow costs.",
        "This is the return after the costs included in the simulation.",
        "Actual execution costs may differ from the model.",
    ),
    "m_completed_trade_count": _metric(
        "Completed trades",
        "The number of trades that were closed during the scored period.",
        "Use the count to judge how much evidence supports the other trade statistics.",
        "A small sample can make trade-based metrics unstable.",
    ),
    "m_open_trade_count": _metric(
        "Open trades",
        "The number of trades still open at the end of the scored period.",
        "These positions have not yet produced a completed trade outcome.",
        "Open trades can change the interpretation of completed-trade statistics.",
    ),
    "m_average_holding_period": _metric(
        "Average holding period",
        "The average number of days a completed trade was held.",
        "A longer period means trades typically remained open for more days.",
        "The average can hide large differences between individual trades.",
    ),
    "m_benchmark_relative_performance": _metric(
        "Benchmark-relative performance",
        "The strategy's total return minus the benchmark's total return over the same period.",
        "Positive means the strategy outperformed the benchmark over this sample; negative means it lagged.",
        "It does not account for differences in risk, and past relative performance may not persist.",
    ),
    "m_sharpe": _metric(
        "Sharpe",
        "Annualised average daily return per unit of daily ups and downs. If a cash yield is set it is "
        "in excess of it.",
        "Higher is better. Below 0 is a loss; around 1 is often considered decent; much higher over a "
        "short period is often luck.",
        "It treats upside and downside swings alike, and needs a long history to mean much.",
    ),
    "m_max_drawdown": _metric(
        "Max drawdown",
        "The largest fall of the strategy from a previous peak to a later low.",
        "-20% means at worst the strategy was 20% below its best value. A smaller (less negative) number is easier to hold through.",
        "It is the worst case in this period, not a limit on what could happen.",
    ),
    "m_bh_return": _metric(
        "Buy hold return",
        "What buying the stock at the start and holding to the end would have returned. Prices are "
        "adjusted for splits and dividends.",
        "The benchmark the strategy has to beat to be worthwhile.",
    ),
    "m_bh_drawdown": _metric(
        "Buy hold drawdown",
        "The largest fall of buy & hold from a previous peak.",
        "Compare with the strategy's drawdown to see whether it cushioned the falls.",
    ),
    "shade_regimes": Help(
        "Shade regimes",
        "Tints the price chart by market regime: green for TREND, blue for RANGE, red for CRISIS. "
        "NEUTRAL and warm-up days are not tinted.",
        "Shows what kind of market the strategy was in when it traded.",
        "The thresholds come from the Regime thresholds in the sidebar.",
    ),
    "detail_chart": Help(
        "Price, equity and drawdown chart",
        "Three linked panels over the same dates.",
        "",
        "Hover for exact values. Drag to zoom, double-click to reset, click a legend "
        "name to hide a line. The toolbar appears when you hover over the chart.",
        terms=(
            ("Price & actions", "Daily candles (open, high, low, close). Green up-triangles mark buys and "
                                "covers of a short; red down-triangles mark sells and shorts. Partial "
                                "adds and reductions are not marked: see the Action log."),
            ("Equity vs buy & hold", "The strategy's value (solid) against holding the stock (dotted)."),
            ("Drawdown", "How far each is below its previous high. Deeper means a bigger fall."),
        ),
    ),
    "contrib": Help(
        "Strategy return before fees",
        "How much each part of the strategy would have returned on its own share of the portfolio, "
        "before fees and borrow costs.",
        "Shows which part of the strategy did the work, such as breakouts or mean reversion.",
        "Because fees are excluded, the bars will not add up to the total return.",
    ),
    "trade_stats": Help(
        "Trade statistics",
        "Summary numbers for all trades. Fractions: 0.1 means 10%.",
        "",
        "",
        terms=(
            ("trades", "Number of separate trades."),
            ("time_in_market", "Share of days with an open position."),
            ("fees_drag", "Total fees paid, as a share of the portfolio."),
            ("borrow_drag", "Total short borrow cost, as a share of the portfolio."),
            ("win_rate", "Share of trades that made money."),
            ("profit_factor", "Gross winning trade returns divided by gross losing trade returns; undefined when there are no losses."),
            ("avg_win / avg_loss", "Average result of winning and losing trades."),
            ("avg_days_held", "Average trading days per trade."),
        ),
    ),
    "regime_table": Help(
        "Regime table",
        "Results grouped by the regime on the previous day, which is when the position was decided.",
        "Shows in which kinds of market the strategy made or lost money.",
        "",
        terms=(
            ("days", "Number of days in that regime."),
            ("in_market", "Share of those days the strategy held a position."),
            ("strategy", "The strategy's compounded return on those days."),
            ("stock", "What simply holding the stock did on the same days."),
            ("fees", "Fees paid on those days, as a share of the portfolio."),
        ),
    ),
    "yearly": Help(
        "Year by year",
        "The strategy's and buy & hold's return for each calendar year.",
        "Shows whether results were steady or came from one lucky year.",
        "The first and last years may be partial.",
    ),

    # ----------------------------------------------------------- Trades & export
    "trades_tab": Help(
        "Trades & export",
        "Every trade and position change of the backtest for one ticker, plus CSV downloads.",
        "Check individual trades or analyse the results in a spreadsheet.",
        "The numbers come from the last Run backtest.",
    ),
    "by_side": Help(
        "By side",
        "Trades grouped into LONG (betting on a rise) and SHORT (betting on a fall).",
        "Shows whether one side earned the results.",
        "Per-trade return as a fraction: 0.05 means 5%.",
        terms=(
            ("trades", "Number of trades on that side."),
            ("avg / best / worst", "Average, best and worst trade return."),
        ),
    ),
    "trade_log": Help(
        "Trade log",
        "One row per completed or open trade.",
        "",
        "Return counts the days the position was held, including the entry fee, but not the exit "
        "fee, which is charged the next day.",
        terms=(
            ("entry / exit", "First and last day the position was held."),
            ("side", "LONG or SHORT."),
            ("days", "Trading days held."),
            ("return", "Compounded return over the holding period."),
            ("regime_at_entry", "The market regime when the trade was decided."),
            ("strategy_at_entry", "Which sub-strategy opened it."),
        ),
    ),
    "action_log": Help(
        "Action log",
        "Every change in the position, including partial ones from the trend filters.",
        "",
        "price is the close on the day the signal was generated, which is the day before the date shown. "
        "With the Next open fill model the simulated trade happens at the following open, so it differs.",
        terms=(
            ("action", "BUY, SELL, SHORT, COVER (close a short), ADD or REDUCE."),
            ("from / to", "Position before and after: 1 is fully long, 0 flat, -1 fully short."),
            ("regime", "The regime when the decision was made."),
        ),
    ),
    "dl_trades": Help(
        "Download trades CSV",
        "Saves the trade log as a CSV file.",
        "",
        "",
    ),
    "dl_daily": Help(
        "Download daily CSV",
        "Saves the full day-by-day backtest as a CSV file: prices, indicators, regime, signals, position, "
        "costs, strategy return, equity and buy & hold.",
        "Analyse every day in a spreadsheet or your own code.",
        "It is a large table.",
    ),

    # ----------------------------------------------------------- Parameter sweep
    "sweep_tab": Help(
        "Parameter sweep",
        "Runs a backtest for every combination of two settings and shows the results as a heatmap.",
        "See how sensitive the result is to a setting. A result that holds across a neighbourhood of "
        "values is more believable than a single lucky cell.",
        "Choosing the best-looking cell on the scored period is overfitting: tune on earlier data, then "
        "check on later data. The sweep always tests the original regime-gated strategy with next-close fills, "
        "whatever Strategy and Fill model are chosen in the sidebar.",
    ),
    "sweep_ticker": Help(
        "Sweep ticker",
        "Which backtested ticker the sweep runs on.",
        "",
        "Other settings come from the sidebar (period, fee, shorting, borrow, cash yield and the "
        "regime and strategy parameters).",
    ),
    "sweep_axes": Help(
        "X axis, Y axis",
        "The two settings to vary. X runs across the columns and Y down the rows.",
        "",
        "Pick two different settings. The one not swept keeps its sidebar value.",
        terms=(
            ("Breakout entry / exit window", "Days used by the breakout rule."),
            ("Mean-reversion RSI entry / exit window", "Settings of the mean-reversion rule."),
            ("ADX trend / range threshold", "The regime thresholds."),
            ("Volatility cap", "The CRISIS cutoff, as a percentile (0 to 1)."),
        ),
    ),
    "sweep_metric": Help(
        "Metric",
        "The number shown in each cell.",
        "",
        "Pick one that matches what you care about. Sharpe is risk-adjusted; the others are not.",
        terms=(
            ("Sharpe", "Return per unit of risk."),
            ("Total return", "Gain or loss over the period."),
            ("Max drawdown", "Largest fall from a peak (closer to 0 is better)."),
        ),
    ),
    "sweep_ranges": Help(
        "From, to, step",
        "For each axis, the first and last value to try and the gap between them. A grid of 4 by 3 runs "
        "12 backtests.",
        "A small step gives more detail but more runs.",
        "The count is shown under the inputs; more than 150 is refused. Values are rounded to whole numbers, "
        "except the volatility cap, which keeps 3 decimals.",
    ),
    "run_sweep": Help(
        "Run sweep",
        "Runs one backtest per cell of the grid.",
        "",
        "Large grids can take a while.",
    ),
    "sweep_heatmap": Help(
        "Sweep heatmap",
        "One cell per combination: the colour and the number are the chosen metric. Green is above 0, "
        "red below. Max drawdown is always 0 or negative, so the cells shade from red towards yellow "
        "and the least negative number is the best.",
        "Look for broad green regions rather than one isolated bright cell.",
        "Hover for exact values. It reflects the settings of the run that produced it, not the "
        "current inputs.",
    ),
    "alpaca_section": Help(
        "Alpaca bars",
        "Downloads US stock and ETF candles from Alpaca for inspection. The candles can be backtested here; "
        "the other tabs stay daily.",
        "Check what intraday coverage your account returns.",
        "Needs your own Alpaca keys. No orders are placed.",
    ),
    "alpaca_timeframe": Help(
        "Candle interval",
        "1d uses Alpaca's daily bars. 15m, 1h and 4h are built from 15-minute bars, regular hours "
        "only, anchored at 09:30 New York time. The last candle of a day can be shorter.",
        note="Candles that are unfinished or missing a 15-minute bar are dropped and counted.",
    ),
    "alpaca_feed": Help(
        "Data feed",
        "iex is one exchange, so volume and prices can differ from the whole market. sip is the "
        "consolidated tape and may need a paid plan for recent data.",
        note="Prices are requested adjusted for splits and dividends, so history can be revised later.",
    ),
    "alpaca_load": Help(
        "Load candles",
        "Requests the symbol and date range, then shows row count, coverage, dropped candles and a "
        "closing-price chart.",
        note="Timestamps are candle start times in UTC (dates for 1d). Coverage is not verified "
        "against a second source.",
    ),
    "alpaca_symbol": Help("Symbol", "A US stock or ETF symbol, such as SPY."),
    "alpaca_start": Help("Start date", "First date requested. Long intraday ranges take many pages."),
    "data_provider": Help(
        "Market data provider",
        "Yahoo Finance supplies the backtests and needs no keys. Choosing Alpaca opens its "
        "connection settings and candle viewer.",
        "Pick Alpaca to view 15m, 1h, 4h or daily candles.",
        note="The candle backtest uses Alpaca; every other tab uses daily Yahoo data.",
    ),
    "alpaca_connection": Help(
        "Alpaca connection",
        "Shows where saved keys were found: environment variables, the OS keyring or a local file.",
        note="Found does not mean still valid. Use Test connection to check.",
    ),
    "alpaca_setup": Help("Set up or replace keys", "Opens the form for your own API keys."),
    "alpaca_key": Help("API Key", "The key ID from your Alpaca dashboard. Hidden by default."),
    "alpaca_secret": Help(
        "Secret Key",
        "The matching secret. Use the eye icon to show or hide it.",
        note="Without a working OS keyring it is saved as plain text in ~/.config/stockforge, "
        "owner-only on macOS and Linux.",
    ),
    "alpaca_connect": Help(
        "Connect",
        "Sends the keys to Alpaca to check them and saves them only if accepted. Pressing Enter "
        "in a field also submits.",
    ),
    "alpaca_test": Help("Test connection", "Asks Alpaca whether the saved keys still work."),
    "alpaca_disconnect": Help(
        "Disconnect",
        "Deletes the keys saved by StockForge. It does not revoke them at Alpaca, and does not "
        "remove environment variables.",
    ),
    "candle_backtest": Help(
        "Candle backtest",
        "Runs the 20-bar entry, 10-bar exit breakout on the loaded candles. Signals use a finished "
        "candle and fill at the next open. Windows count candles, not days.",
        note="Fills are limited by bar volume, which is small on the iex feed.",
    ),
    "candle_capital": Help("Starting capital", "Simulated money at the start."),
    "candle_fee": Help("Fee rate", "Cost as a fraction of traded value. 0.001 is 0.1%."),
    "candle_short": Help("Short positions", "Off means long or cash. Shorting pays 2% a year borrow."),
    "candle_gaps": Help(
        "Allow gaps",
        "Runs even when candles were dropped as incomplete. By default the backtest refuses.",
        note="Days with no data at all are not detected.",
    ),
    "candle_verify": Help(
        "Cross-check metrics",
        "Recomputes Sharpe ratio and maximum drawdown with empyrical-reloaded and shows the "
        "difference.",
        note="Needs requirements-optional.txt. Agreement checks the arithmetic, not the strategy.",
    ),
    "candle_results": Help(
        "Candle backtest results",
        "Compares the strategy with Buy & Hold and with Buy & Hold scaled to the strategy's "
        "average exposure (no fees), on the same candles.",
        note="A short sample says little. Annual figures assume a regular US session.",
    ),
    "data_quality": Help(
        "Data quality",
        "Lists every price row corrected, quarantined, rejected or kept with a warning since the "
        "app started, with its original values.",
        "Check this after loading data.",
        "Quarantined rows never reach backtests. Rows are not filled in, so rolling windows count "
        "the remaining rows. Retained warnings have not been independently verified.",
    ),
}
