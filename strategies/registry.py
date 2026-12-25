import secretshield

import config
from strategies import sma_crossover, trend_filter, trend_breakout, mean_reversion, momentum
from strategies.selector import build_signal


def regime_long(prices):
    return build_signal(prices, allow_short=False)


def regime_long_short(prices):
    return build_signal(prices, allow_short=True)


def trend_filter_basic(prices):
    return build_signal(prices, strategies=[trend_filter])


def trend_filter_vol10(prices):
    return build_signal(prices, strategies=[trend_filter],
                        params={"trend_filter": {"target_vol": 0.10}})


def live_rule(prices):
    """The rule `stockforge.py signals` uses: the trend vote with LIVE_LOOKBACKS, LIVE_VOL_TARGET and LIVE_BAND from config.py."""
    return build_signal(prices, strategies=[trend_filter], params={"trend_filter": {
        "lookbacks": tuple(config.LIVE_LOOKBACKS), "target_vol": config.LIVE_VOL_TARGET or None,
        "band": config.LIVE_BAND}})


def sma_crossover_raw(prices):
    """The legacy naked 20/50 crossover, kept as the baseline to beat."""
    return build_signal(prices, strategies=[sma_crossover], params={"sma_crossover": {
        "short_window": config.SHORT_WINDOW, "long_window": config.LONG_WINDOW,
        "adx_min": None, "min_gap_atr": 0, "use_rsi": False,
        "use_macd": False, "use_volume": False}})


def sma_crossover_filtered(prices):
    """20/50 crossover with ADX, ATR-separation, RSI, MACD and volume entry filters."""
    return build_signal(prices, strategies=[sma_crossover], params={"sma_crossover": {
        "short_window": config.SHORT_WINDOW, "long_window": config.LONG_WINDOW,
        "adx_min": config.SMA_ADX_MIN, "min_gap_atr": config.SMA_MIN_GAP_ATR}})


def sma200(prices):
    return prices.assign(signal=(prices["close"] > prices["close"].rolling(200).mean()).astype(float))


def buy_and_hold(prices):
    return prices.assign(signal=1.0)


def donchian_breakout(prices):
    """Direct long-only Donchian breakout, useful as a transparent baseline."""
    return build_signal(prices, strategies=[trend_breakout],
                        gated=False, allow_short=False)


def donchian_breakout_short(prices):
    """Direct Donchian breakout that can open both long and short positions."""
    return build_signal(prices, strategies=[trend_breakout],
                        gated=False, allow_short=True)


def rsi2_mean_reversion(prices):
    """Direct RSI(2) mean-reversion strategy."""
    return build_signal(prices, strategies=[mean_reversion],
                        gated=False, allow_short=False)


def momentum_12_1(prices):
    """12-month momentum with a 1-month skip, long only."""
    return build_signal(prices, strategies=[momentum],
                        gated=False, allow_short=False)


# To add a strategy: write a function that takes prices and returns a table
# with a "signal" column, then add it to both dictionaries below.
STRATEGIES = {
    "regime_long": regime_long,
    "regime_long_short": regime_long_short,
    "trend_filter": trend_filter_basic,
    "trend_filter_vol10": trend_filter_vol10,
    "live_rule": live_rule,
    "sma_crossover": sma_crossover_raw,
    "sma_crossover_filtered": sma_crossover_filtered,
    "sma200": sma200,
    "buy_and_hold": buy_and_hold,
    "donchian_breakout": donchian_breakout,
    "donchian_breakout_short": donchian_breakout_short,
    "rsi2_mean_reversion": rsi2_mean_reversion,
    "momentum_12_1": momentum_12_1,
}

DESCRIPTIONS = {
    "regime_long": "original regime gated strategies, long only",
    "regime_long_short": "original regime gated strategies, with shorts",
    "trend_filter": "long only 50/100/200 day trend vote",
    "trend_filter_vol10": "trend vote with a 10% volatility target",
    "live_rule": "the rule `signals` uses (vote + LIVE_VOL_TARGET + LIVE_BAND from config.py)",
    "sma_crossover": "raw 20/50 day SMA crossover, no filters (baseline)",
    "sma_crossover_filtered": "20/50 crossover with ADX, ATR separation, RSI, MACD and volume entry filters",
    "sma200": "hold when the close is above the 200 day average",
    "buy_and_hold": "control: always invested",
    "donchian_breakout": "Donchian 20/10 day breakout, direct and long only",
    "donchian_breakout_short": "Donchian 20/10 day breakout, direct, long and short",
    "rsi2_mean_reversion": "RSI(2) mean reversion, direct and long only",
    "momentum_12_1": "12-month momentum with a 1-month skip, long only",
}
