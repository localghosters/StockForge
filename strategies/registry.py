from strategies import trend_filter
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


def sma200(prices):
    return prices.assign(signal=(prices["close"] > prices["close"].rolling(200).mean()).astype(float))


def buy_and_hold(prices):
    return prices.assign(signal=1.0)


# To add a strategy: write a function that takes prices and returns a table
# with a "signal" column, then add it to both dictionaries below.
STRATEGIES = {
    "regime_long": regime_long,
    "regime_long_short": regime_long_short,
    "trend_filter": trend_filter_basic,
    "trend_filter_vol10": trend_filter_vol10,
    "sma200": sma200,
    "buy_and_hold": buy_and_hold,
}

DESCRIPTIONS = {
    "regime_long": "original regime gated strategies, long only",
    "regime_long_short": "original regime gated strategies, with shorts",
    "trend_filter": "long only 50/100/200 day trend vote",
    "trend_filter_vol10": "trend vote with a 10% volatility target",
    "sma200": "hold when the close is above the 200 day average",
    "buy_and_hold": "control: always invested",
}