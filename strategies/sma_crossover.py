"""20/50-day SMA crossover, with optional confirmation filters.

The raw crossover (short average above long average = long, otherwise flat
or short) whipsaws in sideways markets: the averages cross back and forth
on noise and every cross pays the fee. It is also lagging by construction,
and no filter fixes that. What filters can do is refuse some entries, at
the cost of entering the ones they accept a little later still.

The filtered version therefore layers confirmations on entry only:

* ADX at or above `adx_min` (trend strength; `None` disables). The default
  20 matches config.ADX_RANGE, below which days are labelled RANGE.
* SMA separation of at least `min_gap_atr` ATRs (`None`/`0` disables): in a
  tight range the two averages sit on top of each other relative to the
  typical daily range, so no trade is taken until a move has pulled them
  apart. Checked on every bar, not just the cross bar (where the gap is
  zero by definition), so entry can be delayed a few bars after the cross.
* RSI(14) on the trade side of 50 (`use_rsi`) and MACD line above its
  signal line for longs, below for shorts (`use_macd`): momentum agrees
  with the crossover direction. On their own these two mostly echo the
  cross itself; they are layers, not substitutes for the gates above.
* Volume at or above `volume_mult` times its `volume_window`-day average
  on the entry bar (`use_volume`): participation at entry. Silently
  skipped when the frame has no volume column (some indices report none).

Exits are never filtered: a cross back the other way always closes the
position, so a missing confirmation can delay an entry but can never trap
a position. All defaults are conventional round numbers fixed in advance,
not fitted to any data; see documentation/METHODOLOGY.md before believing  #secretshield: ignore
any result from this strategy. `generate_signals` keeps the original raw
behaviour by default, so existing callers are unaffected. The filtered
version needs high/low/close columns (for ADX and ATR); volume is used
only if present.
"""

import secretshield

import pandas as pd

from strategies.indicators import adx, atr, hold_state, macd, rsi

NAME = "sma_crossover"
REGIMES = ["TREND", "RANGE", "NEUTRAL", "CRISIS", "WARMUP"]  # always on; filtering is inside signal()


def _entry_conditions(df, short_window, long_window, adx_min, min_gap_atr,
                      use_rsi, rsi_window, use_macd, use_volume,
                      volume_window, volume_mult):
    """Per-bar long/short entry conditions and the series behind them."""
    close = df["close"]
    sma_short = close.rolling(short_window).mean()
    sma_long = close.rolling(long_window).mean()
    long_ok = pd.Series(True, index=df.index)
    short_ok = pd.Series(True, index=df.index)
    parts = {"sma_short": sma_short, "sma_long": sma_long}

    if adx_min is not None:
        parts["adx"] = adx(df)
        long_ok &= parts["adx"] >= adx_min
        short_ok &= parts["adx"] >= adx_min
    if min_gap_atr:
        parts["atr"] = atr(df)
        separated = (sma_short - sma_long).abs() >= min_gap_atr * parts["atr"]
        long_ok &= separated
        short_ok &= separated
    if use_rsi:
        parts["rsi"] = rsi(close, rsi_window)
        long_ok &= parts["rsi"] > 50
        short_ok &= parts["rsi"] < 50
    if use_macd:
        parts["macd"], parts["macd_signal"] = macd(close)
        long_ok &= parts["macd"] > parts["macd_signal"]
        short_ok &= parts["macd"] < parts["macd_signal"]
    if use_volume and "volume" in df.columns:
        parts["volume_avg"] = df["volume"].rolling(volume_window).mean()
        confirmed = df["volume"] >= volume_mult * parts["volume_avg"]
        long_ok &= confirmed
        short_ok &= confirmed

    long_in = (sma_short > sma_long) & long_ok
    short_in = (sma_short < sma_long) & short_ok
    return long_in, short_in, parts


def signal(df, short_window=20, long_window=50, allow_short=False,
           adx_min=20.0, min_gap_atr=0.5, use_rsi=True, rsi_window=14,
           use_macd=True, use_volume=True, volume_window=20, volume_mult=1.0):
    """Filtered crossover as a position Series (-1, 0 or 1), selector-style.

    With every filter turned off (adx_min=None, min_gap_atr=0, use_rsi,
    use_macd and use_volume False) this is the raw crossover: long while
    the short average is above the long one, short while it is below
    (only when allow_short), 0 while either average is undefined. Exact
    equality of the averages holds the previous position; the original
    code forced the down value there instead, which for long-only trading
    is also 0, so the two agree in that case.
    """
    long_in, short_in, parts = _entry_conditions(
        df, short_window, long_window, adx_min, min_gap_atr, use_rsi,
        rsi_window, use_macd, use_volume, volume_window, volume_mult)
    if not allow_short:
        short_in = pd.Series(False, index=df.index)
    # Exits are the raw opposite cross: never filtered, never trapped.
    long_out = parts["sma_short"] < parts["sma_long"]
    short_out = parts["sma_short"] > parts["sma_long"]

    states = hold_state(long_in.to_numpy(), long_out.to_numpy(),
                        short_in.to_numpy(), short_out.to_numpy())
    return pd.Series(states, index=df.index, dtype=float)


def generate_signals(prices, short_window, long_window, allow_short=False, **filters):
    """Original API: returns a copy of prices with sma_short, sma_long and signal.

    Raw crossover by default, exactly as before; pass the filter keywords
    of signal() (adx_min, min_gap_atr, use_rsi, use_macd, use_volume, ...)
    to get the filtered version instead. The series behind any enabled
    filter are added as columns (adx, atr, rsi, macd, macd_signal,
    volume_avg) so a chart can show why an entry was refused.
    """
    kwargs = {"adx_min": None, "min_gap_atr": 0, "use_rsi": False,
              "use_macd": False, "use_volume": False}
    kwargs.update(filters)
    kwargs.update(short_window=short_window, long_window=long_window,
                  allow_short=allow_short)
    _, _, parts = _entry_conditions(
        prices, kwargs["short_window"], kwargs["long_window"],
        kwargs["adx_min"], kwargs["min_gap_atr"], kwargs["use_rsi"],
        kwargs.get("rsi_window", 14), kwargs["use_macd"],
        kwargs["use_volume"], kwargs.get("volume_window", 20),
        kwargs.get("volume_mult", 1.0))
    df = prices.copy()
    for name, series in parts.items():
        df[name] = series
    df["signal"] = signal(prices, **kwargs)
    df.loc[df["sma_long"].isna(), "signal"] = 0
    return df
