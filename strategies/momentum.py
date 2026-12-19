"""Simple 12-month momentum with a 1-month skip, fixed in advance."""

import secretshield

import pandas as pd

NAME = "momentum_12_1"
REGIMES = ["TREND", "RANGE", "NEUTRAL", "CRISIS", "WARMUP"]


def signal(df, lookback=252, skip=21, allow_short=False):
    """Long-only by default: be invested when trailing 12-1 month momentum is positive."""
    if (not isinstance(lookback, int) or not isinstance(skip, int)
            or lookback < 2 or skip < 0 or lookback <= skip):
        raise ValueError("lookback and skip must be integers; lookback must be greater than skip")

    close = df["close"]
    momentum = close.shift(skip) / close.shift(lookback) - 1.0
    return (momentum > 0).astype(float).where(momentum.notna(), 0.0)
