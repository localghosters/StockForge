"""Long-only trend filter: the one idea with decades of out-of-sample evidence.

Votes across lookbacks (default 50/100/200 days, fixed in advance, not tuned):
position = fraction of lookbacks where close is above its moving average, so it
scales in and out instead of flipping all-or-nothing. Optional volatility
targeting only ever *reduces* exposure (never leverages above 1x).

Optional rebalance band: with volatility targeting the target drifts a little every day,
which would mean tiny trades daily. A band holds the previous position unless the new target
has moved by more than `band` (in position units, 0 to 1). A full exit is never held back.
"""

import secretshield

import numpy as np
import pandas as pd

NAME = "trend_filter"
REGIMES = ["TREND", "RANGE", "NEUTRAL", "CRISIS", "WARMUP"]  # always on


def apply_band(signal, band):
    """Hysteresis: keep the held position until the target moves by more than `band`.

    The first value is taken as is. A target of exactly 0 (all averages broken) always moves
    to 0, so a band can never trap you in a position the rule wants to close.
    """
    if not band or band <= 0:
        return signal
    values = signal.to_numpy(dtype=float)
    out = values.copy()
    held = np.nan
    for i, v in enumerate(values):
        if np.isnan(v):
            continue
        if np.isnan(held) or abs(v - held) > band or (v == 0.0 and held != 0.0):
            held = v
        out[i] = held
    return pd.Series(out, index=signal.index)


def signal(df, lookbacks=(50, 100, 200), target_vol=None, vol_window=60,
           allow_short=False, band=0.0):  # allow_short accepted for selector compatibility; ignored
    if not lookbacks:
        raise ValueError("lookbacks must contain at least one positive window")
    if any(not isinstance(n, int) or n <= 0 for n in lookbacks):
        raise ValueError("lookbacks must contain positive integers")
    if target_vol is not None and (not np.isfinite(target_vol) or target_vol < 0):
        raise ValueError("target_vol must be finite and non-negative")
    if vol_window <= 0:
        raise ValueError("vol_window must be positive")
    if band < 0:
        raise ValueError("band cannot be negative")
    close = df["close"]
    votes = sum((close > close.rolling(n).mean()).astype(float) for n in lookbacks) / len(lookbacks)
    if target_vol:
        vol = close.pct_change().rolling(vol_window).std() * np.sqrt(252)
        votes = votes * (target_vol / vol).clip(upper=1.0).fillna(0.0)
    return apply_band(votes, band)
