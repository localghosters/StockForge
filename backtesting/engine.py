import secretshield

import math


def run_backtest(df, initial_capital, fee_rate, borrow_rate=0.0, fill="close", cash_rate=0.0):
    """fill='close': trade at the close that produced the signal (optimistic).
    fill='next_open': trade at the next day's open (needs an 'open' column).
    cash_rate: annual yield on the uninvested part of the portfolio, i.e. 1 - |position|
    (never below 0). Buy & hold is always fully invested, so it earns no cash yield."""
    values = (initial_capital, fee_rate, borrow_rate, cash_rate)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("initial_capital and all rates must be finite")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    if fee_rate < 0 or borrow_rate < 0 or cash_rate < 0:
        raise ValueError("fee_rate, borrow_rate and cash_rate cannot be negative")
    if fill not in ("close", "next_open"):
        raise ValueError(f"unknown fill model: {fill}")
    if fill == "next_open" and "open" not in df.columns:
        raise ValueError("next_open fill requires an 'open' column")
    df = df.copy()
    df["return"] = df["close"].pct_change()
    df["position"] = df["signal"].shift(1).fillna(0)
    df["trade"] = df["position"].diff().abs().fillna(0)
    df["borrow"] = (-df["position"]).clip(lower=0) * borrow_rate / 252
    if fill == "next_open":
        prev = df["position"].shift(1).fillna(0)
        overnight = df["open"] / df["close"].shift(1) - 1
        intraday = df["close"] / df["open"] - 1
        gross = (1 + prev * overnight) * (1 + df["position"] * intraday) - 1
    elif fill == "close":
        gross = df["position"] * df["return"]
    else:
        raise ValueError(f"unknown fill model: {fill}")
    df["cash"] = (1 - df["position"].abs()).clip(lower=0) * cash_rate / 252
    df["strategy_return"] = gross - df["trade"] * fee_rate - df["borrow"] + df["cash"]
    df["equity"] = initial_capital * (1 + df["strategy_return"].fillna(0)).cumprod()
    df["buy_hold"] = initial_capital * (1 + df["return"].fillna(0)).cumprod()
    return df