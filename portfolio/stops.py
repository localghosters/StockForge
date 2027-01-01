"""Profit-activated trailing stop state and execution helpers."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProfitActivatedStopConfig:
    activation_threshold: float = 0.05
    trail_method: str = "fixed"
    trail_percent: float = 0.03
    atr_window: int = 14
    atr_multiplier: float = 3.0
    volatility_window: int = 20
    volatility_multiplier: float = 3.0
    minimum_distance: float = 0.01
    maximum_distance: float = 0.20
    execution: str = "close"

    def __post_init__(self):
        if not math.isfinite(self.activation_threshold) or self.activation_threshold < 0:
            raise ValueError("activation_threshold must be finite and nonnegative")
        if self.trail_method not in {"fixed", "atr", "rolling_volatility"}:
            raise ValueError("trail_method must be fixed, atr or rolling_volatility")
        if not math.isfinite(self.trail_percent) or not 0 <= self.trail_percent < 1:
            raise ValueError("trail_percent must be finite and in [0, 1)")
        if (isinstance(self.atr_window, bool) or self.atr_window < 2
                or isinstance(self.volatility_window, bool) or self.volatility_window < 2):
            raise ValueError("ATR and volatility windows must be integers >= 2")
        if not math.isfinite(self.atr_multiplier) or self.atr_multiplier < 0:
            raise ValueError("atr_multiplier must be finite and nonnegative")
        if not math.isfinite(self.volatility_multiplier) or self.volatility_multiplier < 0:
            raise ValueError("volatility_multiplier must be finite and nonnegative")
        if (not math.isfinite(self.minimum_distance) or not math.isfinite(self.maximum_distance)
                or self.minimum_distance < 0 or self.maximum_distance < self.minimum_distance
                or self.maximum_distance >= 1):
            raise ValueError("distance limits must satisfy 0 <= minimum <= maximum < 1")
        if self.execution not in {"close", "ohlc"}:
            raise ValueError("execution must be close or ohlc")


@dataclass
class ProfitActivatedStopState:
    entry_price: float
    active: bool = False
    highest_price: float | None = None
    stop_level: float | None = None
    exited: bool = False
    exit_price: float | None = None
    exit_date: object | None = None
    exit_reason: str | None = None

    def __post_init__(self):
        if not math.isfinite(float(self.entry_price)) or self.entry_price <= 0:
            raise ValueError("entry_price must be finite and positive")
        if self.highest_price is None:
            self.highest_price = float(self.entry_price)


def _validate_prices(prices, execution):
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if prices.index.hasnans or prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique, non-missing and sorted")
    required = {"close"}
    if execution == "ohlc":
        required.update({"open", "high", "low"})
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"{execution} stop execution requires: {', '.join(sorted(missing))}")
    columns = sorted(required)
    numeric = prices[columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("stop prices must be finite and positive")
    if execution == "ohlc":
        if (numeric["high"] < numeric[["open", "close"]].max(axis=1)).any():
            raise ValueError("high must be at least open and close")
        if (numeric["low"] > numeric[["open", "close"]].min(axis=1)).any():
            raise ValueError("low must be at most open and close")
    return prices.copy()


def adaptive_trailing_distance(prices, date, config):
    """Estimate a percentage distance from bars strictly before date."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique and sorted")
    loc = prices.index.searchsorted(date, side="left") - 1
    if loc < 0:
        return min(config.maximum_distance, max(config.minimum_distance, config.trail_percent))
    history = prices.iloc[:loc + 1]
    close = pd.to_numeric(history["close"], errors="coerce").dropna()
    if close.empty:
        distance = config.trail_percent
    elif config.trail_method == "fixed":
        distance = config.trail_percent
    elif config.trail_method == "rolling_volatility":
        returns = close.pct_change(fill_method=None).dropna()
        if len(returns) < config.volatility_window:
            distance = config.trail_percent
        else:
            distance = float(returns.tail(config.volatility_window).std(ddof=1)) * config.volatility_multiplier
    elif not {"high", "low"} <= set(history.columns):
        distance = config.trail_percent
    else:
        high = pd.to_numeric(history["high"], errors="coerce")
        low = pd.to_numeric(history["low"], errors="coerce")
        previous_close = close.shift(1)
        true_range = pd.concat([
            (high - low).abs(),
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ], axis=1).max(axis=1).dropna()
        if len(true_range) < config.atr_window:
            distance = config.trail_percent
        else:
            atr = float(true_range.tail(config.atr_window).mean())
            distance = atr * config.atr_multiplier / float(close.iloc[-1])
    return min(config.maximum_distance, max(config.minimum_distance, distance))


def precompute_trailing_distances(prices, config):
    """Return ``adaptive_trailing_distance`` for every bar in one pass.

    The scalar helper slices and re-parses the full price history on every
    call, which makes a stop backtest O(n^2). This precomputes the same
    distances in O(n * window). It returns ``None`` when the price frame has
    gaps in the columns the chosen method needs, so callers can keep using the
    scalar helper (which drops those observations) for that case.
    """
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError("price dates must be unique and sorted")
    minimum = config.minimum_distance
    maximum = config.maximum_distance

    def clamp(values):
        return np.clip(values, minimum, maximum)

    n = len(prices)
    fallback = min(maximum, max(minimum, config.trail_percent))
    if n == 0:
        return np.empty(0, dtype=float)
    if config.trail_method == "fixed":
        return np.full(n, fallback, dtype=float)

    close = pd.to_numeric(prices["close"], errors="coerce")
    if not np.isfinite(close.to_numpy(dtype=float)).all():
        return None
    close_values = close.to_numpy(dtype=float)

    if config.trail_method == "rolling_volatility":
        returns = close.pct_change(fill_method=None).dropna().to_numpy(dtype=float)
        window = config.volatility_window
        distances = np.full(n, fallback, dtype=float)
        for position in range(window + 1, n):
            window_returns = returns[position - 1 - window:position - 1]
            distance = float(np.std(window_returns, ddof=1)) * config.volatility_multiplier
            distances[position] = distance
        return clamp(distances)

    if not {"high", "low"} <= set(prices.columns):
        return np.full(n, fallback, dtype=float)
    high = pd.to_numeric(prices["high"], errors="coerce")
    low = pd.to_numeric(prices["low"], errors="coerce")
    if not (np.isfinite(high.to_numpy(dtype=float)).all()
            and np.isfinite(low.to_numpy(dtype=float)).all()):
        return None
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    previous_close = np.empty(n, dtype=float)
    previous_close[0] = np.nan
    previous_close[1:] = close_values[:-1]
    true_range = np.maximum.reduce([
        np.abs(high_values - low_values),
        np.abs(high_values - previous_close),
        np.abs(low_values - previous_close),
    ])
    # DataFrame.max(axis=1) skips the NaN previous close on the first bar.
    true_range[0] = high_values[0] - low_values[0]
    window = config.atr_window
    distances = np.full(n, fallback, dtype=float)
    for position in range(window, n):
        atr = float(np.mean(true_range[position - window:position]))
        distances[position] = atr * config.atr_multiplier / close_values[position - 1]
    return clamp(distances)


def _activate(state, date, price, distance):
    state.active = True
    state.highest_price = float(price)
    state.stop_level = float(price) * (1 - distance)
    return {
        "date": date,
        "event": "activated",
        "mark": float(price),
        "stop_level": state.stop_level,
        "distance": distance,
    }


def _process_bar(state, date, row, prior_close, distance, config):
    """Update one bar; old stops trigger before high-water marks are advanced."""
    events = []
    close = float(row["close"])
    if config.execution == "close":
        if not state.active:
            if close >= state.entry_price * (1 + config.activation_threshold):
                events.append(_activate(state, date, close, distance))
            return state, events
        if close <= state.stop_level:
            state.exited = True
            state.exit_price = close
            state.exit_date = date
            state.exit_reason = "close_trigger"
            events.append(_exit_event(state))
            return state, events
        state.highest_price = max(state.highest_price, close)
        candidate = state.highest_price * (1 - distance)
        state.stop_level = max(state.stop_level, candidate)
        return state, events

    open_price = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    if state.active:
        old_stop = state.stop_level
        if open_price <= old_stop:
            state.exited = True
            state.exit_price = open_price
            state.exit_date = date
            state.exit_reason = "overnight_gap"
            events.append(_exit_event(state))
            return state, events
        if low <= old_stop:
            state.exited = True
            state.exit_price = old_stop
            state.exit_date = date
            state.exit_reason = "intraday_trigger"
            events.append(_exit_event(state))
            return state, events
        if high > state.highest_price:
            candidate = high * (1 - distance)
            state.highest_price = high
            state.stop_level = max(old_stop, candidate)
            if low <= state.stop_level:
                events.append({
                    "date": date,
                    "event": "ambiguous_bar",
                    "mark": high,
                    "stop_level": state.stop_level,
                    "reason": "new_high_and_new_trail_crossed_within_bar",
                })
        return state, events

    activation_price = state.entry_price * (1 + config.activation_threshold)
    if open_price >= activation_price:
        events.append(_activate(state, date, open_price, distance))
        if low <= state.stop_level:
            state.exited = True
            state.exit_price = state.stop_level
            state.exit_date = date
            state.exit_reason = "intraday_trigger_after_open_activation"
            events.append(_exit_event(state))
        elif high > state.highest_price:
            candidate = high * (1 - distance)
            state.highest_price = high
            state.stop_level = max(state.stop_level, candidate)
            if low <= state.stop_level:
                events.append({
                    "date": date,
                    "event": "ambiguous_bar",
                    "mark": high,
                    "stop_level": state.stop_level,
                    "reason": "new_high_and_new_trail_crossed_within_bar",
                })
        return state, events
    if high >= activation_price:
        events.append(_activate(state, date, high, distance))
        if low <= state.stop_level:
            events.append({
                "date": date,
                "event": "ambiguous_bar",
                "mark": high,
                "stop_level": state.stop_level,
                "reason": "intrabar_activation_and_trigger_order_unknown",
            })
        return state, events
    return state, events


def _exit_event(state):
    return {
        "date": state.exit_date,
        "event": "exit",
        "mark": state.exit_price,
        "stop_level": state.stop_level,
        "reason": state.exit_reason,
    }


def apply_profit_activated_stop(prices, entry_price, entry_date, config=None):
    """Simulate a long stop; OHLC runs use chronological order and report ambiguity."""
    config = config or ProfitActivatedStopConfig()
    if not isinstance(config, ProfitActivatedStopConfig):
        raise ValueError("config must be a ProfitActivatedStopConfig")
    prices = _validate_prices(prices, config.execution)
    state = ProfitActivatedStopState(entry_price=float(entry_price))
    entry_date = pd.Timestamp(entry_date)
    eligible = prices.loc[prices.index >= entry_date]
    distances = precompute_trailing_distances(prices, config)
    events = []
    for date, row in eligible.iterrows():
        if state.exited:
            break
        position = prices.index.get_loc(date)
        distance = (
            float(distances[position])
            if distances is not None
            else adaptive_trailing_distance(prices, date, config)
        )
        prior_loc = position - 1
        prior_close = float(prices["close"].iloc[prior_loc]) if prior_loc >= 0 else None
        state, new_events = _process_bar(state, date, row, prior_close, distance, config)
        events.extend(new_events)
    event_frame = (
        pd.DataFrame(events).set_index("date")
        if events
        else pd.DataFrame(columns=["event", "mark", "stop_level", "distance", "reason"])
    )
    return state, event_frame
