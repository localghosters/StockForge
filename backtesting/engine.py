import secretshield

import math
import numpy as np
import pandas as pd

from backtesting.execution import ExecutionCostModel, LiquidityConstraints, simulate_order
from portfolio.stops import (
    ProfitActivatedStopConfig,
    ProfitActivatedStopState,
    _process_bar,
    adaptive_trailing_distance,
)


def _run_backtest_with_stop(df, initial_capital, fee_rate, borrow_rate, fill, cash_rate, config,
                            execution_cost=None, liquidity=None):
    if not isinstance(config, ProfitActivatedStopConfig):
        raise ValueError("profit_stop must be a ProfitActivatedStopConfig")
    if config.execution == "ohlc":
        if fill != "next_open":
            raise ValueError("OHLC stop execution requires fill='next_open'")
        required = {"open", "high", "low"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"OHLC stop execution requires: {', '.join(sorted(missing))}")
    if (df["signal"].shift(1).fillna(0) < 0).any():
        raise ValueError("profit-activated stops currently support long positions only")
    if config.execution == "ohlc":
        numeric = df[["open", "high", "low", "close"]].astype(float)
        if not np.isfinite(numeric.to_numpy()).all() or (numeric <= 0).any().any():
            raise ValueError("OHLC stop prices must be finite and positive")
        if (numeric["high"] < numeric[["open", "close"]].max(axis=1)).any():
            raise ValueError("high must be at least open and close")
        if (numeric["low"] > numeric[["open", "close"]].min(axis=1)).any():
            raise ValueError("low must be at most open and close")

    out = df.copy()
    out["return"] = out["close"].pct_change()
    raw_positions = out["signal"].shift(1).fillna(0).astype(float)
    if not raw_positions.map(math.isfinite).all():
        raise ValueError("signals must be finite")
    positions, turnovers, gross_returns, cash_returns = [], [], [], []
    stop_levels, stop_exits, stop_exit_prices, stop_ambiguous, stop_event_labels = [], [], [], [], []
    execution_cost_fractions, execution_audits = [], []
    stop_state = None
    stopped_until_flat = False
    held = 0.0
    dates = list(out.index)

    for i, (date, row) in enumerate(out.iterrows()):
        raw = float(raw_positions.iloc[i])
        close = float(row["close"])
        prior_close = float(out["close"].iloc[i - 1]) if i > 0 else None
        open_price = float(row["open"]) if fill == "next_open" else prior_close
        events = []
        exit_price = None
        exit_reason = None

        if raw == 0:
            stopped_until_flat = False
            stop_state = None
        target = 0.0 if stopped_until_flat else raw
        if target < 0:
            raise ValueError("profit-activated stops currently support long positions only")

        if i == 0 or prior_close is None:
            positions.append(0.0)
            turnovers.append(0.0)
            gross_returns.append(0.0)
            cash_returns.append(0.0)
            stop_levels.append(np.nan)
            stop_exits.append(False)
            stop_exit_prices.append(np.nan)
            stop_ambiguous.append(False)
            stop_event_labels.append("")
            execution_cost_fractions.append(0.0)
            execution_audits.append(None)
            held = 0.0
            continue

        overnight_return = 0.0
        intraday_return = 0.0
        traded = 0.0
        end_position = target
        if fill == "close":
            traded += abs(target - held)
            if target == 0:
                stop_state = None
            elif stop_state is None:
                stop_state = ProfitActivatedStopState(entry_price=prior_close)

            gross = target * (close / prior_close - 1)
            if target > 0:
                distance = adaptive_trailing_distance(out, date, config)
                stop_state, events = _process_bar(
                    stop_state, date, row, prior_close, distance, config
                )
                if stop_state.exited:
                    exit_price = stop_state.exit_price
                    exit_reason = stop_state.exit_reason
                    traded += target
                    end_position = 0.0
                    stopped_until_flat = raw > 0
            gross_returns.append(gross)
        else:
            overnight_return = float(row["open"]) / prior_close - 1
            if (stop_state is not None and stop_state.active and not stop_state.exited
                    and float(row["open"]) <= stop_state.stop_level):
                stop_state.exited = True
                stop_state.exit_price = float(row["open"])
                stop_state.exit_date = date
                stop_state.exit_reason = "overnight_gap"
                events = [{
                    "date": date,
                    "event": "exit",
                    "mark": stop_state.exit_price,
                    "stop_level": stop_state.stop_level,
                    "reason": stop_state.exit_reason,
                }]
                exit_price = stop_state.exit_price
                exit_reason = stop_state.exit_reason
                traded += abs(held)
                end_position = 0.0
                stopped_until_flat = raw > 0
                intraday_return = 0.0
            else:
                traded += abs(target - held)
                if target == 0:
                    stop_state = None
                elif stop_state is None:
                    stop_state = ProfitActivatedStopState(entry_price=float(row["open"]))

                if target > 0:
                    distance = adaptive_trailing_distance(out, date, config)
                    stop_state, events = _process_bar(
                        stop_state, date, row, prior_close, distance, config
                    )
                    if stop_state.exited:
                        exit_price = stop_state.exit_price
                        exit_reason = stop_state.exit_reason
                        if exit_reason == "overnight_gap":
                            intraday_return = 0.0
                            traded += abs(target)
                        else:
                            intraday_return = target * (exit_price / float(row["open"]) - 1)
                            traded += abs(target)
                        end_position = 0.0
                        stopped_until_flat = raw > 0
                    else:
                        intraday_return = target * (close / float(row["open"]) - 1)
            gross_returns.append((1 + held * overnight_return) * (1 + intraday_return) - 1)

        if exit_reason == "overnight_gap" and fill == "next_open":
            gross_returns[-1] = held * overnight_return
        fee_cost = traded * fee_rate
        execution_cost_fraction = 0.0
        execution_record = None
        if execution_cost is not None and traded > 0:
            side = "buy" if end_position > held else "sell"
            cost_model = _execution_model_for(execution_cost, date, side)
            fill_price = float(row["close"]) if fill == "close" else float(row["open"])
            volume = float(row["volume"]) if "volume" in out and pd.notna(row["volume"]) else None
            requested_quantity = traded * initial_capital / fill_price
            execution_record = simulate_order(
                side=side,
                order_type="market",
                requested_quantity=requested_quantity,
                reference_price=fill_price,
                available_volume=volume,
                liquidity=liquidity,
                cost_model=cost_model,
                signal_timestamp=dates[i - 1] if i > 0 else date,
                order_timestamp=date,
            )
            execution_record["requested_notional"] = traded * initial_capital
            execution_record["requested_position_change"] = traded
            execution_record["actual_executed_notional"] = (
                execution_record["simulated_fill_quantity"]
                * float(execution_record["fill_price"] or 0.0)
            )
            fill_fraction = (
                float(execution_record["simulated_fill_quantity"]) / requested_quantity
                if requested_quantity > 0 else 0.0
            )
            execution_record["fill_fraction"] = fill_fraction
            execution_record["execution_model"] = "close" if fill == "close" else "next_bar"
            execution_cost_fraction = float(execution_record["execution_cost"]) / initial_capital
            end_position = held + (end_position - held) * fill_fraction
            traded = abs(end_position - held)
            if fill == "close":
                gross_returns[-1] = end_position * (close / prior_close - 1)
            elif exit_reason == "overnight_gap":
                gross_returns[-1] = held * overnight_return
            else:
                gross_returns[-1] = (
                    (1 + held * overnight_return)
                    * (1 + end_position * (close / float(row["open"]) - 1))
                    - 1
                )
        borrow_cost = 0.0
        cash_return = max(0.0, 1.0 - abs(end_position)) * cash_rate / 252
        cash_returns.append(cash_return)
        positions.append(end_position)
        turnovers.append(traded)
        stop_levels.append(stop_state.stop_level if stop_state is not None else np.nan)
        stop_exits.append(exit_price is not None)
        stop_exit_prices.append(exit_price if exit_price is not None else np.nan)
        stop_ambiguous.append(any(event.get("event") == "ambiguous_bar" for event in events))
        stop_event_labels.append(";".join(event["event"] for event in events))
        execution_cost_fractions.append(execution_cost_fraction)
        execution_audits.append(execution_record)
        held = end_position

    out["raw_position"] = raw_positions
    out["position"] = positions
    out["trade"] = turnovers
    out["stop_level"] = stop_levels
    out["stop_exit_price"] = stop_exit_prices
    out["stop_exit"] = stop_exits
    out["stop_ambiguous"] = stop_ambiguous
    out["stop_event"] = stop_event_labels
    out["execution_cost_fraction"] = execution_cost_fractions
    out["execution_audit"] = execution_audits
    out["borrow"] = 0.0
    out["cash"] = cash_returns
    cost_fraction = (
        pd.Series(execution_cost_fractions, index=out.index)
        if execution_cost is not None
        else out["trade"] * fee_rate
    )
    out["strategy_return"] = (
        pd.Series(gross_returns, index=out.index) - cost_fraction - out["borrow"] + out["cash"]
    )
    out["equity"] = initial_capital * (1 + out["strategy_return"].fillna(0)).cumprod()
    out["buy_hold"] = initial_capital * (1 + out["return"].fillna(0)).cumprod()
    return out


def _execution_model_for(execution_cost, date, side):
    model = execution_cost(date, side) if callable(execution_cost) else execution_cost
    if not isinstance(model, ExecutionCostModel):
        raise ValueError("execution_cost must resolve to an ExecutionCostModel")
    return model


def run_backtest(df, initial_capital, fee_rate, borrow_rate=0.0, fill="close", cash_rate=0.0,
                 profit_stop=None, execution_cost=None, liquidity=None):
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
    if execution_cost is not None and not (
        isinstance(execution_cost, ExecutionCostModel) or callable(execution_cost)
    ):
        raise ValueError("execution_cost must be ExecutionCostModel or a date/side resolver")
    if execution_cost is not None and fee_rate != 0:
        raise ValueError("fee_rate must be zero when execution_cost is configured")
    if liquidity is not None and not isinstance(liquidity, LiquidityConstraints):
        raise ValueError("liquidity must be LiquidityConstraints")
    if fill not in ("close", "next_open"):
        raise ValueError(f"unknown fill model: {fill}")
    if fill == "next_open" and "open" not in df.columns:
        raise ValueError("next_open fill requires an 'open' column")
    if df.empty:
        raise ValueError("price frame cannot be empty")
    required = {"close", "signal"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"price frame is missing required columns: {', '.join(sorted(missing))}")
    def _finite_positive(value):
        try:
            number = float(value)
            return math.isfinite(number) and number > 0
        except (TypeError, ValueError, OverflowError):
            return False

    def _finite(value):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    if not df["close"].map(_finite_positive).all():
        raise ValueError("close prices must be finite and positive")
    if not df["signal"].map(_finite).all():
        raise ValueError("signals must be finite")
    if fill == "next_open":
        if not df["open"].map(_finite_positive).all():
            raise ValueError("open prices must be finite and positive")
    if profit_stop is not None:
        result = _run_backtest_with_stop(
            df, initial_capital, fee_rate, borrow_rate, fill, cash_rate, profit_stop,
            execution_cost, liquidity
        )
        result.attrs["fill_assumption"] = (
            "optimistic_close_fill" if fill == "close" else "next_available_open"
        )
        return result
    df = df.copy()
    df["return"] = df["close"].pct_change()
    df["raw_position"] = df["signal"].shift(1).fillna(0)
    df["position"] = df["raw_position"].copy()

    stop_events = []
    stop_state = None
    if profit_stop is not None:
        if not isinstance(profit_stop, ProfitActivatedStopConfig):
            raise ValueError("profit_stop must be a ProfitActivatedStopConfig")
        if profit_stop.execution == "ohlc" and not {"high", "low", "open"}.issubset(df.columns):
            raise ValueError("ohlc profit_stop requires open, high and low columns")
        for date, row in df.iterrows():
            raw = float(row["raw_position"])
            close = float(row["close"])
            if raw < 0:
                stop_state = None
                df.loc[date, "position"] = raw
                continue
            if raw == 0:
                stop_state = None
                df.loc[date, "position"] = 0.0
                continue
            if stop_state is None or abs(stop_state.entry_price) <= 0:
                stop_state = ProfitActivatedStopState(entry_price=close)
            elif stop_state.exited:
                df.loc[date, "position"] = 0.0
                continue

            distance = adaptive_trailing_distance(df, date, profit_stop)
            activation_this_bar = False
            if not stop_state.active:
                activation_mark = close
                if profit_stop.execution == "ohlc" and "high" in df.columns:
                    activation_mark = float(row["high"])
                if activation_mark / stop_state.entry_price - 1 >= profit_stop.activation_threshold:
                    activation_this_bar = True
                    stop_state.active = True
                    stop_state.highest_price = activation_mark
                    stop_state.stop_level = activation_mark * (1 - distance)
                    stop_events.append({
                        "date": date,
                        "event": "activated",
                        "mark": activation_mark,
                        "stop_level": stop_state.stop_level,
                        "distance": distance,
                    })
            if stop_state.active:
                if profit_stop.execution == "ohlc":
                    high = float(row["high"])
                    low = float(row["low"])
                    open_price = float(row["open"])
                    stop_state.highest_price = max(stop_state.highest_price or high, high)
                    candidate = stop_state.highest_price * (1 - distance)
                    stop_state.stop_level = max(stop_state.stop_level or candidate, candidate)
                    prior_close = df["close"].shift(1).loc[date]
                    if open_price <= stop_state.stop_level and open_price < prior_close:
                        stop_state.exited = True
                        stop_state.exit_price = open_price
                        stop_state.exit_reason = "overnight_gap"
                    elif low <= stop_state.stop_level:
                        ambiguous = activation_this_bar and low <= high * (1 - distance)
                        if ambiguous:
                            stop_events.append({
                                "date": date,
                                "event": "ambiguous_bar",
                                "mark": activation_mark,
                                "stop_level": activation_mark * (1 - distance),
                                "reason": "intrabar_activation_and_trigger_order_unknown",
                            })
                        else:
                            stop_state.exited = True
                            stop_state.exit_price = stop_state.stop_level
                            stop_state.exit_reason = "intraday_trigger"
                else:
                    stop_state.highest_price = max(stop_state.highest_price or close, close)
                    candidate = stop_state.highest_price * (1 - distance)
                    stop_state.stop_level = max(stop_state.stop_level or candidate, candidate)
                    if close <= stop_state.stop_level:
                        stop_state.exited = True
                        stop_state.exit_price = close
                        stop_state.exit_reason = "close_trigger"
            if stop_state.exited:
                df.loc[date, "position"] = 0.0
                stop_events.append({
                    "date": date,
                    "event": "exit",
                    "mark": stop_state.exit_price,
                    "stop_level": stop_state.stop_level,
                    "reason": stop_state.exit_reason,
                })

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
    execution_audit = []
    if execution_cost is not None:
        cost_fraction = np.zeros(len(df), dtype=float)
        actual_positions = np.zeros(len(df), dtype=float)
        actual_turnovers = np.zeros(len(df), dtype=float)
        held = 0.0
        for i, (date, row) in enumerate(df.iterrows()):
            target = float(row["position"])
            requested_change = target - held
            if abs(requested_change) <= 1e-12:
                execution_audit.append(None)
                actual_positions[i] = held
                continue
            fill_price = float(row["open"]) if fill == "next_open" else float(row["close"])
            side = "buy" if requested_change > 0 else "sell"
            cost_model = _execution_model_for(execution_cost, date, side)
            volume = float(row["volume"]) if "volume" in df and pd.notna(row["volume"]) else None
            requested_quantity = abs(requested_change) * initial_capital / fill_price
            record = simulate_order(
                side=side,
                order_type="market",
                requested_quantity=requested_quantity,
                reference_price=fill_price,
                available_volume=volume,
                liquidity=liquidity,
                cost_model=cost_model,
                signal_timestamp=df.index[i - 1] if i > 0 else date,
                order_timestamp=date,
            )
            record["requested_notional"] = abs(requested_change) * initial_capital
            record["requested_position_change"] = abs(requested_change)
            record["actual_executed_notional"] = (
                record["simulated_fill_quantity"] * float(record["fill_price"] or 0.0)
            )
            filled_fraction = (
                float(record["simulated_fill_quantity"]) / requested_quantity
                if requested_quantity > 0 else 0.0
            )
            record["fill_fraction"] = filled_fraction
            record["execution_model"] = "next_bar" if fill == "next_open" else "close"
            cost_fraction[i] = float(record["execution_cost"]) / initial_capital
            execution_audit.append(record)
            held += requested_change * filled_fraction
            actual_positions[i] = held
            actual_turnovers[i] = abs(requested_change * filled_fraction)
        df["position"] = actual_positions
        df["trade"] = actual_turnovers
        df["execution_cost_fraction"] = cost_fraction
        df["execution_audit"] = execution_audit
        df["borrow"] = (-df["position"]).clip(lower=0) * borrow_rate / 252
        df["cash"] = (1 - df["position"].abs()).clip(lower=0) * cash_rate / 252
        if fill == "next_open":
            prev = df["position"].shift(1).fillna(0)
            overnight = df["open"] / df["close"].shift(1) - 1
            intraday = df["close"] / df["open"] - 1
            gross = (1 + prev * overnight) * (1 + df["position"] * intraday) - 1
        else:
            gross = df["position"] * df["return"]
        df["strategy_return"] = gross - cost_fraction - df["borrow"] + df["cash"]
    else:
        df["strategy_return"] = gross - df["trade"] * fee_rate - df["borrow"] + df["cash"]
    df["equity"] = initial_capital * (1 + df["strategy_return"].fillna(0)).cumprod()
    df["buy_hold"] = initial_capital * (1 + df["return"].fillna(0)).cumprod()
    df["stop_event"] = ""
    if stop_events:
        for event in stop_events:
            df.loc[event["date"], "stop_event"] = event["event"]
    df.attrs["fill_assumption"] = (
        "optimistic_close_fill" if fill == "close" else "next_available_open"
    )
    return df