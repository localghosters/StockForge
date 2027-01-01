import secretshield

import math
import numpy as np
import pandas as pd

from portfolio.annualization import periods_per_year

from backtesting.execution import ExecutionCostModel, LiquidityConstraints, simulate_order
from backtesting.reconciliation import reconcile_backtest_accounting
from portfolio.stops import (
    ProfitActivatedStopConfig,
    ProfitActivatedStopState,
    _process_bar,
    adaptive_trailing_distance,
    precompute_trailing_distances,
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
    transaction_costs, equity_values, gross_equity_values = [], [], []
    overnight_returns, intraday_returns = [], []
    equity = float(initial_capital)
    gross_equity = float(initial_capital)
    stop_state = None
    stop_entry_date = None
    stopped_until_flat = False
    held = 0.0
    dates = list(out.index)
    trailing_distances = precompute_trailing_distances(out, config)

    for i, (date, row) in enumerate(out.iterrows()):
        raw = float(raw_positions.iloc[i])
        close = float(row["close"])
        prior_close = float(out["close"].iloc[i - 1]) if i > 0 else None
        open_price = float(row["open"]) if fill == "next_open" else prior_close
        events = []
        exit_price = None
        exit_reason = None

        if raw == 0 and fill == "next_open":
            stopped_until_flat = False
            stop_state = None
            stop_entry_date = None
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
            transaction_costs.append(0.0)
            equity_values.append(equity)
            gross_equity_values.append(gross_equity)
            overnight_returns.append(0.0)
            intraday_returns.append(0.0)
            held = 0.0
            continue

        overnight_return = 0.0
        intraday_return = 0.0
        traded = 0.0
        end_position = target
        if fill == "close":
            gross = held * (close / prior_close - 1)
            end_position = held
            if (
                held > 0 and stop_state is not None and i > 1
                and stop_entry_date is not None and dates[i - 1] > stop_entry_date
            ):
                trigger_date = dates[i - 1]
                trigger_row = out.iloc[i - 1]
                trigger_prior_close = float(out["close"].iloc[i - 2])
                distance = (
                    float(trailing_distances[i - 1])
                    if trailing_distances is not None
                    else adaptive_trailing_distance(out, trigger_date, config)
                )
                stop_state, events = _process_bar(
                    stop_state, trigger_date, trigger_row, trigger_prior_close,
                    distance, config,
                )
                if stop_state.exited:
                    exit_price = close
                    exit_reason = stop_state.exit_reason
                    events = [dict(event) for event in events]
                    for event in events:
                        if event.get("event") == "exit":
                            event["trigger_price"] = event["mark"]
                            event["mark"] = close
                            event["execution_date"] = date
                    traded = abs(held)
                    end_position = 0.0
                    stopped_until_flat = raw > 0
            if exit_price is None:
                desired = 0.0 if stopped_until_flat else raw
                if desired < 0:
                    raise ValueError("profit-activated stops currently support long positions only")
                traded += abs(desired - end_position)
                end_position = desired
                if raw == 0:
                    stopped_until_flat = False
                if end_position == 0:
                    stop_state = None
                    stop_entry_date = None
                elif held == 0 or stop_state is None:
                    stop_state = ProfitActivatedStopState(entry_price=close)
                    stop_entry_date = date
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
                    stop_entry_date = None
                elif stop_state is None:
                    stop_state = ProfitActivatedStopState(entry_price=float(row["open"]))
                    stop_entry_date = date

                if target > 0:
                    distance = (
                        float(trailing_distances[i])
                        if trailing_distances is not None
                        else adaptive_trailing_distance(out, date, config)
                    )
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
        execution_cost_fraction = 0.0
        transaction_cost = 0.0
        execution_record = None
        equity_at_order = (
            equity * (1 + held * overnight_return)
            if fill == "next_open" else equity * (1 + gross)
        )
        if not math.isfinite(equity_at_order) or equity_at_order <= 0:
            raise ValueError(f"backtest equity became invalid on {date}")
        if execution_cost is not None and traded > 0:
            side = "buy" if end_position > held else "sell"
            cost_model = _execution_model_for(execution_cost, date, side)
            fill_price = float(row["close"]) if fill == "close" else float(row["open"])
            volume = float(row["volume"]) if "volume" in out and pd.notna(row["volume"]) else None
            requested_quantity = traded * equity_at_order / fill_price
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
            execution_record["requested_notional"] = traded * equity_at_order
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
            transaction_cost = float(execution_record["execution_cost"])
            execution_cost_fraction = transaction_cost / equity
            end_position = held + (end_position - held) * fill_fraction
            traded = abs(end_position - held)
            if fill == "close":
                pass
            elif exit_reason == "overnight_gap":
                gross_returns[-1] = held * overnight_return
            else:
                gross_returns[-1] = (
                    (1 + held * overnight_return)
                    * (1 + end_position * (close / float(row["open"]) - 1))
                    - 1
                )
        if execution_cost is None:
            transaction_cost = traded * equity_at_order * fee_rate
        execution_cost_fraction = transaction_cost / equity
        borrow_cost = 0.0
        exposure = held if fill == "close" else end_position
        if fill == "next_open":
            cash_return = _split_session_exposure_cash(
                held, end_position, cash_rate
            )
        else:
            cash_return = max(0.0, 1.0 - abs(exposure)) * cash_rate / periods_per_year()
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
        transaction_costs.append(transaction_cost)
        gross_return = gross_returns[-1] + cash_return
        net_return = gross_return - execution_cost_fraction - borrow_cost
        equity *= 1 + net_return
        gross_equity *= 1 + gross_return
        if not math.isfinite(equity) or equity <= 0 or not math.isfinite(gross_equity) or gross_equity <= 0:
            raise ValueError(f"backtest equity became invalid on {date}")
        equity_values.append(equity)
        gross_equity_values.append(gross_equity)
        overnight_returns.append(overnight_return)
        intraday_returns.append(intraday_return)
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
    out["transaction_cost"] = transaction_costs
    out["borrow"] = 0.0
    out["cash"] = cash_returns
    out["gross_strategy_return"] = pd.Series(gross_returns, index=out.index) + out["cash"]
    out["strategy_return"] = (
        out["gross_strategy_return"] - out["execution_cost_fraction"] - out["borrow"]
    )
    out["equity"] = equity_values
    out["gross_equity"] = gross_equity_values
    out["overnight_return"] = overnight_returns
    out["intraday_return"] = intraday_returns
    out["buy_hold"] = _buy_hold_equity(
        out["close"], out.get("open"), initial_capital, fill
    )
    return out


def _execution_model_for(execution_cost, date, side):
    model = execution_cost(date, side) if callable(execution_cost) else execution_cost
    if not isinstance(model, ExecutionCostModel):
        raise ValueError("execution_cost must resolve to an ExecutionCostModel")
    return model


def _buy_hold_equity(close, open_prices, initial_capital, fill):
    returns = np.zeros(len(close), dtype=float)
    if fill == "next_open" and len(close) > 1:
        returns[1] = float(close.iloc[1]) / float(open_prices.iloc[1]) - 1
        if len(close) > 2:
            returns[2:] = (
                close.iloc[2:].to_numpy(dtype=float)
                / close.iloc[1:-1].to_numpy(dtype=float) - 1
            )
    elif len(close) > 2:
        returns[2:] = (
            close.iloc[2:].to_numpy(dtype=float)
            / close.iloc[1:-1].to_numpy(dtype=float) - 1
        )
    return initial_capital * np.cumprod(1 + returns)


def _split_session_exposure_cash(old_exposure, new_exposure, cash_rate):
    """Approximate the separate overnight and intraday exposure for daily cash yield."""
    cash_fraction_old = max(0.0, 1.0 - abs(float(old_exposure)))
    cash_fraction_new = max(0.0, 1.0 - abs(float(new_exposure)))
    return (cash_fraction_old + cash_fraction_new) * 0.5 * cash_rate / periods_per_year()


def _run_backtest_without_stop(
    df, initial_capital, fee_rate, borrow_rate, fill, cash_rate,
    execution_cost, liquidity,
):
    out = df.copy()
    out["return"] = out["close"].pct_change()
    raw_positions = out["signal"].shift(1).fillna(0).astype(float)
    held = 0.0
    equity = float(initial_capital)
    gross_equity = float(initial_capital)
    rows = []
    audits = []

    for i, (date, row) in enumerate(out.iterrows()):
        close = float(row["close"])
        prior_close = float(out["close"].iloc[i - 1]) if i else None
        target = float(raw_positions.iloc[i])
        open_price = float(row["open"]) if fill == "next_open" else close
        overnight = (
            float(row["open"]) / prior_close - 1
            if fill == "next_open" and i else 0.0
        )
        intraday = (
            close / float(row["open"]) - 1
            if fill == "next_open" and i else 0.0
        )
        close_to_close = close / prior_close - 1 if i else 0.0
        exposure = held if fill == "close" else target
        gross = (
            (1 + held * overnight) * (1 + target * intraday) - 1
            if fill == "next_open" and i else
            held * close_to_close if fill == "close" else 0.0
        )
        cash_return = max(0.0, 1.0 - abs(exposure)) * cash_rate / periods_per_year()
        borrow_cost = max(0.0, -exposure) * borrow_rate / periods_per_year()
        marked_equity = (
            equity * (1 + gross + cash_return - borrow_cost)
            if fill == "close" else equity
        )
        if fill == "close" and (
            not math.isfinite(marked_equity) or marked_equity <= 0
        ):
            raise ValueError(f"backtest equity became invalid on {date}")
        equity_at_order = (
            equity * (1 + held * overnight)
            if fill == "next_open" and i else marked_equity
        )
        if not math.isfinite(equity_at_order) or equity_at_order <= 0:
            raise ValueError(f"backtest equity became invalid on {date}")
        position_before_order = held
        order_position = target if (fill == "next_open" and i) else (
            target if fill == "close" and i else held
        )
        requested_change = order_position - position_before_order
        actual_position = position_before_order
        actual_turnover = 0.0
        transaction_cost = 0.0
        execution_record = None

        if i and abs(requested_change) > 1e-12:
            side = "buy" if requested_change > 0 else "sell"
            reference_price = open_price if fill == "next_open" else close
            requested_notional = abs(requested_change) * equity_at_order
            if execution_cost is None:
                actual_position = order_position
                actual_turnover = abs(requested_change)
                transaction_cost = actual_turnover * equity_at_order * fee_rate
            else:
                requested_quantity = requested_notional / reference_price
                model = _execution_model_for(execution_cost, date, side)
                volume = (
                    float(row["volume"])
                    if "volume" in out and pd.notna(row["volume"]) else None
                )
                execution_record = simulate_order(
                    side=side,
                    order_type="market",
                    requested_quantity=requested_quantity,
                    reference_price=reference_price,
                    available_volume=volume,
                    liquidity=liquidity,
                    cost_model=model,
                    signal_timestamp=out.index[i - 1],
                    order_timestamp=date,
                )
                filled_fraction = (
                    float(execution_record["simulated_fill_quantity"]) / requested_quantity
                )
                actual_position = position_before_order + requested_change * filled_fraction
                actual_turnover = abs(actual_position - position_before_order)
                transaction_cost = float(execution_record["execution_cost"])
                execution_record.update({
                    "requested_notional": requested_notional,
                    "requested_position_change": abs(requested_change),
                    "actual_executed_notional": (
                        float(execution_record["simulated_fill_quantity"])
                        * float(execution_record["fill_price"] or 0.0)
                    ),
                    "fill_fraction": filled_fraction,
                    "execution_model": "next_bar" if fill == "next_open" else "next_close",
                })

        if fill == "next_open" and i:
            gross = (1 + held * overnight) * (1 + actual_position * intraday) - 1
            exposure = actual_position
            cash_return = _split_session_exposure_cash(
                held, actual_position, cash_rate
            )
            borrow_cost = max(0.0, -exposure) * borrow_rate / periods_per_year()
        elif fill == "close":
            exposure = held
            cash_return = max(0.0, 1.0 - abs(exposure)) * cash_rate / periods_per_year()
            borrow_cost = max(0.0, -exposure) * borrow_rate / periods_per_year()
        if i == 0:
            cash_return = 0.0
            borrow_cost = 0.0
        transaction_cost_fraction = transaction_cost / equity
        net_return = gross + cash_return - borrow_cost - transaction_cost_fraction
        gross_return = gross + cash_return
        next_equity = equity * (1 + net_return)
        next_gross_equity = gross_equity * (1 + gross_return)
        if (
            not math.isfinite(next_equity) or next_equity <= 0
            or not math.isfinite(next_gross_equity) or next_gross_equity <= 0
        ):
            raise ValueError(f"backtest equity became invalid on {date}")

        rows.append({
            "position": actual_position if i else 0.0,
            "trade": actual_turnover,
            "overnight_return": overnight,
            "intraday_return": intraday,
            "gross_strategy_return": gross_return,
            "transaction_cost": transaction_cost,
            "execution_cost_fraction": transaction_cost_fraction,
            "borrow": borrow_cost,
            "cash": cash_return,
            "strategy_return": net_return,
            "equity": next_equity,
            "gross_equity": next_gross_equity,
            "execution_audit": execution_record,
        })
        equity, gross_equity = next_equity, next_gross_equity
        held = actual_position if fill == "next_open" or i else held
        if fill == "close" and i:
            held = actual_position
        audits.append(execution_record)

    accounting = pd.DataFrame(rows, index=out.index)
    for column in accounting:
        out[column] = accounting[column]
    out["raw_position"] = raw_positions
    out["buy_hold"] = _buy_hold_equity(
        out["close"], out.get("open"), initial_capital, fill
    )
    out.attrs["fill_assumption"] = (
        "next_available_close" if fill == "close" else "next_available_open"
    )
    return out


def run_backtest(df, initial_capital, fee_rate, borrow_rate=0.0, fill="close", cash_rate=0.0,
                 profit_stop=None, execution_cost=None, liquidity=None):
    """Apply close-generated signals at the next available close or open.
    fill='close' trades at the next bar's close, not the close that generated a signal.
    fill='next_open' trades at the next day's open (needs an 'open' column).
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
    if df.index.has_duplicates:
        raise ValueError("price frame dates must be unique")
    if not isinstance(df.index, pd.DatetimeIndex):
        if fill == "next_open":
            if not pd.api.types.is_integer_dtype(df.index.dtype):
                raise ValueError(
                    "next_open backtests require a genuine DatetimeIndex or positional integer index"
                )
        elif not pd.api.types.is_integer_dtype(df.index.dtype):
            raise ValueError(
                "close backtests require a DatetimeIndex or positional integer index"
            )
        df = df.copy()
        df.attrs["index_type"] = "positional"
        df.attrs["provenance"] = (
            f"positional-index {fill}-fill simulation; no market dates"
        )
    elif not df.index.is_monotonic_increasing:
        raise ValueError("price frame dates must be sorted in ascending order")
    if df.index.hasnans:
        raise ValueError("price frame dates cannot contain missing values")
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
            "next_available_close" if fill == "close" else "next_available_open"
        )
    else:
        result = _run_backtest_without_stop(
            df, initial_capital, fee_rate, borrow_rate, fill, cash_rate,
            execution_cost, liquidity,
        )
    result.attrs["integrity"] = reconcile_backtest_accounting(
        result,
        initial_capital=initial_capital,
        fill=fill,
        fee_rate=fee_rate,
        execution_cost=execution_cost,
        cash_rate=cash_rate,
        borrow_rate=borrow_rate,
    )
    return result
