"""Independent accounting and reporting safeguards for backtest results."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from portfolio.annualization import periods_per_year


class BacktestIntegrityError(ValueError):
    """Raised when a backtest result violates a portfolio invariant."""


def _require_finite(series: pd.Series, name: str) -> None:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise BacktestIntegrityError(f"{name} contains missing or non-finite values")


def reconcile_backtest_accounting(
    result: pd.DataFrame,
    *,
    initial_capital: float,
    fill: str,
    tolerance: float = 1e-8,
    fee_rate: float = 0.0,
    execution_cost=None,
    cash_rate: float = 0.0,
    borrow_rate: float = 0.0,
) -> dict:
    """Independently verify equity, returns, costs and benchmark-style curves."""
    if not isinstance(result, pd.DataFrame) or result.empty:
        raise BacktestIntegrityError("accounting result is empty")
    positional = not isinstance(result.index, pd.DatetimeIndex)
    if isinstance(result.index, pd.DatetimeIndex) and (
        result.index.has_duplicates or not result.index.is_monotonic_increasing
    ):
        raise BacktestIntegrityError("accounting dates must be unique and sorted")
    if fill not in {"close", "next_open"}:
        raise BacktestIntegrityError("accounting fill model is invalid")
    if not math.isfinite(float(initial_capital)) or float(initial_capital) <= 0:
        raise BacktestIntegrityError("initial capital is invalid")

    required = {"equity", "strategy_return", "gross_strategy_return",
                "gross_equity", "position", "trade", "transaction_cost",
                "borrow", "cash", "buy_hold"}
    missing = required.difference(result.columns)
    if missing:
        raise BacktestIntegrityError(
            "accounting result is missing columns: " + ", ".join(sorted(missing))
        )

    for column in required:
        _require_finite(result[column], column)
    if (result["equity"] <= 0).any() or (result["gross_equity"] <= 0).any():
        raise BacktestIntegrityError("portfolio equity must remain positive")
    if (result["trade"] < -tolerance).any():
        raise BacktestIntegrityError("turnover cannot be negative")
    if (result["transaction_cost"] < -tolerance).any():
        raise BacktestIntegrityError("transaction costs cannot be negative")

    expected_equity = float(initial_capital) * (
        1 + pd.to_numeric(result["strategy_return"], errors="coerce")
    ).cumprod()
    equity_error = float(
        np.max(np.abs(
            pd.to_numeric(result["equity"], errors="coerce").to_numpy(dtype=float)
            - expected_equity.to_numpy(dtype=float)
        ))
    )
    if equity_error > tolerance * max(1.0, float(initial_capital)):
        raise BacktestIntegrityError(
            f"equity is not reconstructed from strategy_return "
            f"(maximum error {equity_error:.3g})"
        )

    expected_gross = float(initial_capital) * (
        1 + pd.to_numeric(result["gross_strategy_return"], errors="coerce")
    ).cumprod()
    gross_error = float(
        np.max(np.abs(
            pd.to_numeric(result["gross_equity"], errors="coerce").to_numpy(dtype=float)
            - expected_gross.to_numpy(dtype=float)
        ))
    )
    if gross_error > tolerance * max(1.0, float(initial_capital)):
        raise BacktestIntegrityError(
            f"gross equity is not reconstructed from gross_strategy_return "
            f"(maximum error {gross_error:.3g})"
        )

    net_components = (
        pd.to_numeric(result["gross_strategy_return"], errors="coerce")
        - pd.to_numeric(result["execution_cost_fraction"], errors="coerce")
        - pd.to_numeric(result["borrow"], errors="coerce")
        if "execution_cost_fraction" in result
        else (
            pd.to_numeric(result["gross_strategy_return"], errors="coerce")
            - pd.to_numeric(result["transaction_cost"], errors="coerce")
            / float(initial_capital)
            - pd.to_numeric(result["borrow"], errors="coerce")
        )
    )
    component_error = float(
        np.max(np.abs(
            pd.to_numeric(result["strategy_return"], errors="coerce").to_numpy(dtype=float)
            - net_components.to_numpy(dtype=float)
        ))
    )
    if component_error > tolerance:
        raise BacktestIntegrityError(
            f"net return does not reconcile from gross, cost and borrow "
            f"(maximum error {component_error:.3g})"
        )

    # Independent P&L reconstruction: this uses previous/current positions,
    # open/close session prices, cash and cost dollars rather than cumproducing
    # the reported strategy_return series.
    close = pd.to_numeric(result["close"], errors="coerce")
    position = pd.to_numeric(result["position"], errors="coerce")
    previous_position = position.shift(1).fillna(0.0)
    reported_gross = pd.to_numeric(result["gross_strategy_return"], errors="coerce")
    reconstructed_gross = pd.Series(0.0, index=result.index)
    reconstructed_cash = pd.Series(0.0, index=result.index)
    reconstructed_borrow = pd.Series(0.0, index=result.index)

    if fill == "close":
        prior_close = close.shift(1)
        session_return = previous_position * (close / prior_close - 1)
        reconstructed_gross = session_return.fillna(0.0)
        exposure = previous_position if fill == "close" else previous_position
        reconstructed_cash = (
            (1.0 - exposure.abs()).clip(lower=0.0) * cash_rate / periods_per_year()
        ).fillna(0.0)
        reconstructed_cash.iloc[0] = 0.0
        reconstructed_gross = reconstructed_gross + reconstructed_cash
        reconstructed_borrow = (
            (-exposure).clip(lower=0.0) * borrow_rate / periods_per_year()
        ).fillna(0.0)
    else:
        opens = pd.to_numeric(result["open"], errors="coerce")
        prior_close = close.shift(1)
        overnight = (opens / prior_close - 1).fillna(0.0)
        intraday = (close / opens - 1).fillna(0.0)
        for i in range(len(result)):
            if i == 0:
                continue
            held = float(previous_position.iloc[i])
            current = float(position.iloc[i])
            reconstructed_gross.iloc[i] = (
                (1 + held * float(overnight.iloc[i]))
                * (1 + current * float(intraday.iloc[i]))
                - 1
            )
            reconstructed_cash.iloc[i] = (
                (max(0.0, 1.0 - abs(held)) + max(0.0, 1.0 - abs(current)))
                * 0.5 * cash_rate / periods_per_year()
            )
            reconstructed_gross.iloc[i] += reconstructed_cash.iloc[i]
            reconstructed_borrow.iloc[i] = (
                max(0.0, -float(current)) * borrow_rate / periods_per_year()
            )

    gross_pnl_error = float(np.max(np.abs(
        reported_gross.to_numpy(dtype=float)
        - reconstructed_gross.to_numpy(dtype=float)
    )))
    if gross_pnl_error > tolerance:
        raise BacktestIntegrityError(
            f"independent position P&L does not match gross strategy return "
            f"(maximum error {gross_pnl_error:.3g})"
        )

    previous_equity = pd.Series(initial_capital, index=result.index, dtype=float)
    previous_equity.iloc[1:] = pd.to_numeric(
        result["equity"], errors="coerce"
    ).shift(1).iloc[1:].to_numpy(dtype=float)
    cost_fraction = pd.to_numeric(result["transaction_cost"], errors="coerce") / previous_equity
    if "execution_cost_fraction" in result:
        execution_fraction = pd.to_numeric(
            result["execution_cost_fraction"], errors="coerce"
        )
        cost_fraction = execution_fraction
    reported_net = pd.to_numeric(result["strategy_return"], errors="coerce")
    reconstructed_net = (
        reconstructed_gross
        - cost_fraction.fillna(0.0)
        - reconstructed_borrow
    )
    pnl_error = float(np.max(np.abs(
        reported_net.to_numpy(dtype=float)
        - reconstructed_net.to_numpy(dtype=float)
    )))
    if pnl_error > tolerance:
        raise BacktestIntegrityError(
            f"independent daily P&L does not match strategy return "
            f"(maximum error {pnl_error:.3g})"
        )

    has_trades = bool((result["trade"] > tolerance).any())
    has_reported_costs = bool((result["transaction_cost"] > tolerance).any())
    cost_check = "unavailable"
    if not has_trades and not has_reported_costs:
        cost_check = "not_applicable"
    elif execution_cost is None:
        if fee_rate == 0.0:
            if float(result["transaction_cost"].fillna(-1).sum()) == 0.0:
                cost_check = "passed"
            else:
                cost_check = "failed"
        else:
            legacy_cost = pd.Series(0.0, index=result.index)
            previous_equity = pd.Series(initial_capital, index=result.index, dtype=float)
            previous_equity.iloc[1:] = pd.to_numeric(
                result["equity"], errors="coerce"
            ).shift(1).iloc[1:].to_numpy(dtype=float)
            for i in range(len(result)):
                if i == 0:
                    continue
                if fill == "next_open" and "open" in result:
                    equity_at_order = (
                        float(previous_equity.iloc[i])
                        * (1 + float(previous_position.iloc[i])
                           * float((opens.iloc[i] / close.shift(1).iloc[i]) - 1))
                    )
                else:
                    equity_at_order = float(previous_equity.iloc[i]) * (
                        1 + float(reconstructed_gross.iloc[i])
                        - float(reconstructed_borrow.iloc[i])
                    )
                legacy_cost.iloc[i] = (
                    float(result["trade"].iloc[i]) * equity_at_order * fee_rate
                )
            cost_error = float(np.max(np.abs(
                legacy_cost.to_numpy(dtype=float)
                - pd.to_numeric(result["transaction_cost"], errors="coerce").to_numpy(dtype=float)
            )))
            cost_check = "passed" if cost_error <= tolerance * max(1.0, initial_capital) else "failed"
    else:
        audit_errors = []
        missing_audits = 0
        audited_total = 0.0
        for i in range(len(result)):
            trade = float(result["trade"].iloc[i])
            audit = result["execution_audit"].iloc[i]
            reported = float(result["transaction_cost"].iloc[i])
            if trade > tolerance:
                if not isinstance(audit, dict) or not audit:
                    missing_audits += 1
                    continue
                for name in ("execution_cost", "requested_quantity",
                             "simulated_fill_quantity", "fill_price", "state"):
                    if name not in audit:
                        missing_audits += 1
                        break
                else:
                    audit_cost = float(audit["execution_cost"])
                    if not math.isfinite(audit_cost) or audit_cost < 0:
                        audit_errors.append(
                            f"invalid audit cost on {result.index[i]}"
                        )
                    elif abs(audit_cost - reported) > tolerance * max(1.0, reported):
                        audit_errors.append(
                            f"audit/report cost mismatch on {result.index[i]} "
                            f"({audit_cost:.12g} vs {reported:.12g})"
                        )
                    audited_total += audit_cost
            elif reported > tolerance:
                audit_errors.append(
                    f"reported cost exists without a trade on {result.index[i]}"
                )
        if missing_audits:
            cost_check = "unavailable"
        elif audit_errors:
            cost_check = "failed"
        else:
            reported_total = float(pd.to_numeric(
                result["transaction_cost"], errors="coerce"
            ).sum())
            cost_check = (
                "passed" if abs(audited_total - reported_total)
                <= tolerance * max(1.0, reported_total) else "failed"
            )

    close = pd.to_numeric(result["close"], errors="coerce")
    if not np.isfinite(close.to_numpy(dtype=float)).all() or (close <= 0).any():
        raise BacktestIntegrityError("close prices must be finite and positive")
    if fill == "next_open":
        if "open" not in result:
            raise BacktestIntegrityError("next-open accounting requires open prices")
        opens = pd.to_numeric(result["open"], errors="coerce")
        if not np.isfinite(opens.to_numpy(dtype=float)).all() or (opens <= 0).any():
            raise BacktestIntegrityError("open prices must be finite and positive")
        buy_hold_returns = pd.Series(0.0, index=result.index)
        if len(result) > 1:
            buy_hold_returns.iloc[1] = close.iloc[1] / opens.iloc[1] - 1
            if len(result) > 2:
                buy_hold_returns.iloc[2:] = (
                    close.iloc[2:].to_numpy(dtype=float)
                    / close.iloc[1:-1].to_numpy(dtype=float) - 1
                )
    else:
        buy_hold_returns = pd.Series(0.0, index=result.index)
        if len(result) > 2:
            buy_hold_returns.iloc[2:] = (
                close.iloc[2:].to_numpy(dtype=float)
                / close.iloc[1:-1].to_numpy(dtype=float) - 1
            )
    expected_buy_hold = float(initial_capital) * (1 + buy_hold_returns).cumprod()
    buy_hold_error = float(
        np.max(np.abs(
            pd.to_numeric(result["buy_hold"], errors="coerce").to_numpy(dtype=float)
            - expected_buy_hold.to_numpy(dtype=float)
        ))
    )
    if buy_hold_error > tolerance * max(1.0, float(initial_capital)):
        raise BacktestIntegrityError(
            f"buy-and-hold curve does not match configured fill timing "
            f"(maximum error {buy_hold_error:.3g})"
        )

    checks = {
        "equity_reconciliation": "passed",
        "gross_equity_reconciliation": "passed",
        "return_component_reconciliation": "passed",
        "buy_hold_timing_reconciliation": "passed",
        "data_integrity": "passed",
        "cost_reconciliation": cost_check,
        "independent_pnl_reconciliation": "passed",
    }
    if "failed" in checks.values():
        status = "failed"
    elif "unavailable" in checks.values():
        status = "unavailable"
    else:
        status = "verified"

    return {
        "status": status,
        "checks": checks,
        "maximum_errors": {
            "equity": equity_error,
            "gross_equity": gross_error,
            "return_components": component_error,
            "buy_hold": buy_hold_error,
            "gross_position_pnl": gross_pnl_error,
            "independent_net_pnl": pnl_error,
        },
    }
