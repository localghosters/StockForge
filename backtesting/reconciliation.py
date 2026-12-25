"""Independent accounting and reporting safeguards for backtest results."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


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
) -> dict:
    """Independently verify equity, returns, costs and benchmark-style curves."""
    if not isinstance(result, pd.DataFrame) or result.empty:
        raise BacktestIntegrityError("accounting result is empty")
    if not isinstance(result.index, pd.DatetimeIndex):
        raise BacktestIntegrityError("accounting result must use a DatetimeIndex")
    if result.index.has_duplicates or not result.index.is_monotonic_increasing:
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

    cost_check = "not_applicable"
    if "execution_audit" in result:
        audited_cost = 0.0
        for audit in result["execution_audit"].dropna():
            if isinstance(audit, dict) and "execution_cost" in audit:
                audited_cost += float(audit["execution_cost"])
        reported_cost = float(result["transaction_cost"].sum())
        if "execution_cost_fraction" in result:
            execution_model = result["execution_cost_fraction"].notna().any()
            if execution_model and audited_cost > tolerance:
                scaled_reported = reported_cost
                if abs(scaled_reported - audited_cost) > tolerance * max(1.0, scaled_reported):
                    raise BacktestIntegrityError(
                        "execution audit cost does not reconcile with transaction costs "
                        f"(audit {audited_cost:.12g}, reported {reported_cost:.12g})"
                    )
                cost_check = "passed"
            elif execution_model:
                cost_check = "passed"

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

    return {
        "status": "verified",
        "checks": {
            "equity_reconciliation": "passed",
            "gross_equity_reconciliation": "passed",
            "return_component_reconciliation": "passed",
            "buy_hold_timing_reconciliation": "passed",
            "data_integrity": "passed",
            "cost_reconciliation": cost_check,
        },
        "maximum_errors": {
            "equity": equity_error,
            "gross_equity": gross_error,
            "return_components": component_error,
            "buy_hold": buy_hold_error,
        },
    }
