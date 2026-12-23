"""Deterministic execution costs, liquidity constraints, fills, and audit records."""

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionCostModel:
    commission_fixed: float = 0.0
    commission_percent: float = 0.0
    minimum_cost: float = 0.0
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    impact_bps: float = 0.0
    impact_power: float = 1.0

    def __post_init__(self):
        for name, value in (
            ("commission_fixed", self.commission_fixed),
            ("commission_percent", self.commission_percent),
            ("minimum_cost", self.minimum_cost),
            ("spread_bps", self.spread_bps),
            ("slippage_bps", self.slippage_bps),
            ("impact_bps", self.impact_bps),
            ("impact_power", self.impact_power),
        ):
            if not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if any(float(value) < 0 for value in (
            self.commission_fixed,
            self.commission_percent,
            self.minimum_cost,
            self.spread_bps,
            self.slippage_bps,
            self.impact_bps,
        )):
            raise ValueError("execution costs and spread/slippage/impact cannot be negative")
        if self.impact_power < 0:
            raise ValueError("impact_power cannot be negative")

    def fill_price(self, side, reference_price, participation=0.0):
        reference = float(reference_price)
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("reference_price must be finite and positive")
        if side not in {"buy", "sell"}:
            raise ValueError("side must be buy or sell")
        participation = float(participation)
        if not math.isfinite(participation) or participation < 0:
            raise ValueError("participation must be finite and nonnegative")
        half_spread = float(self.spread_bps) / 10000 / 2
        slippage = float(self.slippage_bps) / 10000
        impact = float(self.impact_bps) / 10000 * participation ** float(self.impact_power)
        adjustment = half_spread + slippage + impact
        fill = reference * (1 + adjustment if side == "buy" else 1 - adjustment)
        if not math.isfinite(fill) or fill <= 0:
            raise ValueError("execution assumptions produce an invalid fill price")
        return fill

    def transaction_cost(self, filled_quantity, fill_price, participation=0.0):
        """Return commission/fees only; adverse price effects are in the fill price."""
        quantity = float(filled_quantity)
        price = float(fill_price)
        if not math.isfinite(quantity) or quantity < 0:
            raise ValueError("filled_quantity must be finite and nonnegative")
        if not math.isfinite(price) or price <= 0:
            raise ValueError("fill_price must be finite and positive")
        notional = quantity * price
        commission = float(self.commission_fixed) + float(self.commission_percent) * notional
        if quantity == 0:
            return 0.0
        return float(max(commission, float(self.minimum_cost)))


@dataclass(frozen=True)
class LiquidityConstraints:
    max_participation: float = 1.0
    max_order_quantity: float | None = None
    min_volume: float = 0.0
    require_volume: bool = False
    allow_partial_fills: bool = True
    order_expiry_bars: int | None = None

    def __post_init__(self):
        if not math.isfinite(self.max_participation) or not 0 < self.max_participation <= 1:
            raise ValueError("max_participation must be between zero and one")
        if self.max_order_quantity is not None and (
            not math.isfinite(self.max_order_quantity) or self.max_order_quantity < 0
        ):
            raise ValueError("max_order_quantity must be finite and nonnegative")
        if not math.isfinite(self.min_volume) or self.min_volume < 0:
            raise ValueError("min_volume must be finite and nonnegative")
        if not isinstance(self.require_volume, bool) or not isinstance(self.allow_partial_fills, bool):
            raise ValueError("require_volume and allow_partial_fills must be booleans")
        if self.order_expiry_bars is not None and (
            isinstance(self.order_expiry_bars, bool)
            or not isinstance(self.order_expiry_bars, (int, np.integer))
            or self.order_expiry_bars < 1
        ):
            raise ValueError("order_expiry_bars must be a positive integer")


def simulate_order(
    *,
    side,
    order_type,
    requested_quantity,
    reference_price,
    limit_price=None,
    stop_price=None,
    available_volume=None,
    volume=None,
    liquidity=None,
    cost_model=None,
    signal_timestamp=None,
    order_timestamp=None,
):
    """Simulate one deterministic order and return a complete execution audit record."""
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    if order_type not in {"market", "limit", "stop"}:
        raise ValueError("order_type must be market, limit or stop")
    quantity = float(requested_quantity)
    reference = float(reference_price)
    if not math.isfinite(quantity) or quantity <= 0:
        raise ValueError("requested_quantity must be finite and positive")
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("reference_price must be finite and positive")
    liquidity = liquidity or LiquidityConstraints()
    cost_model = cost_model or ExecutionCostModel()
    if not isinstance(liquidity, LiquidityConstraints):
        raise ValueError("liquidity must be LiquidityConstraints")
    if not isinstance(cost_model, ExecutionCostModel):
        raise ValueError("cost_model must be ExecutionCostModel")

    rejection = None
    if available_volume is None:
        available_volume = volume
    needs_volume = (
        liquidity.require_volume
        or liquidity.max_participation < 1
        or liquidity.min_volume > 0
    )
    if needs_volume and (
        available_volume is None or not math.isfinite(float(available_volume))
    ):
        rejection = "volume_unavailable"
    if rejection is None and available_volume is not None:
        available_volume = float(available_volume)
        if not math.isfinite(available_volume) or available_volume < 0:
            rejection = "invalid_volume"
        elif available_volume < liquidity.min_volume:
            rejection = "below_minimum_liquidity"

    fill_quantity = quantity
    if rejection is None:
        if liquidity.max_order_quantity is not None:
            fill_quantity = min(fill_quantity, float(liquidity.max_order_quantity))
        if available_volume is not None:
            capacity = available_volume * liquidity.max_participation
            if not liquidity.allow_partial_fills:
                if quantity > capacity + 1e-12:
                    rejection = "partial_fills_disabled"
                else:
                    fill_quantity = quantity
            else:
                fill_quantity = min(fill_quantity, capacity)

    if rejection is None:
        normalized_limit = None
        if order_type == "limit":
            normalized_limit = float(limit_price) if limit_price is not None else reference
            if not math.isfinite(normalized_limit) or normalized_limit <= 0:
                rejection = "invalid_limit_price"
            elif side == "buy" and reference > normalized_limit:
                rejection = "limit_not_reached"
            elif side == "sell" and reference < normalized_limit:
                rejection = "limit_not_reached"
        elif order_type == "stop":
            stop = float(stop_price) if stop_price is not None else reference
            if not math.isfinite(stop) or stop <= 0:
                rejection = "invalid_stop_price"
            elif side == "buy" and reference < stop:
                rejection = "stop_not_reached"
            elif side == "sell" and reference > stop:
                rejection = "stop_not_reached"

    if rejection is not None:
        fill_quantity = 0.0

    fill_quantity = max(0.0, float(fill_quantity))
    participation = (
        fill_quantity / float(available_volume)
        if available_volume is not None and float(available_volume) > 0
        else 0.0
    )
    fill_price = (
        cost_model.fill_price(side, reference, participation)
        if fill_quantity > 0 else None
    )
    if fill_price is not None and order_type == "limit":
        fill_price = (
            min(fill_price, normalized_limit)
            if side == "buy" else max(fill_price, normalized_limit)
        )
    commission_cost = (
        cost_model.transaction_cost(fill_quantity, fill_price, participation)
        if fill_quantity > 0 else 0.0
    )
    price_impact_cost = (
        fill_quantity * abs(float(fill_price) - reference)
        if fill_quantity > 0 else 0.0
    )
    cost = commission_cost + price_impact_cost
    remaining = max(0.0, quantity - fill_quantity)
    state = "filled" if remaining <= 1e-12 else ("partially_filled" if fill_quantity > 0 else "rejected")
    if state == "rejected" and rejection is None:
        rejection = "no_liquidity"
    return {
        "signal_timestamp": signal_timestamp,
        "order_creation_timestamp": order_timestamp,
        "side": side,
        "order_type": order_type,
        "execution_model": "next_bar" if order_timestamp is not None else "market",
        "requested_quantity": quantity,
        "requested_price": reference,
        "limit_price": limit_price,
        "stop_price": stop_price,
        "simulated_fill_quantity": fill_quantity,
        "fill_price": fill_price,
        "commission_cost": commission_cost,
        "price_impact_cost": price_impact_cost,
        "execution_cost": cost,
        "rejected_quantity": remaining if rejection is not None else 0.0,
        "remaining_quantity": remaining,
        "state": state,
        "reason": rejection,
    }
