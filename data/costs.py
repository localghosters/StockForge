"""Configurable, effective-dated simulated market-cost assumptions.

Rates are assumptions supplied by the caller, not asserted exchange fee schedules.
"""

from dataclasses import dataclass
from datetime import date
import math
from numbers import Real
from typing import Iterable

from backtesting.execution import ExecutionCostModel


_COST_BASES = {
    "notional": (),
    "brokerage": ("brokerage",),
    "exchange": ("exchange",),
    "brokerage_and_exchange": ("brokerage", "exchange"),
}


@dataclass(frozen=True)
class CostComponent:
    name: str
    category: str
    rate: float
    basis: str = "notional"
    applies_to: str = "both"
    effective_from: str = "1900-01-01"
    effective_to: str | None = None

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not isinstance(self.category, str)
            or not self.category.strip()
        ):
            raise ValueError("cost component name and category must be non-empty")
        if self.basis not in {*_COST_BASES, "per_order"}:
            raise ValueError(f"unsupported cost basis {self.basis!r}")
        if self.applies_to not in {"both", "buy", "sell"}:
            raise ValueError("applies_to must be 'both', 'buy' or 'sell'")
        if (
            isinstance(self.rate, bool)
            or not isinstance(self.rate, Real)
            or not math.isfinite(float(self.rate))
            or self.rate < 0
        ):
            raise ValueError("cost component rate must be finite and nonnegative")
        start = date.fromisoformat(str(self.effective_from))
        end = date.fromisoformat(str(self.effective_to)) if self.effective_to else None
        if end is not None and end < start:
            raise ValueError("effective_to cannot precede effective_from")

    def active(self, when, side):
        day = date.fromisoformat(str(when)[:10])
        start = date.fromisoformat(str(self.effective_from))
        end = date.fromisoformat(str(self.effective_to)) if self.effective_to else None
        return (
            start <= day
            and (end is None or day <= end)
            and self.applies_to in {"both", side}
        )


@dataclass(frozen=True)
class MarketCostSchedule:
    market: str
    currency: str
    components: tuple[CostComponent, ...] = ()
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    impact_bps: float = 0.0
    impact_power: float = 1.0
    assumption_type: str = "simulated_estimate"
    source: str = "user-configured; no universal fee schedule applied"

    def __post_init__(self):
        if (
            not isinstance(self.market, str)
            or not self.market.strip()
            or not isinstance(self.currency, str)
            or not self.currency.strip()
        ):
            raise ValueError("market and currency must be non-empty strings")
        if self.assumption_type not in {"simulated_estimate", "historical_fee_schedule"}:
            raise ValueError(
                "assumption_type must be simulated_estimate or historical_fee_schedule"
            )
        for name, value in (
            ("spread_bps", self.spread_bps),
            ("slippage_bps", self.slippage_bps),
            ("impact_bps", self.impact_bps),
            ("impact_power", self.impact_power),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        object.__setattr__(self, "components", tuple(self.components))
        if any(not isinstance(item, CostComponent) for item in self.components):
            raise ValueError("components must contain CostComponent values")

    def component_amounts(self, when, side, notional):
        """Return cost estimates by component for one executed order."""
        active = [item for item in self.components if item.active(when, side)]
        rates_by_category = {}
        amounts = {}
        for component in active:
            if component.basis == "per_order":
                amounts[component.name] = amounts.get(component.name, 0.0) + component.rate
            elif component.basis == "notional":
                rates_by_category[component.category] = (
                    rates_by_category.get(component.category, 0.0) + component.rate
                )
                amounts[component.name] = (
                    amounts.get(component.name, 0.0) + notional * component.rate
                )
        for component in active:
            if component.basis in _COST_BASES and component.basis != "notional":
                base_rate = sum(
                    rates_by_category.get(category, 0.0)
                    for category in _COST_BASES[component.basis]
                )
                amounts[component.name] = (
                    amounts.get(component.name, 0.0)
                    + notional * base_rate * component.rate
                )
        return amounts

    def execution_model(self, when, side):
        active = [item for item in self.components if item.active(when, side)]
        rates = {}
        fixed = 0.0
        for component in active:
            if component.basis == "per_order":
                fixed += component.rate
            elif component.basis == "notional":
                rates[component.category] = rates.get(component.category, 0.0) + component.rate
        total_rate = sum(rates.values())
        total_rate += sum(
            component.rate * sum(rates.get(category, 0.0) for category in _COST_BASES[component.basis])
            for component in active
            if component.basis in _COST_BASES and component.basis != "notional"
        )
        return ExecutionCostModel(
            commission_fixed=fixed,
            commission_percent=total_rate,
            spread_bps=self.spread_bps,
            slippage_bps=self.slippage_bps,
            impact_bps=self.impact_bps,
            impact_power=self.impact_power,
        )

    def resolver(self, when, side):
        return self.execution_model(when, side)


def zero_cost_schedule(market: str, currency: str) -> MarketCostSchedule:
    return MarketCostSchedule(market=market, currency=currency)


def cost_schedule(market: str, currency: str,
                   components: Iterable[CostComponent] = (), **assumptions):
    return MarketCostSchedule(
        market=market,
        currency=currency,
        components=tuple(components),
        **assumptions,
    )
