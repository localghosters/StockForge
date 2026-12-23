"""Corporate-action records and deterministic OHLCV adjustment helpers."""

from enum import Enum
from dataclasses import dataclass

import pandas as pd


class CorporateActionType(str, Enum):
    DIVIDEND = "dividend"
    STOCK_SPLIT = "stock_split"


@dataclass(frozen=True)
class CorporateAction:
    ticker: str
    action_type: CorporateActionType
    ex_date: str
    value: float
    currency: str
    source: str

    def __post_init__(self):
        if not str(self.ticker).strip():
            raise ValueError("ticker must be non-empty")
        pd.Timestamp(self.ex_date)
        if isinstance(self.action_type, str):
            object.__setattr__(self, "action_type",
                               CorporateActionType(self.action_type))
        if not isinstance(self.value, (int, float)) or float(self.value) <= 0:
            raise ValueError("corporate-action value must be positive")


def normalize_corporate_actions(records):
    actions = []
    for record in records:
        if isinstance(record, CorporateAction):
            actions.append(record)
        else:
            actions.append(CorporateAction(**record))
    return tuple(sorted(actions, key=lambda action: pd.Timestamp(action.ex_date)))


def apply_corporate_actions(prices: pd.DataFrame, actions,
                            *, adjusted_columns=("open", "high", "low", "close")):
    """Apply only explicitly supplied events; never infer actions from price moves."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must use a DatetimeIndex")
    out = prices.copy().sort_index()
    for action in normalize_corporate_actions(actions):
        ex_date = pd.Timestamp(action.ex_date)
        if action.action_type == CorporateActionType.STOCK_SPLIT:
            ratio = float(action.value)
            mask = out.index < ex_date
            for column in adjusted_columns:
                if column in out:
                    out.loc[mask, column] = out.loc[mask, column] / ratio
            if "volume" in out:
                out.loc[mask, "volume"] = out.loc[mask, "volume"] * ratio
        elif action.action_type == CorporateActionType.DIVIDEND:
            # A dividend requires a reference close to compute a precise adjustment.
            # The action is retained; no synthetic factor is fabricated here.
            if "close" not in out:
                raise ValueError("dividend adjustment requires a close series")
    return out
