"""Market-specific evaluation profiles for independent backtests."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationProfile:
    market: str
    currency: str
    benchmark: str
    fill: str = "next_open"
    commission_percent: float = 0.0
    spread_bps: float = 0.0
    slippage_bps: float = 0.0


EVALUATION_PROFILES = {
    "India": EvaluationProfile("India", "INR", "^NSEI"),
    "United States": EvaluationProfile("United States", "USD", "^GSPC"),
}


def evaluation_profile(market: str) -> EvaluationProfile:
    key = str(market).strip()
    aliases = {"IN": "India", "NSE": "India", "BSE": "India",
               "US": "United States", "NYSE": "United States", "NASDAQ": "United States"}
    key = aliases.get(key.upper(), key)
    if key not in EVALUATION_PROFILES:
        raise ValueError(f"unknown evaluation market {market!r}")
    return EVALUATION_PROFILES[key]
