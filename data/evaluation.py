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
    periods_per_year: int = 252


@dataclass(frozen=True)
class BenchmarkDefinition:
    key: str
    name: str
    market: str
    currency: str
    symbol: str | None
    return_type: str
    source_status: str


EVALUATION_PROFILES = {
    "India": EvaluationProfile("India", "INR", "^NSEI"),
    "United States": EvaluationProfile("United States", "USD", "^GSPC"),
}

BENCHMARKS = {
    "India": {
        "nifty50": BenchmarkDefinition(
            "nifty50", "NIFTY 50", "India", "INR", "^NSEI", "price_index",
            "Yahoo Finance symbol; verify coverage and revisions",
        ),
        "nifty500": BenchmarkDefinition(
            "nifty500", "NIFTY 500", "India", "INR", None, "price_index",
            "provider symbol not configured",
        ),
        "nifty50_tri": BenchmarkDefinition(
            "nifty50_tri", "NIFTY 50 Total Return Index", "India", "INR", None,
            "total_return_index", "licensed/authoritative total-return source required",
        ),
        "nifty500_tri": BenchmarkDefinition(
            "nifty500_tri", "NIFTY 500 Total Return Index", "India", "INR", None,
            "total_return_index", "licensed/authoritative total-return source required",
        ),
    },
    "United States": {
        "sp500": BenchmarkDefinition(
            "sp500", "S&P 500", "United States", "USD", "^GSPC", "price_index",
            "Yahoo Finance symbol; verify coverage and revisions",
        ),
        "russell3000": BenchmarkDefinition(
            "russell3000", "Russell 3000", "United States", "USD", None, "price_index",
            "provider symbol not configured",
        ),
        "sp500_tri": BenchmarkDefinition(
            "sp500_tri", "S&P 500 Total Return Index", "United States", "USD", None,
            "total_return_index", "licensed/authoritative total-return source required",
        ),
        "russell3000_tri": BenchmarkDefinition(
            "russell3000_tri", "Russell 3000 Total Return Index", "United States", "USD",
            None, "total_return_index", "licensed/authoritative total-return source required",
        ),
    },
}


def evaluation_profile(market: str) -> EvaluationProfile:
    key = str(market).strip()
    aliases = {"IN": "India", "NSE": "India", "BSE": "India",
               "US": "United States", "NYSE": "United States", "NASDAQ": "United States"}
    key = aliases.get(key.upper(), key)
    if key not in EVALUATION_PROFILES:
        raise ValueError(f"unknown evaluation market {market!r}")
    return EVALUATION_PROFILES[key]


def benchmark_definition(market: str, benchmark: str) -> BenchmarkDefinition:
    profile = evaluation_profile(market)
    if benchmark not in BENCHMARKS[profile.market]:
        raise ValueError(f"unknown {profile.market} benchmark {benchmark!r}")
    return BENCHMARKS[profile.market][benchmark]
