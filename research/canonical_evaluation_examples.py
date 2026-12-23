"""Generate deterministic, synthetic reports demonstrating canonical evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.costs import CostComponent, MarketCostSchedule
from data.evaluation import evaluation_profile
from research.canonical_evaluation import (
    EvaluationConfig,
    evaluate_strategy,
    write_evaluation_report,
)


def _synthetic_prices(seed: int, n: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2024-01-02", periods=n)
    returns = rng.normal(0.0004, 0.012, n)
    close = 100 * np.cumprod(1 + returns)
    open_price = close * (1 + rng.normal(0, 0.002, n))
    benchmark_returns = rng.normal(0.0003, 0.009, n)
    benchmark_close = 100 * np.cumprod(1 + benchmark_returns)

    def frame(opens, closes):
        return pd.DataFrame(
            {
                "open": opens,
                "high": np.maximum(opens, closes) * 1.01,
                "low": np.minimum(opens, closes) * 0.99,
                "close": closes,
                "volume": 100000,
            },
            index=index,
        )

    signal = pd.Series(
        (pd.Series(close, index=index).rolling(5).mean() >
         pd.Series(close, index=index).rolling(12).mean()).astype(float).fillna(0),
        index=index,
    )
    return frame(open_price, close), frame(benchmark_close, benchmark_close), signal


def generate_example_reports(output_directory: str | Path) -> list[Path]:
    """Write India and US reports from generated data, never from market downloads."""
    output_directory = Path(output_directory)
    examples = (
        ("India", "RELIANCE.NS", 31),
        ("United States", "AAPL", 47),
    )
    paths = []
    for market, asset, seed in examples:
        profile = evaluation_profile(market)
        prices, benchmark, signal = _synthetic_prices(seed)
        if market == "India":
            schedule = MarketCostSchedule(
                market=market,
                currency=profile.currency,
                source="synthetic example assumptions; not a current fee schedule",
                spread_bps=5,
                slippage_bps=3,
                components=(
                    CostComponent("brokerage", "brokerage", 0.001),
                    CostComponent("exchange", "exchange", 0.0001),
                    CostComponent("gst", "tax", 0.18,
                                  basis="brokerage_and_exchange"),
                    CostComponent("stt", "tax", 0.00025, applies_to="sell"),
                    CostComponent("stamp_duty", "tax", 0.00015, applies_to="buy"),
                ),
            )
        else:
            schedule = MarketCostSchedule(
                market=market,
                currency=profile.currency,
                source="synthetic example assumptions; not a broker fee schedule",
                spread_bps=5,
                slippage_bps=3,
                components=(
                    CostComponent("commission", "brokerage", 0.0005),
                    CostComponent("regulatory_fee", "regulatory", 0.00002),
                ),
            )
        result = evaluate_strategy(
            prices,
            market=market,
            asset=asset,
            signal=signal,
            start=prices.index[0],
            config=EvaluationConfig(
                market=profile.market,
                currency=profile.currency,
                fill="next_open",
                initial_capital=100000,
                risk_free_rate=0.0,
            ),
            costs=schedule,
            benchmark_prices=benchmark,
            benchmark_name=profile.benchmark,
        )
        report = dict(result["report"])
        report["data_classification"] = "synthetic deterministic example; not market data"
        report["warnings"] = [
            "This example uses generated data and is not evidence about either market.",
            *report["warnings"],
        ]
        paths.append(write_evaluation_report(
            output_directory / f"{market.lower().replace(' ', '_')}_evaluation.json",
            report,
        ))
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="documentation/examples")
    arguments = parser.parse_args()
    for report_path in generate_example_reports(arguments.output):
        print(report_path)
