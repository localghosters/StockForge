"""Generate deterministic synthetic forecasting reports for both market profiles."""

from pathlib import Path

import numpy as np
import pandas as pd

from research.forecasting_evaluation import (
    ForecastEvaluationConfig,
    evaluate_asset_forecasts,
    export_forecasting_report,
)


def _synthetic_prices(seed: int, n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2019-01-02", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    open_price = close * np.exp(rng.normal(0, 0.001, n))
    high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.01, n))
    low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.01, n))
    return pd.DataFrame(
        {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(10_000, 100_000, n),
        },
        index=index,
    )


def generate_forecasting_examples(output_directory: str | Path) -> list[Path]:
    """Write all-model, all-horizon fixtures explicitly labeled as synthetic."""
    output_directory = Path(output_directory)
    config = ForecastEvaluationConfig(
        train_size=100,
        test_size=20,
        final_test_size=20,
        seed=17,
        model_params={
            "random_forest": {"n_estimators": 5, "max_depth": 3, "min_samples_leaf": 4},
            "gradient_boosting": {"n_estimators": 5, "max_depth": 2, "min_samples_leaf": 4},
        },
    )
    examples = (
        ("India", "RELIANCE.NS", 31, "india_forecasting_evaluation.json"),
        ("United States", "AAPL", 47, "united_states_forecasting_evaluation.json"),
    )
    output_paths = []
    for market, asset, seed, filename in examples:
        report = evaluate_asset_forecasts(
            _synthetic_prices(seed),
            asset,
            market,
            config=config,
            provenance={
                "provider": "deterministic synthetic fixture generator",
                "seed": seed,
                "data_classification": "synthetic fixture; not market data",
            },
        )
        output_paths.append(export_forecasting_report(report, output_directory / filename))
    return output_paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="documentation/examples")
    args = parser.parse_args()
    for path in generate_forecasting_examples(args.output):
        print(path)
