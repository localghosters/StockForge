import numpy as np
import pandas as pd
import pytest

from data.benchmarks import BenchmarkDataset
from data.evaluation import BenchmarkDefinition
from data.universe import ConstituentRecord, PointInTimeUniverse
from optimisation.chronology import ChronologySettings
from research.historical_validation import (
    HistoricalValidationConfig,
    ValidationScenario,
    run_historical_validation,
)


def _market_data(periods=72):
    index = pd.bdate_range("2022-01-03", periods=periods)
    trend = 100.0 * np.cumprod(1.0 + 0.0004 + np.sin(np.arange(periods) / 5) * 0.002)
    prices = pd.DataFrame(
        {
            "open": trend * 0.999,
            "high": trend * 1.01,
            "low": trend * 0.99,
            "close": trend,
            "volume": np.full(periods, 100000),
        },
        index=index,
    )
    targets = pd.DataFrame(
        {"SPY": [0.6] * periods},
        index=index,
    )
    return index, {"SPY": prices}, targets


def _config(index, **overrides):
    values = {
        "market": "United States",
        "chronology": ChronologySettings(
            test_start=index[-12].date().isoformat(),
            n_validation_folds=3,
            validation_size=10,
            embargo=2,
        ),
        "scenarios": (
            ValidationScenario("baseline", "Baseline costs", commission_rate=0.001),
            ValidationScenario(
                "stress", "Higher costs", commission_rate=0.003,
                spread_bps=8, slippage_bps=12, impact_bps=3,
            ),
        ),
        "holdout_scenario_id": "baseline",
    }
    values.update(overrides)
    return HistoricalValidationConfig(**values)


def _benchmark(index, missing=(), verification_status="verified"):
    definition = BenchmarkDefinition(
        key="fixture_total_return",
        name="Fixture total return",
        market="United States",
        currency="USD",
        symbol=None,
        return_type="total_return",
        source_status="user-supplied deterministic test fixture",
    )
    values = pd.Series(
        np.sin(np.arange(len(index)) / 6) * 0.002,
        index=index,
        name="fixture_total_return",
    )
    values = values.drop(index=list(missing))
    return BenchmarkDataset(
        definition,
        values,
        "returns",
        source="offline deterministic fixture",
        verification_status=verification_status,
    )


def test_scenario_runs_all_validation_cases_but_only_one_final_holdout_case():
    index, prices, targets = _market_data()
    result = run_historical_validation(
        prices,
        targets,
        _config(index),
    )

    validation = result["sections"]["validation_results"]
    holdout = result["sections"]["final_holdout_result"]
    assert len(validation) == 6
    assert {item["scenario_id"] for item in validation} == {"baseline", "stress"}
    assert {item["fold"] for item in validation} == {1, 2, 3}
    assert holdout["scenario_id"] == "baseline"
    assert result["sections"]["chronology"]["final_holdout_runs"] == 1
    assert result["sections"]["chronology"]["test_start"] == index[-12].isoformat()
    assert result["metadata"]["configuration"]["holdout_scenario_id"] == "baseline"
    assert result["report_schema"] == "stockforge.research-report"
    assert result["sections"]["input_data"]["target_weight_fingerprint"]
    assert any("does not select" in warning for warning in result["warnings"])


def test_scenario_runs_add_reported_regime_summaries_without_tuning():
    index, prices, targets = _market_data()
    labels = pd.Series(
        np.where(np.arange(len(index)) % 2, "trend", "range"),
        index=index,
        name="fixture_regime",
    )
    report = run_historical_validation(
        prices,
        targets,
        _config(index),
        regime_labels=labels,
    )

    assert report["sections"]["final_holdout_result"]["regime_analysis"][
        "causal_validity_verified"
    ] is False
    assert set(
        report["sections"]["final_holdout_result"]["regime_analysis"]["results"]
    ) == {"range", "trend"}
    assert any(
        "regime labels are caller-supplied" in warning.lower()
        for warning in report["warnings"]
    )


def test_benchmark_alignment_is_strict_by_default_and_explicit_when_intersected():
    index, prices, targets = _market_data()
    missing_date = index[-18]
    benchmark = _benchmark(index, missing=(missing_date,))
    config = _config(index)
    with pytest.raises(ValueError, match="strict benchmark alignment"):
        run_historical_validation(
            prices,
            targets,
            config,
            benchmark=benchmark,
        )

    intersection_config = _config(index, benchmark_alignment="intersection")
    report = run_historical_validation(
        prices,
        targets,
        intersection_config,
        benchmark=benchmark,
    )
    holdout_benchmark = report["sections"]["final_holdout_result"]["benchmark"]
    assert holdout_benchmark["alignment"]["alignment_mode"] == "intersection"
    assert holdout_benchmark["alignment"]["covers_full_portfolio_period"] is True
    validation_benchmarks = [
        item["benchmark"]
        for item in report["sections"]["validation_results"]
        if item["benchmark"] is not None
    ]
    assert any(
        not item["alignment"]["covers_full_portfolio_period"]
        for item in validation_benchmarks
    )


def test_final_holdout_only_accepts_predeclared_scenario_and_config_is_validated():
    index, _, _ = _market_data()
    with pytest.raises(ValueError, match="must name a configured scenario"):
        _config(index, holdout_scenario_id="after-the-fact")
    with pytest.raises(ValueError, match="unique"):
        _config(index, scenarios=(
            ValidationScenario("same", "one"),
            ValidationScenario("same", "two"),
        ))
    with pytest.raises(ValueError, match="positive"):
        ValidationScenario("bad", "bad power", impact_power=0)


def test_config_from_dict_reconstructs_chronology_and_scenarios():
    index, _, _ = _market_data()
    config = _config(index)
    restored = HistoricalValidationConfig.from_dict(config.to_dict())

    assert restored.to_dict() == config.to_dict()
    assert restored.chronology.test_start == config.chronology.test_start


def test_runner_rejects_bad_target_dates_and_unverified_benchmark_when_required():
    index, prices, targets = _market_data()
    extra = targets.copy()
    extra.loc[index[-1] + pd.Timedelta(days=1)] = 0.6
    with pytest.raises(ValueError, match="outside the common price history"):
        run_historical_validation(prices, extra, _config(index))

    unverified = _benchmark(index, verification_status="unverified")
    with pytest.raises(ValueError, match="benchmark is not verified"):
        run_historical_validation(
            prices,
            targets,
            _config(index, require_verified_benchmark=True),
            benchmark=unverified,
        )


def test_verified_point_in_time_universe_is_used_for_all_target_decisions():
    index, prices, targets = _market_data()
    universe = PointInTimeUniverse(
        "fixture",
        (ConstituentRecord("SPY", "NYSE", index[0], index[-1], "active"),),
        source="verified fixture",
        verification_status="verified",
        coverage={"start": index[0], "end": index[-1]},
    )
    report = run_historical_validation(
        prices,
        targets,
        _config(index),
        universe=universe,
    )
    assert report["sections"]["input_data"]["universe_fingerprint"]

    unavailable = PointInTimeUniverse(
        "fixture",
        (ConstituentRecord("SPY", "NYSE", index[0], index[20], "active"),),
        source="verified fixture",
        verification_status="verified",
        coverage={"start": index[0], "end": index[-1]},
    )
    with pytest.raises(ValueError, match="violates point-in-time universe"):
        run_historical_validation(
            prices,
            targets,
            _config(index),
            universe=unavailable,
        )
