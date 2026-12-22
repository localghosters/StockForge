import numpy as np
import pandas as pd
import pytest

from portfolio.risk_controls import (
    ConcentrationControl,
    DrawdownControl,
    LossLimitControl,
    PositionLimits,
    VolatilityTargetControl,
    apply_position_limits,
    concentration_metrics,
    evaluate_concentration,
    evaluate_drawdown_control,
    evaluate_loss_limits,
    stress_scenarios,
    stress_test_portfolio,
    volatility_target_scale,
)


def test_position_limits_clip_weights_and_exposure():
    limits = PositionLimits(max_weight=0.6, min_weight=0.1, max_gross_exposure=1.0,
                            max_net_exposure=1.0)
    weights = apply_position_limits(pd.Series({"a": 0.8, "b": 0.1, "c": 0.5}), limits)
    assert weights["a"] <= 0.6
    assert weights.abs().sum() <= 1.0 + 1e-12
    with pytest.raises(ValueError, match="long-only"):
        apply_position_limits(pd.Series({"a": 0.5, "short": -0.1}), limits)


def test_drawdown_control_reduces_and_reactivates():
    control = DrawdownControl(warning_threshold=-0.10, reduction_threshold=-0.20,
                              reactivation_threshold=-0.05, reduced_multiplier=0.5)
    reduced = evaluate_drawdown_control(pd.Series([100, 70]), control)
    assert reduced["action"] == "reduce"
    assert reduced["multiplier"] == 0.5
    reactivated = evaluate_drawdown_control(pd.Series([100, 96]), control, reduced=True)
    assert reactivated["action"] == "reactivate"
    assert reactivated["multiplier"] == 1.0


def test_daily_weekly_monthly_loss_controls():
    index = pd.bdate_range("2024-01-01", periods=40)
    returns = pd.Series([0.001] * 39 + [-0.03], index=index)
    control = LossLimitControl(daily_limit=-0.02, weekly_limit=-0.05, monthly_limit=-0.08)
    result = evaluate_loss_limits(returns, control)
    assert result["suspended"]
    assert result["period"] in {"daily", "weekly", "monthly"}


def test_period_loss_uses_compounded_returns_and_returns_period_scope():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    returns = pd.Series([-0.10, 0.06, 0.01], index=index)
    control = LossLimitControl(daily_limit=-0.5, weekly_limit=-0.03, monthly_limit=-0.5)
    result = evaluate_loss_limits(returns, control)
    assert result["suspended"]
    assert result["period"] == "weekly"
    assert result["loss"] == pytest.approx((0.9 * 1.06 * 1.01) - 1)


def test_volatility_target_scales_exposure_between_limits():
    control = VolatilityTargetControl(target=0.10, lookback=20, periods_per_year=252,
                                      minimum_scale=0.25, maximum_scale=1.5)
    returns = pd.Series(np.full(100, 0.001))
    scale = volatility_target_scale(returns, control)
    assert scale == 1.0
    volatile = pd.Series(np.linspace(-0.05, 0.05, 100))
    scale = volatility_target_scale(volatile, control)
    assert 0.25 <= scale <= 1.5


def test_concentration_metrics_and_stress_scenarios():
    metrics = concentration_metrics({"a": 0.8, "b": 0.2})
    assert metrics["hhi"] == pytest.approx(0.68)
    assert metrics["effective_assets"] == pytest.approx(1 / 0.68)
    returns = pd.DataFrame({"a": [0.01, -0.02], "b": [0.02, -0.01]})
    shocked = stress_scenarios(returns, {"down": {"a": -0.10, "b": -0.05}})
    assert shocked.loc["down", "a"] == pytest.approx(-0.10)
    result = stress_test_portfolio({"a": 0.8, "b": 0.2}, shocked)
    assert result.loc["down", "portfolio_return"] == pytest.approx(-0.09)
    assert result.loc["down", "worst_asset_contribution"] == pytest.approx(-0.08)
    concentration = evaluate_concentration(
        {"a": 0.8, "b": 0.2}, returns,
        ConcentrationControl(max_hhi=0.5, max_abs_correlation=0.9),
    )
    assert "concentration_hhi" in concentration["warnings"]
    with pytest.raises(ValueError, match="unknown asset"):
        stress_scenarios(returns, {"bad": {"missing": -0.1}})


def test_stress_scenarios_are_one_period_direct_shocks_and_reject_invalid_returns():
    base = pd.DataFrame({"a": [0.01, -0.02], "b": [0.02, -0.01]})
    scenarios = stress_scenarios(base, {"shock": {"a": -0.5}})
    assert scenarios.loc["shock", "a"] == pytest.approx(-0.5)
    assert scenarios.loc["shock", "b"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="simple returns"):
        stress_scenarios(base, {"impossible": {"a": -1.1}})
