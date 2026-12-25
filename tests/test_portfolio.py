import secretshield

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

import portfolio.allocation as allocation
from portfolio.allocation import AllocationError, allocate_weights
from portfolio.backtest import backtest_portfolio
from portfolio.risk import analyze_portfolio, drawdown_series, risk_contributions
from portfolio.risk_controls import (
    ConcentrationControl,
    DrawdownControl,
    HoldingPeriodControl,
    LossLimitControl,
    PositionLimits,
)


def synthetic_returns(n=420, seed=41):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-02", periods=n)
    common = rng.normal(0.0002, 0.006, n)
    return pd.DataFrame({
        "steady": 0.0007 + common + rng.normal(0, 0.006, n),
        "low_vol": 0.0005 + common * 0.45 + rng.normal(0, 0.003, n),
        "volatile": 0.0004 + rng.normal(0, 0.014, n),
    }, index=index)


@pytest.mark.parametrize(
    "method",
    [
        "equal_weight", "inverse_volatility", "minimum_variance",
        "maximum_sharpe", "risk_parity", "momentum",
    ],
)
def test_allocation_methods_return_long_only_normalized_weights(method):
    weights = allocate_weights(synthetic_returns(), method, min_observations=60)
    assert weights.index.tolist() == ["steady", "low_vol", "volatile"]
    assert np.isfinite(weights.to_numpy()).all()
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1.0)


def test_momentum_allocator_uses_trailing_returns_and_holds_cash_without_positive_signal():
    index = pd.bdate_range("2024-01-02", periods=80)
    history = pd.DataFrame(
        {
            "leader": np.full(80, 0.01),
            "laggard": np.full(80, -0.01),
        },
        index=index,
    )
    weights = allocate_weights(history, "momentum", min_observations=30)
    assert weights["leader"] == pytest.approx(1.0)
    assert weights["laggard"] == pytest.approx(0.0)

    losing = allocate_weights(-history.abs(), "momentum", min_observations=30)
    assert losing.eq(0.0).all()
    with pytest.raises(AllocationError, match="minimum weights"):
        allocate_weights(
            -history.abs(), "momentum", min_observations=30, min_weight=0.01
        )


@pytest.mark.parametrize(
    "method",
    [
        "equal_weight", "inverse_volatility", "minimum_variance",
        "maximum_sharpe", "risk_parity", "momentum",
    ],
)
def test_group_exposure_caps_apply_to_every_allocator(method):
    history = synthetic_returns()[["steady", "low_vol", "volatile"]]
    weights = allocate_weights(
        history,
        method,
        min_observations=60,
        asset_groups={"steady": "growth", "low_vol": "growth", "volatile": "defensive"},
        group_limits={"growth": 0.4},
    )
    assert weights[["steady", "low_vol"]].sum() <= 0.4 + 1e-8
    assert weights.sum() == pytest.approx(1.0)


def test_group_constraints_validate_metadata_and_feasibility():
    history = synthetic_returns()[["steady", "low_vol", "volatile"]]
    groups = {"steady": "growth", "low_vol": "growth", "volatile": "defensive"}
    with pytest.raises(AllocationError, match="missing assets"):
        allocate_weights(
            history, min_observations=60, asset_groups={"steady": "growth"},
            group_limits={"growth": 0.5},
        )
    constrained = allocate_weights(
        history, min_observations=60, asset_groups=groups,
        group_limits={"growth": 0.2, "defensive": 0.2},
    )
    assert constrained.sum() == pytest.approx(0.4)
    with pytest.raises(AllocationError, match="minimum position weights"):
        allocate_weights(
            history, min_observations=60, min_weight=0.3,
            asset_groups=groups, group_limits={"growth": 0.5},
        )


def test_allocation_respects_bounds_and_reports_residual_cash():
    returns = synthetic_returns()[["steady", "low_vol"]]
    weights = allocate_weights(
        returns, "equal_weight", min_observations=30, min_weight=0.1, max_weight=0.3
    )
    assert weights.between(0.1, 0.3).all()
    assert weights.sum() == pytest.approx(0.6)
    assert 1 - weights.sum() == pytest.approx(0.4)
    reserved = allocate_weights(
        returns, "equal_weight", min_observations=30, cash_reserve=0.2
    )
    assert reserved.sum() == pytest.approx(0.8)
    all_cash = allocate_weights(
        returns, "minimum_variance", min_observations=30, cash_reserve=1.0
    )
    assert all_cash.sum() == 0.0
    with pytest.raises(AllocationError, match="cash_reserve"):
        allocate_weights(returns, min_observations=30, cash_reserve=1.1)


def test_infeasible_bounds_and_insufficient_or_invalid_history_fail_clearly():
    returns = synthetic_returns(40)
    with pytest.raises(AllocationError, match="minimum weight bounds"):
        allocate_weights(returns, min_observations=20, min_weight=0.5)
    with pytest.raises(AllocationError, match="complete return observations"):
        allocate_weights(returns.iloc[:10], min_observations=20)
    invalid = returns.copy()
    invalid.iloc[0, 0] = np.inf
    with pytest.raises(AllocationError, match="infinite"):
        allocate_weights(invalid, min_observations=20)
    invalid = invalid.astype(object)
    invalid.iloc[0, 0] = "not-a-return"
    with pytest.raises(AllocationError, match="non-numeric"):
        allocate_weights(invalid, min_observations=20)


def test_covariance_regularization_handles_singular_assets():
    source = synthetic_returns()[["steady"]]
    returns = pd.concat([source, source.rename(columns={"steady": "copy"})], axis=1)
    weights = allocate_weights(returns, "minimum_variance", min_observations=60)
    assert np.isfinite(weights.to_numpy()).all()
    assert weights.sum() == pytest.approx(1.0)


def test_optimization_handles_single_asset_and_rejects_zero_volatility_inputs():
    returns = synthetic_returns()[["low_vol"]]
    for method in ("equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity"):
        weights = allocate_weights(returns, method, min_observations=60)
        assert weights.iloc[0] == pytest.approx(1.0)

    flat = pd.DataFrame({"flat": np.full(80, 0.001), "variable": np.linspace(-0.02, 0.02, 80)})
    assert allocate_weights(flat, "equal_weight", min_observations=30).sum() == pytest.approx(1.0)
    for method in ("inverse_volatility", "minimum_variance", "risk_parity"):
        with pytest.raises(AllocationError, match="zero-volatility"):
            allocate_weights(flat, method, min_observations=30)
    with pytest.raises(AllocationError, match="undefined for a zero-volatility"):
        allocate_weights(flat, "maximum_sharpe", min_observations=30)


def test_risk_parity_balances_asset_risk_contributions():
    rng = np.random.default_rng(8)
    returns = pd.DataFrame({
        "low_vol": rng.normal(0.0005, 0.01, 1000),
        "high_vol": rng.normal(0.0005, 0.03, 1000),
    })
    weights = allocate_weights(returns, "risk_parity", min_observations=60)
    covariance = returns.cov().to_numpy()
    contributions = weights.to_numpy() * (covariance @ weights.to_numpy())
    shares = contributions / contributions.sum()
    assert shares == pytest.approx([0.5, 0.5], abs=1e-4)


def test_custom_risk_budget_targets_covariance_risk_shares():
    rng = np.random.default_rng(18)
    returns = pd.DataFrame({
        "lower_vol": rng.normal(0.0003, 0.01, 2000),
        "higher_vol": rng.normal(0.0002, 0.03, 2000),
    })
    weights = allocate_weights(
        returns,
        "risk_budget",
        min_observations=60,
        risk_budgets={"lower_vol": 0.75, "higher_vol": 0.25},
    )
    covariance = returns.cov().to_numpy()
    contributions = weights.to_numpy() * (covariance @ weights.to_numpy())
    shares = contributions / contributions.sum()
    assert shares == pytest.approx([0.75, 0.25], abs=0.01)

    bounded = allocate_weights(
        returns,
        "risk_budget",
        min_observations=60,
        risk_budgets={"lower_vol": 0.75, "higher_vol": 0.25},
        asset_groups={"lower_vol": "stable", "higher_vol": "high-volatility"},
        group_limits={"high-volatility": 0.10},
    )
    assert bounded["higher_vol"] <= 0.10 + 1e-8
    assert bounded.sum() == pytest.approx(1.0)

    with pytest.raises(AllocationError, match="missing assets"):
        allocate_weights(
            returns,
            "risk_budget",
            min_observations=60,
            risk_budgets={"lower_vol": 1.0},
        )
    with pytest.raises(AllocationError, match="only be used"):
        allocate_weights(
            returns,
            "equal_weight",
            min_observations=60,
            risk_budgets={"lower_vol": 0.5, "higher_vol": 0.5},
        )


def test_optimizer_nonconvergence_is_not_silently_accepted(monkeypatch):
    monkeypatch.setattr(
        allocation,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(success=False, message="not converged"),
    )
    with pytest.raises(AllocationError, match="not converged"):
        allocate_weights(synthetic_returns(), "minimum_variance", min_observations=60)


def test_maximum_sharpe_refuses_nonpositive_estimated_excess_returns():
    returns = -0.001 + synthetic_returns()[["steady", "low_vol"]].sub(0.0007)
    with pytest.raises(AllocationError, match="positive estimated return"):
        allocate_weights(returns, "maximum_sharpe", min_observations=60)


def test_risk_metrics_and_drawdown_use_initial_capital_as_a_peak():
    returns = pd.Series([0.1, -0.1], index=pd.date_range("2024-01-01", periods=2))
    metrics = analyze_portfolio(returns, periods_per_year=2)
    assert metrics["annualized_volatility"] == pytest.approx(0.2)
    assert metrics["max_drawdown"] == pytest.approx(-0.1)
    assert metrics["current_drawdown"] == pytest.approx(-0.1)
    assert drawdown_series(pd.Series([-0.05])).iloc[0] == pytest.approx(-0.05)
    with pytest.raises(ValueError, match="numeric range"):
        analyze_portfolio(pd.Series([1e308, 1e308]))


def test_risk_contributions_and_concentration_are_portfolio_level():
    returns = synthetic_returns()[["steady", "low_vol"]]
    weights = pd.Series({"steady": 0.5, "low_vol": 0.5})
    contributions = risk_contributions(returns, weights)
    total_volatility = np.sqrt(weights.to_numpy() @ returns.cov().to_numpy() @ weights.to_numpy())
    assert contributions["risk_contribution"].sum() == pytest.approx(total_volatility)
    assert contributions["risk_contribution_pct"].sum() == pytest.approx(1.0)

    metrics = analyze_portfolio(
        returns.iloc[:, 0] * 0 + 0.001,
        weights=pd.Series({"steady": 0.5, "low_vol": 0.5, "cash": 0.0}),
        asset_returns=returns,
    )
    assert metrics["concentration_hhi"] == pytest.approx(0.5)
    assert metrics["effective_number_of_assets"] == pytest.approx(2.0)
    assert metrics["invested_exposure"] == pytest.approx(1.0)
    assert set(metrics["correlation"].columns) == {"steady", "low_vol"}


def test_backtest_weights_are_lagged_and_future_returns_cannot_change_them():
    returns = synthetic_returns()
    start = returns.index[100]
    changed = returns.copy()
    changed.loc[start:, "volatile"] += 0.2
    first = backtest_portfolio(
        returns, method="minimum_variance", lookback=60, min_observations=30,
        rebalance="monthly", start=start,
    )
    second = backtest_portfolio(
        changed, method="minimum_variance", lookback=60, min_observations=30,
        rebalance="monthly", start=start,
    )
    pd.testing.assert_series_equal(first["weights"].iloc[0], second["weights"].iloc[0])


def test_momentum_backtest_is_causal_and_group_caps_survive_rebalancing():
    returns = synthetic_returns()
    start = returns.index[100]
    altered = returns.copy()
    altered.loc[start:, "steady"] = -0.2
    kwargs = {
        "method": "momentum",
        "lookback": 60,
        "min_observations": 30,
        "rebalance": "monthly",
        "start": start,
        "asset_groups": {
            "steady": "growth", "low_vol": "growth", "volatile": "defensive"
        },
        "group_limits": {"growth": 0.45},
    }
    first = backtest_portfolio(returns, **kwargs)
    second = backtest_portfolio(altered, **kwargs)
    pd.testing.assert_series_equal(first["weights"].iloc[0], second["weights"].iloc[0])
    rebalance_rows = first["rebalances"]
    assert (rebalance_rows["steady"] + rebalance_rows["low_vol"]).max() <= 0.45 + 1e-8


def test_backtest_accounts_for_costs_cash_and_compares_benchmarks():
    returns = synthetic_returns()
    start = returns.index[100]
    no_cost = backtest_portfolio(
        returns, lookback=60, min_observations=30, rebalance="daily",
        fee_rate=0, max_weight=0.2, cash_rate=0.03, start=start,
    )
    with_cost = backtest_portfolio(
        returns, lookback=60, min_observations=30, rebalance="daily",
        fee_rate=0.01, max_weight=0.2, cash_rate=0.03, start=start,
    )
    assert no_cost["weights"]["cash"].min() >= 0.4 - 1e-8
    assert with_cost["daily"]["portfolio_return"].iloc[0] < no_cost["daily"]["portfolio_return"].iloc[0]
    assert with_cost["daily"]["portfolio_transaction_cost"].iloc[0] > 0
    assert "portfolio_gross_return" in with_cost["daily"]
    assert with_cost["metrics"]["portfolio"]["cash_exposure"] >= 0.4 - 1e-8
    assert with_cost["metrics"]["portfolio"]["average_cash_exposure"] >= 0.4 - 1e-8
    assert with_cost["metrics"]["portfolio"]["turnover_per_year"] > 0
    assert set(with_cost["metrics"]) == {"portfolio", "equal_weight", "buy_hold"}
    assert len(with_cost["buy_hold_rebalances"]) == 1
    assert with_cost["daily"]["buy_hold_equity"].index.equals(with_cost["daily"].index)


def test_backtest_respects_explicit_cash_reserve():
    returns = synthetic_returns()
    result = backtest_portfolio(
        returns, lookback=60, min_observations=30, cash_reserve=0.25,
        start=returns.index[100],
    )
    assert (result["rebalances"]["cash_weight"] >= 0.25 - 1e-8).all()


def test_backtest_excludes_incomplete_dates_and_rejects_insufficient_training():
    returns = synthetic_returns()
    returns.iloc[105, 0] = np.nan
    result = backtest_portfolio(
        returns, lookback=60, min_observations=30, start=returns.index[100]
    )
    assert returns.index[105] not in result["daily"].index
    assert any("Excluded" in warning for warning in result["warnings"])
    with pytest.raises(ValueError, match="precede the scored period"):
        backtest_portfolio(
            returns, lookback=60, min_observations=30, start=returns.index[20]
        )


def test_backtest_fails_if_compounded_equity_exceeds_numeric_range():
    index = pd.bdate_range("2024-01-02", periods=4)
    returns = pd.DataFrame({"asset": [1e308, 1e308, 1e308, 1e308]}, index=index)
    with pytest.raises(ValueError, match="numeric range"):
        backtest_portfolio(returns, lookback=2, min_observations=2, start=index[2])


def test_rebalance_frequency_changes_trade_count():
    returns = synthetic_returns()
    start = returns.index[100]
    daily = backtest_portfolio(
        returns, lookback=60, min_observations=30, rebalance="daily", start=start
    )
    monthly = backtest_portfolio(
        returns, lookback=60, min_observations=30, rebalance="monthly", start=start
    )
    assert len(daily["rebalances"]) > len(monthly["rebalances"])
    assert daily["daily"]["portfolio_turnover"].sum() > monthly["daily"]["portfolio_turnover"].sum()


def test_position_limits_apply_to_simulated_allocation_and_preserve_cash():
    returns = synthetic_returns()
    result = backtest_portfolio(
        returns,
        method="equal_weight",
        lookback=60,
        min_observations=30,
        rebalance="daily",
        start=returns.index[100],
        risk_controls={
            "position_limits": PositionLimits(
                max_weight=0.25, min_weight=0.0,
                max_gross_exposure=0.6, max_net_exposure=0.6,
            )
        },
    )
    assert (result["weights"].drop(columns="cash") <= 0.25 + 1e-10).all().all()
    assert (result["weights"]["cash"] >= 0.4 - 1e-10).all()


def test_daily_loss_lock_uses_only_prior_returns_and_resumes_after_period():
    index = pd.bdate_range("2024-01-01", periods=80)
    returns = pd.DataFrame({"asset": np.full(len(index), 0.001)}, index=index)
    start = index[40]
    returns.loc[start, "asset"] = -0.10
    result = backtest_portfolio(
        returns,
        lookback=20,
        min_observations=10,
        rebalance="daily",
        start=start,
        risk_controls={"loss_limits": LossLimitControl(
            daily_limit=-0.05, weekly_limit=-0.20, monthly_limit=-0.30
        )},
    )
    assert result["weights"]["asset"].iloc[0] == pytest.approx(1.0)
    assert result["weights"]["asset"].iloc[1] == pytest.approx(0.0)
    assert result["weights"]["asset"].iloc[2] == pytest.approx(1.0)
    assert (result["risk_events"]["action"] == "suspend").any()


def test_holding_period_exit_and_cooldown_are_applied_in_backtest():
    index = pd.bdate_range("2024-01-01", periods=90)
    returns = pd.DataFrame({"asset": np.full(len(index), 0.001)}, index=index)
    result = backtest_portfolio(
        returns,
        lookback=20,
        min_observations=10,
        rebalance="daily",
        start=index[40],
        risk_controls={"holding_period": HoldingPeriodControl(max_periods=2, cooldown_periods=1)},
    )
    weights = result["weights"]["asset"]
    assert weights.iloc[:2].eq(1.0).all()
    assert weights.iloc[2] == pytest.approx(0.0)
    assert weights.iloc[3] == pytest.approx(0.0)
    assert weights.iloc[4] == pytest.approx(1.0)
    assert (result["risk_events"]["action"] == "maximum_holding_exit").any()
    assert (result["risk_events"]["action"] == "cooldown").any()


def test_risk_controls_reject_minimum_weight_conflict_with_dynamic_reduction():
    returns = synthetic_returns()
    with pytest.raises(ValueError, match="dynamic exposure controls"):
        backtest_portfolio(
            returns,
            lookback=60,
            min_observations=30,
            start=returns.index[100],
            risk_controls={
                "position_limits": PositionLimits(min_weight=0.1),
                "drawdown": DrawdownControl(),
            },
        )


def test_concentration_control_in_backtest_uses_trailing_history():
    index = pd.bdate_range("2024-01-01", periods=30)
    returns = pd.DataFrame(
        {"a": np.full(len(index), 0.001), "b": np.full(len(index), -0.001)},
        index=index,
    )
    result = backtest_portfolio(
        returns,
        lookback=10,
        min_observations=5,
        rebalance="daily",
        start=index[10],
        risk_controls={
            "concentration": ConcentrationControl(max_hhi=0.4),
        },
    )
    assert "risk_events" in result
    assert (result["risk_events"]["control"] == "concentration").any()
    assert set(result["risk_events"]["reason"]) >= {"concentration_hhi"}


def test_portfolio_fee_is_direct_deduction_hand_calculation():
    index = pd.bdate_range("2024-01-01", periods=12)
    returns = pd.DataFrame(
        {
            "a": [0.0] * 11 + [0.01],
            "b": [0.0] * 11 + [0.02],
        },
        index=index,
    )
    result = backtest_portfolio(
        returns,
        lookback=10,
        min_observations=10,
        rebalance="daily",
        fee_rate=0.01,
        start=index[11],
    )
    first = result["daily"].iloc[0]
    assert first["portfolio_gross_return"] == pytest.approx(0.015)
    assert first["portfolio_turnover"] == pytest.approx(1.0)
    assert first["portfolio_transaction_cost"] == pytest.approx(0.01)
    assert first["portfolio_return"] == pytest.approx(0.005)
