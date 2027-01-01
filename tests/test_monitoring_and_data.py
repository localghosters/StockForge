import numpy as np
import pandas as pd
import pytest

from data.validate import data_quality_report
from database.db import (
    create_tables,
    load_data_provenance,
    save_data_provenance,
)
from portfolio.monitoring import (
    RiskAlertThresholds,
    generate_risk_alerts,
    monitoring_history,
    monitoring_metrics,
    monitoring_turnover,
)
from portfolio.risk import risk_contributions


def test_monitoring_metrics_hand_calculation_and_alerts():
    equity = pd.Series([100, 90, 99])
    returns = pd.Series([0.0, -0.10, 0.10])
    weights = pd.Series({"a": 0.8, "b": 0.2})
    metrics = monitoring_metrics(
        equity,
        returns,
        weights=weights,
        cash_weight=0.0,
        periods_per_year=1,
    )
    assert metrics["cumulative_return"] == pytest.approx(-0.01)
    assert metrics["drawdown"] == pytest.approx(-0.01)
    assert metrics["concentration_hhi"] == pytest.approx(0.68)
    assert metrics["gross_exposure"] == pytest.approx(1.0)
    alerts = generate_risk_alerts(
        metrics,
        RiskAlertThresholds(drawdown=-0.05, concentration_hhi=0.65,
                            minimum_cash=0.05, volatility=0.01),
        stale=True,
    )
    descriptions = {alert["description"] for alert in alerts}
    assert "drawdown threshold exceeded" in descriptions
    assert "concentration threshold exceeded" in descriptions
    assert "cash reserve below configured minimum" in descriptions
    assert "data is stale or unavailable" in descriptions


@pytest.mark.parametrize(
    ("returns", "mar", "expected"),
    [
        ([0.01, 0.02, 0.03], 0.0, 0.0),
        ([-0.01, -0.02, -0.03], 0.0,
         ((-0.01 - 0.02 - 0.03) / 3)
         / np.sqrt((0.01**2 + 0.02**2 + 0.03**2) / 3) * np.sqrt(4)),
        ([0.10, -0.10, 0.05, -0.05], 0.02,
         ((0.10 - 0.10 + 0.05 - 0.05) / 4 - 0.02)
         / np.sqrt((0.0**2 + 0.12**2 + 0.0**2 + 0.07**2) / 4) * np.sqrt(4)),
        ([0.0, 0.0, 0.0], 0.0, 0.0),
        ([0.01], 0.0, 0.0),
    ],
)
def test_sortino_uses_full_series_downside_deviation(returns, mar, expected):
    equity = pd.Series(np.cumprod([1 + value for value in returns]))
    metrics = monitoring_metrics(
        equity,
        pd.Series(returns),
        periods_per_year=4,
        minimum_acceptable_return=mar,
    )
    assert metrics["sortino"] == pytest.approx(expected)


def test_sortino_rejects_nonfinite_mar():
    with pytest.raises(ValueError, match="minimum_acceptable_return"):
        monitoring_metrics([100, 101], [0.01], minimum_acceptable_return=np.inf)


def test_monitoring_history_keeps_every_date_and_only_logs_alert_transitions():
    index = pd.bdate_range("2024-01-01", periods=4)
    history, alerts = monitoring_history(
        pd.Series([100.0, 90.0, 99.0, 98.0], index=index),
        pd.Series([0.0, -0.10, 0.10, -0.01], index=index),
        exposure=pd.Series([0.0, 1.0, 1.0, 0.5], index=index),
        thresholds=RiskAlertThresholds(drawdown=-0.05, volatility=0.01),
        asset="ETF",
        periods_per_year=1,
    )
    assert history.index.equals(index)
    assert len(history) == 4
    assert history.loc[index[1], "max_drawdown"] == pytest.approx(-0.10)
    assert history.loc[index[3], "cash_weight"] == pytest.approx(0.5)
    drawdown_events = [
        alert for alert in alerts
        if alert["description"] == "drawdown threshold exceeded"
    ]
    assert len(drawdown_events) == 1
    assert drawdown_events[0]["timestamp"] == str(index[1])


def test_monitoring_history_matches_full_period_metric_calculation():
    index = pd.bdate_range("2024-01-01", periods=5)
    equity = pd.Series([100.0, 102.0, 99.0, 101.0, 100.0], index=index)
    returns = pd.Series([0.0, 0.02, -0.03, 0.02, -0.01], index=index)
    history, _ = monitoring_history(equity, returns, periods_per_year=252)
    final = monitoring_metrics(equity, returns)
    for metric in ("portfolio_value", "cumulative_return", "drawdown", "max_drawdown",
                   "annualized_volatility", "sharpe", "sortino"):
        assert history.iloc[-1][metric] == pytest.approx(final[metric])


def test_monitoring_history_reports_zero_sortino_without_downside():
    history, _ = monitoring_history([100.0, 101.0, 102.0], [0.01, 0.01, 0.01])
    assert history["sortino"].eq(0.0).all()


def test_turnover_and_risk_contribution_are_independently_checkable():
    weights = pd.DataFrame(
        {"a": [0.5, 0.7, 0.4], "b": [0.5, 0.3, 0.6]},
        index=pd.date_range("2024-01-01", periods=3),
    )
    turnover = monitoring_turnover(weights)
    assert turnover.iloc[0] == pytest.approx(0.0)
    assert turnover.iloc[1] == pytest.approx(0.4)
    assert turnover.iloc[2] == pytest.approx(0.6)

    returns = pd.DataFrame({
        "a": [0.01, 0.02, -0.01, 0.03],
        "b": [0.01, -0.01, 0.02, 0.02],
    })
    contributions = risk_contributions(returns, {"a": 0.5, "b": 0.5})
    assert abs(contributions["risk_contribution_pct"].sum() - 1) < 1e-12


def test_data_quality_report_detects_missing_duplicate_invalid_and_stale(tmp_path):
    index = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03"])
    data = pd.DataFrame({
        "open": [100, 101, 100],
        "high": [105, 102, 99],
        "low": [95, 100, 98],
        "close": [101, 101, -1],
        "volume": [1000, None, 1000],
    }, index=index)
    report = data_quality_report(
        data,
        ticker="AAA",
        asof="2020-01-01",
        provider="test",
        requested_start="2024-01-01",
        requested_end="2024-01-31",
        adjusted="adjusted",
    )
    assert report["duplicate_rows"] == 1
    assert report["missing_volume"] == 1
    assert report["negative_or_nonfinite_values"] >= 1
    assert report["stale"]
    assert report["provider"] == "test"
    assert report["adjustment"] == "adjusted"


def test_cache_provenance_persists(tmp_path, monkeypatch):
    from config import DB_PATH
    import database.db as db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "stockforge.db")
    db.create_tables()
    db.save_data_provenance(
        "AAA",
        provider="test-provider",
        requested_start="2024-01-01",
        requested_end="2024-12-31",
        frequency="daily",
        adjustment="unadjusted",
        retrieval_timestamp="2024-12-31T12:00:00Z",
    )
    frame = db.load_data_provenance("AAA")
    assert len(frame) == 1
    assert frame.iloc[0]["provider"] == "test-provider"
