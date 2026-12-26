"""Rounding, quarantine, duplicate warnings and cache behaviour (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from backtesting.intraday import backtest_candles
from data import anomalies
from data.fetch import download_prices
from data.providers import MarketDataProvider, ProviderResponse
from data.validate import validate_prices
from database import db


@pytest.fixture(autouse=True)
def fresh_log():
    anomalies.clear()


def prices(rows=5):
    return pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 100.0},
                        index=pd.bdate_range("2024-01-02", periods=rows))


def test_rounding_noise_is_corrected_and_logged():
    data = prices()
    data.iloc[1, data.columns.get_loc("high")] = np.nextafter(10.0, 0)
    clean, _ = validate_prices(data, "X")
    assert len(clean) == 5 and clean["high"].iloc[1] == 10.0
    log = anomalies.to_frame()
    assert list(log["status"]) == ["corrected"] and log["high"].iloc[0] < 10.0
    assert len(validate_prices(data, "X", tolerance=0)[0]) == 4  # the old behaviour


def test_real_inconsistency_is_quarantined_with_original_values():
    data = prices()
    data.iloc[2, data.columns.get_loc("close")] = 11.01
    clean, _ = validate_prices(data, "X", provider="p")
    row = anomalies.to_frame().iloc[0]
    assert len(clean) == 4
    assert (row["status"], row["close"], row["provider"]) == ("quarantined", 11.01, "p")


def test_wide_range_and_extreme_move_are_separate_and_retained():
    data = prices()
    data.iloc[1, data.columns.get_loc("low")] = 5.0
    data.iloc[3] = [15, 16, 14, 15, 100]
    clean, issues = validate_prices(data, "X")
    assert len(clean) == 5
    assert {"wide_intraday_range", "extreme_close_move"} <= set(anomalies.to_frame()["category"])
    assert not any("outside the day's range" in message for message in issues)


def test_repeat_validation_is_logged_once():
    data = prices()
    data.iloc[1, data.columns.get_loc("low")] = 5.0
    for _ in range(3):
        validate_prices(data, "X")
    assert len(anomalies.to_frame()) == 1 and "2 repeat" in anomalies.summary()


class Fake(MarketDataProvider):
    name = "fake"

    def __init__(self, frame):
        self.frame = frame

    def fetch_daily(self, ticker, start, end=None):
        frame, issues = validate_prices(self.frame, ticker, provider=self.name)
        return ProviderResponse(ticker, frame, self.name, "t", str(start), end, "all",
                                {"validation_issues": issues})


def test_each_warning_is_printed_once(capsys):
    data = prices()
    data.iloc[1, data.columns.get_loc("low")] = 5.0
    for _ in range(3):
        download_prices("WARNONCE", "2024-01-01", provider=Fake(data))
    assert capsys.readouterr().out.count("intraday range") == 1


def test_cache_does_not_bring_back_rejected_or_older_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    db.create_tables()
    db.save_prices("X", prices(6))
    newer = prices(6).iloc[2:].drop(prices(6).index[3])
    db.save_prices("X", newer)
    assert list(db.load_current("X", newer).index) == list(newer.index)
    assert prices(6).index[3] not in db.load_prices("X").index


def test_candle_backtest_refuses_invalid_candles():
    data = prices(40)
    data.iloc[5, data.columns.get_loc("close")] = 20.0
    with pytest.raises(ValueError, match="failed validation"):
        backtest_candles(data, "1d", "X")
