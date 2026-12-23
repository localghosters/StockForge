import hashlib

import pandas as pd
import pytest

from data.markets import (
    MARKET_PROFILES,
    canonical_security_id,
    exchange_from_symbol,
    infer_market,
)
from data.trading_calendar import TradingCalendar, detect_missing_sessions
from data.providers import (
    MarketDataProvider,
    ProviderMissingDataError,
    ProviderResponse,
)
from data.corporate_actions import (
    CorporateAction,
    CorporateActionType,
    apply_corporate_actions,
)
from data.dataset import (
    create_dataset_manifest,
    load_dataset,
    write_dataset,
    fingerprint_dataset,
)
from data.universe import PointInTimeUniverse
from data.evaluation import evaluation_profile
from data.validate import validate_prices


FIXTURES = pd.Timestamp("2024-01-01")


def test_market_profiles_keep_india_and_us_separate():
    india = infer_market("RELIANCE.NS")
    us = infer_market("AAPL")
    assert india.currency == "INR"
    assert us.currency == "USD"
    assert india.market != us.market
    assert exchange_from_symbol("RELIANCE.NS") == "NSE"
    assert exchange_from_symbol("RELIANCE.BO") == "BSE"
    assert exchange_from_symbol("AAPL") in {"NYSE/NASDAQ", "NASDAQ"}
    assert canonical_security_id("RELIANCE.NS", "NSE").startswith("NSE:")


def test_trading_calendar_holidays_and_missing_sessions():
    calendar = TradingCalendar("India", ("2024-01-02",))
    assert calendar.is_trading_day("2024-01-01")
    assert not calendar.is_trading_day("2024-01-02")
    assert not calendar.is_trading_day("2024-01-06")
    frame = pd.DataFrame(
        {"close": [100.0, 102.0, 104.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
    )
    missing = detect_missing_sessions(frame, "India", ("2024-01-02",))
    assert missing == (pd.Timestamp("2024-01-04"),)


def test_ingestion_rejects_incomplete_and_duplicate_offline_provider():
    class FixtureProvider(MarketDataProvider):
        name = "fixture"

        def fetch_daily(self, ticker, start, end=None):
            frame = pd.read_csv(
                "tests/fixtures/us_prices.csv",
                index_col="date",
                parse_dates=True,
            )
            frame = pd.concat([frame, frame.iloc[[0]]])
            frame, _ = validate_prices(frame)
            return ProviderResponse(
                ticker=ticker,
                frame=frame,
                provider=self.name,
                retrieved_at="2024-01-05T00:00:00Z",
                requested_start=start,
                requested_end=end,
                adjustment="fixture",
                metadata={"revision": 1},
            )

    response = FixtureProvider().fetch_daily("AAA", "2024-01-01")
    assert response.frame.index.is_unique
    assert len(response.frame) == 3

    class IncompleteProvider(MarketDataProvider):
        name = "fixture"

        def fetch_daily(self, ticker, start, end=None):
            raise ProviderMissingDataError("missing close")

    with pytest.raises(ProviderMissingDataError, match="missing close"):
        IncompleteProvider().fetch_daily("AAA", "2024-01-01")


def test_corporate_actions_split_adjustment_and_dividend_record():
    frame = pd.DataFrame({
        "open": [100.0, 50.0],
        "high": [105.0, 55.0],
        "low": [95.0, 45.0],
        "close": [100.0, 50.0],
        "volume": [1000, 2000],
    }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    actions = (
        CorporateAction("AAA", CorporateActionType.STOCK_SPLIT, "2024-01-02",
                        2.0, "USD", "offline fixture"),
        CorporateAction("AAA", CorporateActionType.DIVIDEND, "2024-01-02",
                        1.25, "USD", "offline fixture"),
    )
    adjusted = apply_corporate_actions(frame, actions)
    assert adjusted.loc["2024-01-01", "close"] == 50.0
    assert adjusted.loc["2024-01-01", "volume"] == 2000
    assert adjusted.loc["2024-01-02", "close"] == 50.0


def test_dataset_manifest_fingerprint_and_reproducible_loading(tmp_path):
    india = pd.read_csv(
        "tests/fixtures/india_prices.csv",
        index_col="date",
        parse_dates=True,
    )
    us = pd.read_csv(
        "tests/fixtures/us_prices.csv",
        index_col="date",
        parse_dates=True,
    )
    india_id = fingerprint_dataset(india)
    us_id = fingerprint_dataset(us)
    assert india_id != us_id
    assert len(india_id) == 64
    assert india_id == hashlib.sha256(
        india.sort_index().to_csv(index=True, lineterminator="\n").encode("utf-8")
    ).hexdigest()

    data_path = tmp_path / "india.csv"
    india.to_csv(data_path, index=True, lineterminator="\n", date_format="%Y-%m-%d")
    manifest = create_dataset_manifest(
        data_file=tmp_path / "india.csv",
        dataset_id="india-fixture-v1",
        market="India",
        currency="INR",
        ticker="RELIANCE.NS",
        exchange="NSE",
        provider="fixture",
        frame=india,
        retrieved_at="2024-01-04T00:00:00Z",
        validation={"missing_sessions": 0},
        provenance={"source": "deterministic offline fixture"},
    )
    data_path, manifest_path = write_dataset(tmp_path, manifest, india)
    loaded, loaded_manifest = load_dataset(tmp_path, manifest_path.name)
    pd.testing.assert_frame_equal(loaded, india)
    assert loaded_manifest.fingerprint_sha256 == india_id

    tampered = data_path.read_text(encoding="utf-8").replace("101.0", "999.0")
    data_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dataset(tmp_path, manifest_path.name)


def test_historical_constituent_records_are_point_in_time(tmp_path):
    india = PointInTimeUniverse.from_json("tests/fixtures/nifty50_sample.json")
    us = PointInTimeUniverse.from_json("tests/fixtures/sp500_sample.json")
    assert india.tickers_at("2024-03-01") == ("ALPHA.NS", "BETA.BO")
    assert india.tickers_at("2024-07-01") == ("BETA.BO",)
    assert us.tickers_at("2024-03-01") == ("AAA",)
    assert us.tickers_at("2024-09-01") == ("BBB",)
    assert india.name == "NIFTY 50"
    assert "not market constituent data" in india.source


def test_evaluation_profiles_isolate_currency_and_benchmarks():
    india = evaluation_profile("India")
    us = evaluation_profile("US")
    assert india.currency == "INR"
    assert us.currency == "USD"
    assert india.fill == "next_open"
    assert us.benchmark == "^GSPC"
    assert india.benchmark == "^NSEI"
