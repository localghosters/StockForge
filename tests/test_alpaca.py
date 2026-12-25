"""Mock-only tests: no network and no real credentials."""

import json

import pandas as pd
import pytest

from data.alpaca import AlpacaProvider
from data.providers import DataProviderError, ProviderRateLimitError
from data.timeframes import is_early_close, resample_session

NOW = "2030-01-01T00:00:00Z"


def bars(day, count=26):
    index = pd.date_range(f"{day} 09:30", periods=count, freq="15min", tz="America/New_York")
    return pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1.0},
                        index=index.tz_convert("UTC"))


@pytest.mark.parametrize("timeframe,rows", [("15m", 26), ("1h", 7), ("4h", 2)])
def test_session_candles(timeframe, rows):
    frame, dropped = resample_session(bars("2024-06-03"), timeframe, now=NOW)
    assert (len(frame), dropped, frame["volume"].sum()) == (rows, 0, 26)


@pytest.mark.parametrize("day,hour", [("2024-03-08", 14), ("2024-03-11", 13)])
def test_daylight_saving_moves_utc_open(day, hour):
    assert resample_session(bars(day), "4h", now=NOW)[0].index[0].hour == hour


def test_early_close():
    assert is_early_close(pd.Timestamp("2024-11-29").date())
    frame, dropped = resample_session(bars("2024-11-29", 14), "4h", now=NOW)
    assert (len(frame), dropped) == (1, 0)


def test_missing_and_unfinished_candles_are_dropped():
    data = bars("2024-06-03")
    assert resample_session(data.drop(data.index[1]), "4h", now=NOW)[1] == 1
    frame, dropped = resample_session(data, "4h", now="2024-06-03T18:00:00Z")
    assert (len(frame), dropped) == (1, 1)


def bar(t, high=2):
    return {"t": t, "o": 1, "h": high, "l": 1, "c": 2, "v": 5}


def provider(*responses, **kwargs):
    queue, urls = list(responses), []

    def transport(url, headers):
        urls.append(url)
        status, body = queue.pop(0)
        return status, {"Retry-After": "0"}, json.dumps(body).encode()

    return AlpacaProvider("k", "s", transport=transport, sleep=lambda _: None, **kwargs), urls


def test_pagination_rate_limit_and_provenance():
    client, urls = provider(
        (429, {}),
        (200, {"bars": [bar("2024-06-03T04:00:00Z")], "next_page_token": "a"}),
        (200, {"bars": [bar("2024-06-04T04:00:00Z")]}), feed="sip")
    response = client.fetch_bars("spy", "1d", "2024-06-01", now=NOW)
    assert len(response.frame) == 2 and response.metadata["feed"] == "sip"
    assert "page_token=a" in urls[-1] and "adjustment=all" in urls[-1]


def test_errors(monkeypatch):
    with pytest.raises(ProviderRateLimitError):
        provider((429, {}), retries=0)[0].fetch_daily("SPY", "2024-01-01")
    with pytest.raises(DataProviderError, match="refused"):
        provider((403, {}))[0].fetch_daily("SPY", "2024-01-01")
    with pytest.raises(DataProviderError, match="invalid"):
        provider((200, {"bars": [bar("2024-06-03T04:00:00Z", high=0)]}))[0].fetch_daily(
            "SPY", "2024-01-01")
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    with pytest.raises(DataProviderError, match="needs"):
        AlpacaProvider()


def test_dashboard_section_has_guides_and_reports_missing_keys(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from visualisation.help_text import HELP

    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    app = AppTest.from_string(
        "from visualisation.alpaca_section import render_alpaca\nrender_alpaca()").run()
    app.button[0].click().run()
    assert not app.exception and "APCA_API_KEY_ID" in app.error[0].value
    for topic in ("section", "symbol", "start", "timeframe", "feed", "load"):
        assert f"alpaca_{topic}" in HELP
