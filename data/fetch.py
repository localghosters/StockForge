import secretshield

import pandas as pd

from data import anomalies
from data.validate import validate_prices
from data.providers import (
    MarketDataProvider,
    YahooFinanceProvider,
    DataProviderError,
)


def download_prices(ticker, start, end=None, provider=None):
    """Download and validate daily OHLCV through a provider abstraction."""
    ticker = str(ticker).strip().upper()
    if not ticker:
        return pd.DataFrame()
    provider = provider or YahooFinanceProvider()
    if not isinstance(provider, MarketDataProvider):
        raise ValueError("provider must implement MarketDataProvider")
    try:
        response = provider.fetch_daily(ticker, start=start, end=end)
        df = response.frame
        required = {"open", "high", "low", "close", "volume"}
        if isinstance(df, pd.DataFrame) and isinstance(df.columns, pd.MultiIndex):
            df = df.set_axis(df.columns.get_level_values(0), axis=1)
        if isinstance(df, pd.DataFrame):
            df = df.rename(columns=str.lower)
        if not isinstance(df, pd.DataFrame) or not required.issubset(df.columns):
            missing = required.difference(df.columns if isinstance(df, pd.DataFrame) else ())
            raise DataProviderError(
                f"{ticker}: incomplete response; missing {', '.join(sorted(missing))}")
        # providers may or may not validate themselves; validating again is harmless
        df, issues = validate_prices(df.loc[:, ["open", "high", "low", "close", "volume"]].copy(),
                                     ticker, provider=response.provider)
        for msg in dict.fromkeys([*response.metadata.get("validation_issues", []), *issues]):
            if anomalies.first_time(ticker, msg):
                print(f"[data] {ticker}: {msg}")
    except DataProviderError as exc:
        print(f"[data] {ticker}: download failed: {exc}")
        return pd.DataFrame()
    except Exception as exc:
        print(f"[data] {ticker}: download failed: {exc}")
        return pd.DataFrame()
    return df
