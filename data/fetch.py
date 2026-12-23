import secretshield

import pandas as pd
import yfinance as yf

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
        for msg in response.metadata.get("validation_issues", []):
            print(f"[data] {ticker}: {msg}")
        required = {"open", "high", "low", "close", "volume"}
        if not isinstance(df, pd.DataFrame) or not required.issubset(df.columns):
            raise DataProviderError(
                f"{ticker}: incomplete response; missing "
                f"{', '.join(sorted(required.difference(df.columns if isinstance(df, pd.DataFrame) else set())))}"
            )
        df, issues = validate_prices(
            df.loc[:, ["open", "high", "low", "close", "volume"]].copy(),
            ticker,
        )
        for msg in issues:
            print(f"[data] {ticker}: {msg}")
    except DataProviderError as exc:
        print(f"[data] {ticker}: download failed: {exc}")
        return pd.DataFrame()
    except Exception as exc:
        print(f"[data] {ticker}: download failed: {exc}")
        return pd.DataFrame()
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close", "volume"]]
    df, issues = validate_prices(df, ticker)
    for msg in issues:
        print(f"[data] {ticker}: {msg}")
    return df