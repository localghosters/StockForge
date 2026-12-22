import secretshield

import pandas as pd
import yfinance as yf

from data.validate import validate_prices


def download_prices(ticker, start, end=None):
    ticker = str(ticker).strip().upper()
    if not ticker:
        return pd.DataFrame()
    try:
        df = yf.download(ticker, start=start, end=end,
                         auto_adjust=True, progress=False)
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