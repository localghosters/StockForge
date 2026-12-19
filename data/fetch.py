import secretshield

import pandas as pd
import yfinance as yf

from data.validate import validate_prices


def download_prices(ticker, start, end=None):
    df = yf.download(ticker, start=start, end=end,
                     auto_adjust=True, progress=False)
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