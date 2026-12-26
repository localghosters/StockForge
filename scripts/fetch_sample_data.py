"""Download daily SPY/QQQ/EEM sample history from QuantConnect's Lean repository (ends 2021-03).

Raw prices are adjusted with Lean's factor files (splits and dividends). The data is not
redistributed with StockForge; check the terms of the source before reusing it.

    python scripts/fetch_sample_data.py sample_data
"""

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

BASE = "https://raw.githubusercontent.com/QuantConnect/Lean/master/Data/equity/usa"
TICKERS = ("SPY", "QQQ", "EEM")


def adjust(raw: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Apply Lean factors: each factor row covers bars up to and including its date."""
    merged = pd.merge_asof(raw, factors.sort_values("date"), on="date", direction="forward")
    scale = merged["price_factor"] * merged["split_factor"] / 10000.0
    out = merged[["date"]].copy()
    for column in ("open", "high", "low", "close"):
        out[column] = merged[column] * scale
    out["volume"] = merged["volume"] / merged["split_factor"]
    return out


def main(folder):
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        name = ticker.lower()
        with urlopen(f"{BASE}/daily/{name}.zip", timeout=30) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        raw = pd.read_csv(archive.open(archive.namelist()[0]), header=None,
                          names=["date", "open", "high", "low", "close", "volume"])
        raw["date"] = pd.to_datetime(raw["date"].str[:8], format="%Y%m%d")
        with urlopen(f"{BASE}/factor_files/{name}.csv", timeout=30) as response:
            factors = pd.read_csv(response, header=None,
                                  names=["date", "price_factor", "split_factor", "reference"])
        factors["date"] = pd.to_datetime(factors["date"].astype(str), format="%Y%m%d")
        adjust(raw, factors.drop(columns="reference")).to_csv(target / f"{ticker}.csv", index=False)
        print(f"{ticker}: {len(raw)} rows to {raw['date'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_data")
