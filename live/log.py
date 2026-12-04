"""Reading and writing the signal log (results/signals_log.csv).

Kept free of network dependencies so it can be tested on its own.
"""
import csv

import pandas as pd

# Columns written to the log, in this order. The first logs used exactly this header, so
# older files stay compatible. Display-only columns (prev_weight, changed) are NOT logged.
LOG_COLUMNS = ["ticker", "last_date", "close", "sma200_gap", "signal", "weight", "run_date"]


def _rows(path):
    """Yield (ticker, last_date, weight, run_date) from every well-formed row.

    Tolerates logs written by an earlier version that appended rows with two extra columns
    (prev_weight, changed) under the 7-column header: ticker is always the first field,
    last_date the second, weight the sixth and run_date the last.
    """
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        if len(row) < len(LOG_COLUMNS):
            continue
        try:
            weight = float(row[5])
        except ValueError:
            continue
        yield row[0], row[1], weight, row[-1]


def read_previous_weights(path):
    """Latest logged weight per ticker."""
    latest = {}
    for ticker, _, weight, run_date in _rows(path):
        if ticker not in latest or run_date >= latest[ticker][0]:
            latest[ticker] = (run_date, weight)
    return {t: w for t, (_, w) in latest.items()}


def read_log(path):
    """The whole log as a DataFrame: ticker, last_date (Timestamp), weight, run_date."""
    data = [{"ticker": t, "last_date": d, "weight": w, "run_date": r} for t, d, w, r in _rows(path)]
    df = pd.DataFrame(data, columns=["ticker", "last_date", "weight", "run_date"])
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
    return df.dropna(subset=["last_date"]).reset_index(drop=True)
