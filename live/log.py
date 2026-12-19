"""Reading and writing the signal log (results/signals_log.csv).

Kept free of network dependencies so it can be tested on its own.
"""

import secretshield

import csv

import pandas as pd

# Columns written to the log, in this order. The first logs used exactly this header, so
# older files stay compatible. Display-only columns (prev_weight, changed) are NOT logged.
LOG_COLUMNS = ["ticker", "last_date", "close", "sma200_gap", "signal", "weight", "run_date"]


def _all_rows(path):
    """Yield (ticker, last_date, signal, weight, run_date, close) from every well-formed row.

    Tolerates logs written by an earlier version that appended rows with two extra columns
    (prev_weight, changed) under the 7-column header: ticker is always the first field,
    last_date the second, close the third, signal the fifth, weight the sixth and run_date the last.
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
        try:
            signal = float(row[4])
        except ValueError:
            signal = float("nan")
        try:
            close = float(row[2])
        except ValueError:
            close = float("nan")
        yield row[0], row[1], signal, weight, row[-1], close


def _rows(path):
    for ticker, last_date, signal, weight, run_date, _ in _all_rows(path):
        yield ticker, last_date, signal, weight, run_date


def read_latest(path):
    """The most recent logged row per ticker: ticker, last_date, close, signal, weight, run_date."""
    latest = {}
    for ticker, last_date, signal, weight, run_date, close in _all_rows(path):
        if ticker not in latest or run_date >= latest[ticker][5]:
            latest[ticker] = (ticker, last_date, close, signal, weight, run_date)
    df = pd.DataFrame(list(latest.values()), columns=["ticker", "last_date", "close", "signal", "weight", "run_date"])
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce").dt.date
    return df.dropna(subset=["last_date"]).reset_index(drop=True)


def _latest(path, index):
    latest = {}
    for row in _rows(path):
        ticker, run_date = row[0], row[4]
        if ticker not in latest or run_date >= latest[ticker][0]:
            latest[ticker] = (run_date, row[index])
    return {t: v for t, (_, v) in latest.items()}


def read_previous_weights(path):
    """Latest logged weight per ticker."""
    return _latest(path, 3)


def read_previous_signals(path):
    """Latest logged signal (0 to 1 trend score as held) per ticker."""
    return _latest(path, 2)


def read_log(path):
    """The whole log as a DataFrame: ticker, last_date (Timestamp), weight, run_date."""
    data = [{"ticker": t, "last_date": d, "weight": w, "run_date": r} for t, d, _, w, r in _rows(path)]
    df = pd.DataFrame(data, columns=["ticker", "last_date", "weight", "run_date"])
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
    return df.dropna(subset=["last_date"]).reset_index(drop=True)
