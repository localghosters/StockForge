"""Reading and writing the signal log (results/signals_log.csv).

Kept free of network dependencies so it can be tested on its own.
"""
import csv

# Columns written to the log, in this order. The first logs used exactly this header, so
# older files stay compatible. Display-only columns (prev_weight, changed) are NOT logged.
LOG_COLUMNS = ["ticker", "last_date", "close", "sma200_gap", "signal", "weight", "run_date"]


def read_previous_weights(path):
    """Latest logged weight per ticker.

    Tolerates logs written by an earlier version that appended rows with two extra columns
    (prev_weight, changed) under the 7-column header: ticker is always the first field,
    weight the sixth and run_date the last.
    """
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    latest = {}
    for row in rows[1:]:
        if len(row) < len(LOG_COLUMNS):
            continue
        try:
            weight = float(row[5])
        except ValueError:
            continue
        ticker, run_date = row[0], row[-1]
        if ticker not in latest or run_date >= latest[ticker][0]:
            latest[ticker] = (run_date, weight)
    return {t: w for t, (_, w) in latest.items()}
