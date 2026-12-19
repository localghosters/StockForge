import secretshield

from live.log import LOG_COLUMNS, read_previous_weights

HEADER = ",".join(LOG_COLUMNS) + "\n"


def test_reads_latest_weight_per_ticker(tmp_path=None):
    import tempfile, os
    d = tempfile.mkdtemp(); p = os.path.join(d, "log.csv")
    with open(p, "w", newline="") as f:
        f.write(HEADER)
        f.write("SPY,2026-11-24,700.0,-0.02,0.0,0.0,2026-11-25\n")
        f.write("TLT,2026-11-24,82.0,-0.004,0.60,0.12,2026-11-25\n")
        f.write("TLT,2026-11-27,81.0,-0.016,0.58,0.1173,2026-11-27\n")
    assert read_previous_weights(p) == {"SPY": 0.0, "TLT": 0.1173}


def test_reads_legacy_log_with_two_extra_columns_per_row():
    import tempfile, os
    d = tempfile.mkdtemp(); p = os.path.join(d, "log.csv")
    with open(p, "w", newline="") as f:
        f.write(HEADER)                                               # 7-column header
        f.write("TLT,2026-11-24,82.0,-0.004,0.60,0.12,2026-11-25\n")  # first run: 7 fields
        f.write("TLT,2026-11-27,81.0,-0.016,0.58,0.1173,0.12,True,2026-11-27\n")  # later run: 9 fields
    assert read_previous_weights(p) == {"TLT": 0.1173}


def test_ignores_malformed_rows():
    import tempfile, os
    d = tempfile.mkdtemp(); p = os.path.join(d, "log.csv")
    with open(p, "w", newline="") as f:
        f.write(HEADER); f.write("garbage\n"); f.write("SPY,d,1,2,3,notanumber,2026-11-25\n")
        f.write("GLD,2026-11-25,300.0,-0.19,0.0,0.0,2026-11-25\n")
    assert read_previous_weights(p) == {"GLD": 0.0}
