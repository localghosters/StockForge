import secretshield

import sqlite3
import math
import pandas as pd
from config import DB_PATH


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def create_tables():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                ticker TEXT NOT NULL,
                date   TEXT NOT NULL,
                open   REAL,
                high   REAL,
                low    REAL,
                close  REAL,
                volume INTEGER,
                PRIMARY KEY (ticker, date)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scorecard_runs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                run_time        TEXT NOT NULL,
                strategy        TEXT NOT NULL,
                universe        TEXT NOT NULL,
                start_date      TEXT NOT NULL,
                stocks          INTEGER,
                fee_rate        REAL,
                sharpe          REAL,
                sharpe_low      REAL,
                trades          INTEGER,
                random_p        REAL,
                years_good      INTEGER,
                years_total     INTEGER,
                stressed_sharpe REAL,
                passed          INTEGER,
                checks_total    INTEGER
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS data_provenance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                provider TEXT NOT NULL,
                retrieval_timestamp TEXT NOT NULL,
                requested_start TEXT,
                requested_end TEXT,
                frequency TEXT,
                adjustment TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS market_prices (
                market TEXT NOT NULL,
                exchange TEXT NOT NULL,
                currency TEXT NOT NULL,
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                PRIMARY KEY (market, exchange, ticker, date)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dataset_manifests (
                dataset_id TEXT PRIMARY KEY,
                market TEXT NOT NULL,
                currency TEXT NOT NULL,
                exchange TEXT NOT NULL,
                ticker TEXT NOT NULL,
                provider TEXT NOT NULL,
                fingerprint_sha256 TEXT NOT NULL,
                data_sha256 TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_prices(ticker, df, provenance=None):
    rows = []
    for row in df.itertuples():
        volume = getattr(row, "volume", None)
        try:
            volume = int(volume) if pd.notna(volume) and math.isfinite(float(volume)) else None
        except (TypeError, ValueError, OverflowError):
            volume = None
        rows.append((ticker, row.Index.strftime("%Y-%m-%d"),
                     row.open, row.high, row.low, row.close, volume))
    with get_connection() as conn:
        if rows:
            # drop cached dates inside this range that the new download no longer has
            conn.execute("DELETE FROM prices WHERE ticker = ? AND date BETWEEN ? AND ?",
                         (ticker, min(r[1] for r in rows), max(r[1] for r in rows)))
        conn.executemany(
            "INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    if provenance is not None:
        save_data_provenance(
            ticker,
            provider=provenance.get("provider", "yahoo"),
            requested_start=provenance.get("requested_start"),
            requested_end=provenance.get("requested_end"),
            frequency=provenance.get("frequency", "daily"),
            adjustment=provenance.get("adjustment", "auto_adjusted"),
            retrieval_timestamp=provenance.get("retrieval_timestamp"),
        )


def load_prices(ticker, start=None):
    query = """
        SELECT date, open, high, low, close, volume
        FROM prices
        WHERE ticker = ?
    """
    params = [ticker]
    if start:
        query += " AND date >= ?"
        params.append(start)
    query += " ORDER BY date"
    with get_connection() as conn:
        return pd.read_sql_query(
            query, conn, params=params,
            parse_dates=["date"], index_col="date",
        )


def save_market_prices(market, exchange, currency, ticker, df):
    """Save independently identifiable daily observations for a market."""
    rows = []
    for row in df.itertuples():
        volume = getattr(row, "volume", None)
        try:
            volume = int(volume) if pd.notna(volume) and math.isfinite(float(volume)) else None
        except (TypeError, ValueError, OverflowError):
            volume = None
        rows.append((
            str(market), str(exchange).upper(), str(currency).upper(), str(ticker).upper(),
            row.Index.strftime("%Y-%m-%d"), row.open, row.high, row.low, row.close, volume,
        ))
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_prices
            (market, exchange, currency, ticker, date, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def load_market_prices(market, exchange, ticker, start=None):
    query = """
        SELECT date, open, high, low, close, volume
        FROM market_prices
        WHERE market = ? AND exchange = ? AND ticker = ?
    """
    params = [str(market), str(exchange).upper(), str(ticker).upper()]
    if start:
        query += " AND date >= ?"
        params.append(str(start))
    query += " ORDER BY date"
    with get_connection() as conn:
        return pd.read_sql_query(
            query, conn, params=params,
            parse_dates=["date"], index_col="date",
        )


def save_dataset_manifest(manifest):
    import json
    from datetime import datetime, timezone
    payload = manifest.to_dict()
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT manifest_json FROM dataset_manifests WHERE dataset_id = ?",
            (payload["dataset_id"],),
        ).fetchone()
        canonical = json.dumps(payload, sort_keys=True)
        if existing is not None:
            if existing[0] != canonical:
                raise ValueError(
                    f"dataset_id {payload['dataset_id']!r} already exists with a different manifest"
                )
            return
        conn.execute(
            """
            INSERT INTO dataset_manifests
            (dataset_id, market, currency, exchange, ticker, provider,
             fingerprint_sha256, data_sha256, manifest_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["dataset_id"], payload["market"], payload["currency"],
                payload["exchange"], payload["ticker"], payload["provider"],
                payload["fingerprint_sha256"], payload["data_sha256"],
                canonical,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def load_dataset_manifest(dataset_id):
    import json
    with get_connection() as conn:
        row = conn.execute(
            "SELECT manifest_json FROM dataset_manifests WHERE dataset_id = ?",
            (str(dataset_id),),
        ).fetchone()
    return json.loads(row[0]) if row else None


def save_scorecard_run(result):
    v = result["values"]
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO scorecard_runs
               (run_time, strategy, universe, start_date, stocks, fee_rate, sharpe,
                sharpe_low, trades, random_p, years_good, years_total,
                stressed_sharpe, passed, checks_total)
               VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (result["strategy"], result["universe"], str(result["start"]),
             result["stocks"], result["fee"], v["sharpe"], v["sharpe_low"],
             v["trades"], v["random_p"], v["years_good"], v["years_total"],
             v["stressed_sharpe"], result["passed"], result["total"]),
        )


def load_scorecard_runs(limit=50):
    query = """
        SELECT run_time, strategy, universe, start_date, stocks, sharpe,
               sharpe_low, trades, random_p, passed, checks_total
        FROM scorecard_runs
        ORDER BY id DESC
        LIMIT ?
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=[limit])


def save_data_provenance(ticker, provider="yahoo", requested_start=None,
                         requested_end=None, frequency="daily", adjustment="auto_adjusted",
                         retrieval_timestamp=None):
    """Persist cache provenance without duplicating price observations."""
    retrieval_timestamp = retrieval_timestamp or pd.Timestamp.now(tz="UTC").isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO data_provenance
            (ticker, provider, retrieval_timestamp, requested_start,
             requested_end, frequency, adjustment)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(ticker).strip().upper(),
                str(provider),
                str(retrieval_timestamp),
                None if requested_start is None else str(requested_start),
                None if requested_end is None else str(requested_end),
                str(frequency),
                str(adjustment),
            ),
        )


def load_data_provenance(ticker=None, limit=50):
    query = """
        SELECT ticker, provider, retrieval_timestamp, requested_start,
               requested_end, frequency, adjustment
        FROM data_provenance
    """
    params = []
    if ticker:
        query += " WHERE ticker = ?"
        params.append(str(ticker).strip().upper())
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)

def load_current(ticker, downloaded):
    """Cached rows for exactly the dates of a validated download.

    Older cached rows may use a different adjustment basis or have since been
    rejected, so they must not be mixed back in.
    """
    frame = load_prices(ticker)
    return frame[frame.index.isin(downloaded.index.normalize())]
