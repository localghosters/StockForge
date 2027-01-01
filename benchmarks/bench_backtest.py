"""Reproducible A/B micro-benchmarks for StockForge backtest hot paths.

The same file is run from a baseline checkout and an optimised checkout:

    PYTHONPATH=. python benchmarks/bench_backtest.py --mode bench --json out.json
    PYTHONPATH=. python benchmarks/bench_backtest.py --mode verify

Data is synthetic (no network, no database).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time

import numpy as np
import pandas as pd

from backtesting.engine import run_backtest
from portfolio.stops import ProfitActivatedStopConfig, apply_profit_activated_stop


def make_data(n: int, dataset: str = "hold", seed: int = 20260101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2012-01-02", periods=n)
    if dataset == "hold":
        # Calm uptrend, fully invested: the stop trailing-distance helper runs
        # on every bar and no stop exit interrupts the path (stress case).
        close = 100.0 * np.exp(np.cumsum(0.0015 + rng.normal(0.0, 0.0015, n)))
    else:
        # More volatile random walk with a 200-day SMA long-only signal.
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    open_ = close * (1 + rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0, 0.006, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0, 0.006, n))
    df = pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n),
    }, index=index)
    if dataset == "hold":
        signal = pd.Series(1.0, index=index)
    else:
        signal = (df["close"] > df["close"].rolling(200, min_periods=1).mean()).astype(float)
        signal.iloc[:200] = 1.0
    df["signal"] = signal
    return df


def _hash_payload(target) -> str:
    h = hashlib.sha256()
    if isinstance(target, tuple):  # apply_profit_activated_stop -> (state, events)
        state, events = target
        h.update(repr(state).encode())
        h.update(events.to_csv().encode())
        return h.hexdigest()
    df = target
    h.update("\x1f".join(map(str, df.columns)).encode())
    for col in df.columns:
        values = df[col].tolist()
        if values and not np.isscalar(values[0]):
            values = [repr(v) for v in values]
        h.update(repr(values).encode())
    h.update(repr(sorted((df.attrs or {}).items(), key=lambda kv: kv[0])).encode())
    return h.hexdigest()


STOP_FIXED = ProfitActivatedStopConfig(trail_method="fixed")
STOP_ATR = ProfitActivatedStopConfig(trail_method="atr")
STOP_VOL = ProfitActivatedStopConfig(trail_method="rolling_volatility")
STOP_OHLC = ProfitActivatedStopConfig(trail_method="atr", execution="ohlc")


def cases(df: pd.DataFrame):
    yield "backtest_no_stop_next_open_fee", lambda: run_backtest(
        df, 10000.0, 0.0005, fill="next_open")
    yield "backtest_no_stop_close_fee", lambda: run_backtest(
        df, 10000.0, 0.0005, fill="close")
    yield "backtest_no_stop_next_open_zero_fee", lambda: run_backtest(
        df, 10000.0, 0.0, fill="next_open")
    yield "backtest_stop_fixed_close", lambda: run_backtest(
        df, 10000.0, 0.0005, fill="close", profit_stop=STOP_FIXED)
    yield "backtest_stop_atr_close", lambda: run_backtest(
        df, 10000.0, 0.0005, fill="close", profit_stop=STOP_ATR)
    yield "backtest_stop_vol_close", lambda: run_backtest(
        df, 10000.0, 0.0005, fill="close", profit_stop=STOP_VOL)
    yield "apply_stop_atr", lambda: apply_profit_activated_stop(
        df, float(df["close"].iloc[0]), df.index[0], STOP_ATR)
    yield "apply_stop_vol", lambda: apply_profit_activated_stop(
        df, float(df["close"].iloc[0]), df.index[0], STOP_VOL)
    yield "apply_stop_ohlc_atr", lambda: apply_profit_activated_stop(
        df, float(df["close"].iloc[0]), df.index[0], STOP_OHLC)


def run_bench(n: int, repeats: int, dataset: str) -> dict:
    df = make_data(n, dataset)
    results = {}
    for name, fn in cases(df):
        fn()  # warm-up
        times = []
        for _ in range(repeats):
            gc.collect()
            gc.disable()
            started = time.perf_counter()
            fn()
            times.append(time.perf_counter() - started)
            gc.enable()
        results[name] = {
            "median_s": round(statistics.median(times), 4),
            "min_s": round(min(times), 4),
            "all_s": [round(t, 4) for t in times],
        }
        print(f"{name:38s} median={results[name]['median_s']:.4f}s "
              f"min={results[name]['min_s']:.4f}s", flush=True)
    return {
        "n_rows": n, "repeats": repeats, "dataset": dataset,
        "python": platform.python_version(), "pandas": pd.__version__,
        "numpy": np.__version__, "machine": platform.machine(),
        "cases": results,
    }


def run_verify(n: int) -> dict:
    digests = {}
    for dataset in ("hold", "swing"):
        df = make_data(n, dataset)
        for name, fn in cases(df):
            digests[f"{dataset}/{name}"] = _hash_payload(fn())[:32]
    for key, value in sorted(digests.items()):
        print(f"{key:48s} {value}")
    unique = len(set(digests.values()))
    print(f"{len(digests)} case digests, {unique} unique")
    return {"n_rows": n, "digests": digests}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "verify"], default="bench")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--dataset", choices=["hold", "swing"], default="hold")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    payload = (run_bench(args.rows, args.repeats, args.dataset)
               if args.mode == "bench" else run_verify(args.rows))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
