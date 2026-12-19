import secretshield

import numpy as np
import pandas as pd
import pytest

import config
from backtesting.pipeline import run_pipeline
from strategies import sma_crossover
from strategies.indicators import adx, atr, macd, rsi, true_range
from strategies.registry import STRATEGIES
from strategies.sma_crossover import generate_signals, signal

RAW = {"adx_min": None, "min_gap_atr": 0, "use_rsi": False,
       "use_macd": False, "use_volume": False}


def _frame(close, seed=1):
    rng = np.random.default_rng(seed)
    close = np.asarray(close, dtype=float)
    spread = close * rng.uniform(0.002, 0.008, len(close))
    return pd.DataFrame({
        "open": close, "high": close + spread, "low": close - spread,
        "close": close, "volume": rng.integers(1000, 5000, len(close)).astype(float),
    }, index=pd.bdate_range("2020-01-01", periods=len(close)))


def _trend(n=800, seed=1, drift=0.0012):
    rng = np.random.default_rng(seed)
    return _frame(100 * np.exp(np.cumsum(rng.normal(drift, 0.008, n))), seed)


def _chop(n=800, seed=1):
    # Mean-reverting AR(1) around 100: no trend, the raw crossover's whipsaw zone.
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.92 * x[i - 1] + rng.normal(0, 1.2)
    return _frame(100 + x, seed)


def _flips(s):
    return int((s.diff().fillna(0) != 0).sum())


def _old_raw(prices, allow_short=False):
    ss = prices["close"].rolling(20).mean()
    sl = prices["close"].rolling(50).mean()
    out = pd.Series(np.where(ss > sl, 1, -1 if allow_short else 0), index=prices.index, dtype=float)
    out[sl.isna()] = 0
    return out


# --- indicators ----------------------------------------------------------

def test_atr_is_the_wilder_ewma_of_true_range_and_positive():
    df = _trend()
    expected = true_range(df).ewm(alpha=1 / 14, adjust=False).mean()
    assert atr(df).equals(expected)
    assert (atr(df).iloc[50:] > 0).all()


def test_macd_lines_have_the_input_length_and_track_direction():
    close = _trend()["close"]
    line, sig = macd(close)
    assert len(line) == len(close) and len(sig) == len(close)
    assert sig.equals(line.ewm(span=9, adjust=False).mean())
    up = pd.Series(np.linspace(100, 200, 200))
    assert macd(up)[0].iloc[-50:].mean() > 0    # uptrend: fast average above slow
    assert macd(up.iloc[::-1].reset_index(drop=True))[0].iloc[-50:].mean() < 0


# --- raw behaviour is unchanged ------------------------------------------

def test_raw_signal_matches_the_original_formula_long_only():
    df = _trend()
    assert signal(df, **RAW).equals(_old_raw(df))
    out = generate_signals(df, 20, 50)
    assert out["signal"].equals(_old_raw(df))
    assert list(out.columns)[:2] == list(df.columns)[:2] or "sma_short" in out.columns


def test_raw_signal_matches_the_original_formula_with_shorts():
    df = _trend(seed=3, drift=-0.0012)
    assert signal(df, allow_short=True, **RAW).equals(_old_raw(df, allow_short=True))
    assert generate_signals(df, 20, 50, allow_short=True)["signal"].equals(
        _old_raw(df, allow_short=True))


def test_warmup_is_flat_not_short():
    df = _trend()
    for allow_short in (False, True):
        assert (signal(df, allow_short=allow_short, **RAW).iloc[:49] == 0).all()


# --- the filters ----------------------------------------------------------

def test_filtered_crossover_whipsaws_far_less_in_chop():
    df = _chop()
    raw, filt = signal(df, **RAW), signal(df)
    assert _flips(filt) < _flips(raw) / 2
    assert filt.mean() < raw.mean()


def test_filtered_crossover_still_enters_in_a_trend_but_not_earlier_than_raw():
    df = _trend()
    raw, filt = signal(df, **RAW), signal(df)
    assert filt.max() == 1 and filt.mean() > 0.2
    assert int(np.argmax(filt.to_numpy() > 0)) >= int(np.argmax(raw.to_numpy() > 0))


@pytest.mark.parametrize("kwargs", [
    {"adx_min": 1e9}, {"min_gap_atr": 1e9}, {"volume_mult": 1e9},
])
def test_an_impossible_filter_blocks_every_entry(kwargs):
    assert (signal(_trend(), **kwargs) == 0).all()


def test_every_long_entry_bar_satisfies_each_enabled_filter():
    df = _trend()
    filt = signal(df)
    ss = df["close"].rolling(20).mean()
    sl = df["close"].rolling(50).mean()
    line, sig = macd(df["close"])
    entries = [i for i in range(1, len(filt)) if filt.iloc[i] == 1 and filt.iloc[i - 1] == 0]
    assert entries
    for i in entries:
        assert ss.iloc[i] > sl.iloc[i]
        assert adx(df).iloc[i] >= config.SMA_ADX_MIN
        assert (ss.iloc[i] - sl.iloc[i]) >= config.SMA_MIN_GAP_ATR * atr(df).iloc[i]
        assert rsi(df["close"], 14).iloc[i] > 50
        assert line.iloc[i] > sig.iloc[i]
        assert df["volume"].iloc[i] >= df["volume"].rolling(20).mean().iloc[i]


def test_exits_are_not_filtered():
    # Even with entry gates that can never pass, a held long still exits on
    # the opposite cross: enter raw-like, then demand impossible ADX only
    # via a second run is impossible, so check the mechanism directly:
    # filtered entries exist, and every filtered long spell ends on a bar
    # where the short average is below the long one (or at the data end).
    df = _trend()
    filt = signal(df)
    ss = df["close"].rolling(20).mean()
    sl = df["close"].rolling(50).mean()
    exits = [i for i in range(1, len(filt)) if filt.iloc[i - 1] == 1 and filt.iloc[i] != 1]
    for i in exits:
        assert ss.iloc[i] < sl.iloc[i]


def test_filtered_short_side_and_long_only_never_shorts():
    df = _trend(seed=5, drift=-0.0012)
    assert signal(df, allow_short=True).min() == -1
    assert signal(df).min() == 0


def test_missing_volume_column_skips_the_volume_filter():
    df = _trend()
    no_vol = df.drop(columns=["volume"])
    assert signal(no_vol).equals(signal(df, use_volume=False))


def test_generate_signals_filtered_adds_the_filter_columns():
    out = generate_signals(_trend(), 20, 50, adx_min=20.0, min_gap_atr=0.5,
                           use_rsi=True, use_macd=True, use_volume=True)
    for col in ("sma_short", "sma_long", "adx", "atr", "rsi", "macd",
                "macd_signal", "volume_avg", "signal"):
        assert col in out.columns
    assert out["signal"].equals(signal(_trend()))


# --- no lookahead ---------------------------------------------------------

def test_signal_uses_only_past_data():
    df = _trend()
    full = signal(df)
    k = 400
    assert signal(df.iloc[:k]).equals(full.iloc[:k])
    mutated = df.copy()
    mutated.iloc[k:] = mutated.iloc[k:] * 3.0
    assert signal(mutated).iloc[:k].equals(full.iloc[:k])


# --- registry and pipeline ------------------------------------------------

def test_registry_raw_and_filtered_match_the_module():
    df = _trend()
    assert STRATEGIES["sma_crossover"](df)["signal"].equals(signal(df, **RAW))
    expected_filt = signal(df, short_window=config.SHORT_WINDOW,
                           long_window=config.LONG_WINDOW,
                           adx_min=config.SMA_ADX_MIN,
                           min_gap_atr=config.SMA_MIN_GAP_ATR)
    assert STRATEGIES["sma_crossover_filtered"](df)["signal"].equals(expected_filt)
    assert set(STRATEGIES["sma_crossover_filtered"](df)["signal"].unique()) <= {0.0, 1.0}


def test_filtered_crossover_turns_over_less_through_the_pipeline():
    df = _chop()
    def turnover(params):
        out = run_pipeline(df, "2021-01-01", 100_000, 0.001, 0.0, False,
                           {"sma_crossover": params}, "next_open", [sma_crossover])
        return float(out["result"]["trade"].sum())
    assert turnover({}) < turnover(RAW)
