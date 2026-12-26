"""Long/cash or long/short breakout backtest on candles from any supported timeframe."""

from backtesting.pipeline import run_pipeline
from data.validate import validate_prices
from portfolio.annualization import PERIODS_PER_YEAR
from strategies import trend_breakout

WARMUP = 20  # bars needed by the breakout window


def backtest_candles(candles, timeframe, asset, capital=100000.0, fee_rate=0.001,
                     borrow_rate=0.02, allow_short=False):
    """Signals use a finished candle's close and fill at the next candle's open.

    Returns (result frame, summary dict, exposure-matched Buy & Hold equity).
    """
    if timeframe not in PERIODS_PER_YEAR:
        raise ValueError(f"timeframe must be one of {tuple(PERIODS_PER_YEAR)}")
    if len(candles) < WARMUP + 10:
        raise ValueError(f"need at least {WARMUP + 10} complete candles, got {len(candles)}")
    frame = candles[["open", "high", "low", "close", "volume"]].copy()
    checked, issues = validate_prices(frame, asset, provider="candles")
    if len(checked) != len(frame):
        raise ValueError(f"candles failed validation: {'; '.join(issues)}")
    frame = checked
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    out = run_pipeline(
        frame, frame.index[WARMUP], capital, fee_rate, borrow_rate, allow_short=allow_short,
        fill="next_open", strategies=[trend_breakout], gated=False, asset=asset,
        periods_per_year=PERIODS_PER_YEAR[timeframe])
    result = out["result"]
    exposure = result["position"].abs().mean()
    matched = capital * (1 + exposure * result["close"].pct_change().fillna(0)).cumprod()
    return result, out["summary"], matched
