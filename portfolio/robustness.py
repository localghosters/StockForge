"""Is the result skill or luck? Two cheap, honest checks."""

import secretshield

import numpy as np

from portfolio.metrics import max_drawdown, sharpe_ratio


def sharpe_ci(returns, n_boot=2000, block=20, seed=0, level=0.95):
    """Block-bootstrap confidence interval for the annualised Sharpe ratio."""
    r = np.asarray(returns.dropna(), dtype=float)
    n = len(r)
    if n < 2 * block:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, nb))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    s = r[idx]
    sd = s.std(axis=1)
    sharpes = np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)
    lo, hi = np.percentile(sharpes, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def random_timing_test(result, fee_rate, n=1000, seed=0, min_shift=20, cash_rate=0.0):
    """Keep the exposure, holding periods and trade count; destroy the timing.

    Circularly shifts the position series against the returns. If real timing
    adds nothing, the actual Sharpe lands inside the shifted distribution. The same
    shifts also test the drawdown: `p_drawdown` is the share of random timings that
    were at least as shallow as the real maximum drawdown.
    Close-fill approximation; ignores borrow cost. Pass the same cash_rate used in the
    backtest: shifted positions then earn the same cash yield, and Sharpe is measured
    in excess of it.
    """
    pos = result["position"].to_numpy(dtype=float)
    ret = result["return"].fillna(0).to_numpy(dtype=float)
    days = len(pos)
    if days < 4 * min_shift:
        return {"actual_sharpe": np.nan, "median_random_sharpe": np.nan, "p_value": np.nan,
                "actual_max_dd": np.nan, "median_random_max_dd": np.nan, "p_drawdown": np.nan}
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, days - min_shift, n)
    sharpes = np.empty(n)
    dds = np.empty(n)
    for i, k in enumerate(shifts):
        rolled = np.roll(pos, k)
        trade = np.abs(np.diff(rolled, prepend=rolled[0]))
        cash = np.clip(1 - np.abs(rolled), 0, None) * cash_rate / 252
        r = rolled * ret - trade * fee_rate + cash
        sd = r.std()
        sharpes[i] = (r.mean() - cash_rate / 252) / sd * np.sqrt(252) if sd > 0 else 0.0
        eq = np.cumprod(1 + r)
        dds[i] = np.min(eq / np.maximum.accumulate(eq) - 1)
    actual = sharpe_ratio(result["strategy_return"].fillna(0), cash_rate)
    actual_dd = max_drawdown(result["equity"])
    return {
        "actual_sharpe": float(actual),
        "median_random_sharpe": float(np.median(sharpes)),
        "p_value": float((np.sum(sharpes >= actual) + 1) / (n + 1)),
        # Share of random timings whose worst drawdown was as shallow as the real one or shallower.
        # Small = the drawdown reduction is unlikely to be luck.
        "actual_max_dd": float(actual_dd),
        "median_random_max_dd": float(np.median(dds)),
        "p_drawdown": float((np.sum(dds >= actual_dd) + 1) / (n + 1)),
    }


def sharpe_diff_ci(a, b, n_boot=2000, block=20, seed=0, level=0.95):
    """Paired block bootstrap of Sharpe(a) - Sharpe(b) on the same dates.

    Returns (point_difference, low, high). If the interval includes 0 the two
    strategies' risk-adjusted returns are statistically indistinguishable.
    """
    both = np.column_stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    n = len(both)
    if n < 2 * block:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, nb))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    s = both[idx]                                   # (n_boot, n, 2)
    sd = s.std(axis=1)
    sh = np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)
    diff = sh[:, 0] - sh[:, 1]
    point = (both[:, 0].mean() / both[:, 0].std() - both[:, 1].mean() / both[:, 1].std()) * np.sqrt(252)
    lo, hi = np.percentile(diff, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(point), float(lo), float(hi)
