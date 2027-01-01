"""Advanced performance and overfitting ratios.

Pure numpy/pandas helpers (no Streamlit, no I/O) so the dashboard and the tests use the
same formulas:

- Omega ratio: gains above a threshold divided by losses below it.
- Probabilistic Sharpe Ratio (PSR): chance the true Sharpe ratio beats a benchmark.
- Deflated Sharpe Ratio (DSR): PSR after allowing for the number of trials tried.
- Probability of Backtest Overfitting (PBO): share of splits where the in-sample best
  candidate ranks below the out-of-sample median.
- t-statistics of the Sharpe ratio and of regression alpha.

PSR, DSR and PBO follow Bailey and Lopez de Prado (2012, 2014). Unavailable values are
returned as None, never zero, so the dashboard can show N/A.
"""

import secretshield

from itertools import combinations
import math
from statistics import NormalDist

import numpy as np
import pandas as pd


_EULER_MASCHERONI = 0.5772156649015329


def _clean(values):
    series = pd.Series(values, dtype=float).dropna()
    return series[np.isfinite(series.to_numpy())]


def _period_sharpe(returns, rf=0.0, periods_per_year=252):
    """Per-period Sharpe ratio consistent with portfolio.metrics.sharpe_ratio."""
    r = _clean(returns)
    if len(r) < 2:
        return None
    std = float(r.std(ddof=1))
    if std <= 0:
        return None
    return (float(r.mean()) - float(rf) / periods_per_year) / std


def omega_ratio(returns, threshold=0.0, periods_per_year=252):
    """Gains above the threshold divided by losses below it.

    `threshold` is annualised, like the cash rate, and is converted to one period.
    Returns None when there are no returns below the threshold (the ratio is infinite).
    """
    r = _clean(returns)
    if len(r) < 2:
        return None
    excess = r - float(threshold) / float(periods_per_year)
    gains = float(excess.clip(lower=0.0).sum())
    losses = float(-excess.clip(upper=0.0).sum())
    if losses <= 0:
        return None
    return gains / losses


def probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0, rf=0.0,
                               periods_per_year=252):
    """Probability that the true Sharpe ratio exceeds `benchmark_sharpe`.

    `benchmark_sharpe` is annualised. Uses the PSR formula with the skewness and
    kurtosis of the returns. Returns None when there are too few observations or the
    correction term is not positive.
    """
    r = _clean(returns)
    n = len(r)
    if n < 3:
        return None
    std = float(r.std(ddof=1))
    if std <= 0:
        return None
    sr = (float(r.mean()) - float(rf) / periods_per_year) / std
    skew = float(r.skew())
    kurtosis = float(r.kurtosis()) + 3.0  # pandas kurtosis is excess kurtosis
    if not np.isfinite([skew, kurtosis]).all():
        return None
    correction = 1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr ** 2
    if correction <= 0:
        return None
    target = float(benchmark_sharpe) / math.sqrt(periods_per_year)
    z = (sr - target) * math.sqrt(n - 1) / math.sqrt(correction)
    return NormalDist().cdf(z)


def deflated_sharpe_ratio(returns, trial_sharpes=(), rf=0.0, periods_per_year=252):
    """PSR against the best Sharpe expected from the number of trials tried.

    `trial_sharpes` are the annualised Sharpe ratios of every configuration tried.
    With fewer than two trials the deflation adds nothing and the result equals the
    PSR against a Sharpe of zero.
    """
    trials = []
    for value in trial_sharpes or ():
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            trials.append(number)
    if len(trials) < 2:
        return probabilistic_sharpe_ratio(
            returns, benchmark_sharpe=0.0, rf=rf, periods_per_year=periods_per_year
        )
    variance = float(np.var(trials, ddof=1))
    if variance <= 0:
        sr_star = 0.0
    else:
        normal = NormalDist()
        count = len(trials)
        expected_maximum = (
            (1.0 - _EULER_MASCHERONI) * normal.inv_cdf(1.0 - 1.0 / count)
            + _EULER_MASCHERONI * normal.inv_cdf(1.0 - 1.0 / (count * math.e))
        )
        sr_star = math.sqrt(variance) * expected_maximum
    return probabilistic_sharpe_ratio(
        returns, benchmark_sharpe=sr_star, rf=rf, periods_per_year=periods_per_year
    )


def _sharpe_by_column(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=1)
    out = np.zeros(matrix.shape[1], dtype=float)
    positive = std > 0
    out[positive] = mean[positive] / std[positive]
    return out


def probability_of_backtest_overfitting(returns, n_splits=8):
    """Probability that the in-sample best candidate ranks below the OOS median.

    `returns` is a DataFrame with one column per candidate configuration and one row
    per period. `n_splits` is the even number of contiguous blocks used for the
    combinatorial splits (CSCV). Returns None when there are fewer than two candidates
    or too little data.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a DataFrame with one column per candidate")
    n_splits = int(n_splits)
    if n_splits < 2 or n_splits % 2:
        raise ValueError("n_splits must be an even number of at least 2")
    frame = returns.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    candidates = frame.shape[1]
    if candidates < 2:
        return None
    n_splits = min(n_splits, len(frame) - len(frame) % 2)
    if n_splits < 2:
        return None
    blocks = np.array_split(frame.to_numpy(dtype=float), n_splits)
    half = n_splits // 2
    below_median = 0
    total = 0
    for chosen in combinations(range(n_splits), half):
        chosen_set = set(chosen)
        in_sample = np.vstack([blocks[i] for i in chosen])
        out_sample = np.vstack(
            [blocks[i] for i in range(n_splits) if i not in chosen_set]
        )
        in_sharpes = _sharpe_by_column(in_sample)
        out_sharpes = _sharpe_by_column(out_sample)
        best = int(np.argmax(in_sharpes))
        best_out = out_sharpes[best]
        less = int((out_sharpes < best_out).sum())
        equal = int((out_sharpes == best_out).sum())
        rank = 1.0 + less + (equal - 1) / 2.0  # average ascending rank, ties shared
        omega = rank / (candidates + 1.0)
        logit = math.log(omega / (1.0 - omega))
        total += 1
        if logit <= 0.0:
            below_median += 1
    if total == 0:
        return None
    return below_median / total


def sharpe_t_statistic(returns, rf=0.0, periods_per_year=252):
    """t-statistic of the Sharpe ratio against zero: per-period Sharpe * sqrt(n)."""
    r = _clean(returns)
    n = len(r)
    if n < 2:
        return None
    per_period = _period_sharpe(r, rf=rf, periods_per_year=periods_per_year)
    if per_period is None:
        return None
    return float(per_period * math.sqrt(n))


def alpha_t_statistic(returns, benchmark_returns, rf=0.0, periods_per_year=252):
    """t-statistic of the intercept (alpha) of a one-factor regression on the benchmark.

    Both series are daily returns. `rf` is an annual risk-free rate subtracted from
    both sides. Returns None for fewer than three matched observations, a constant
    benchmark, or a perfect fit.
    """
    portfolio = pd.Series(returns, dtype=float).rename("portfolio")
    benchmark = pd.Series(benchmark_returns, dtype=float).rename("benchmark")
    frame = pd.concat([portfolio, benchmark], axis=1).dropna()
    frame = frame[np.isfinite(frame.to_numpy()).all(axis=1)]
    n = len(frame)
    if n < 3:
        return None
    daily_rf = float(rf) / periods_per_year
    y = frame["portfolio"].to_numpy(dtype=float) - daily_rf
    x = frame["benchmark"].to_numpy(dtype=float) - daily_rf
    x_variance = float(x.var(ddof=1))
    if x_variance <= 0:
        return None
    slope = float(np.cov(x, y, ddof=1)[0, 1] / x_variance)
    intercept = float(y.mean() - slope * x.mean())
    residuals = y - intercept - slope * x
    sse = float((residuals ** 2).sum())
    if sse <= 0:
        return None
    degrees = n - 2
    variance = (sse / degrees) * (
        1.0 / n + (x.mean() ** 2) / ((n - 1) * x_variance)
    )
    if variance <= 0:
        return None
    return float(intercept / math.sqrt(variance))
