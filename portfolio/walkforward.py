"""Walk-forward evaluation: choose a parameter on the past, score it on the future.

Pure pandas (no network). Used by research/walk_forward.py.

Every year the parameter (say a moving-average window) is re-chosen using ONLY data from
before that year, then applied to the year itself, which the choice has never seen.
Stitching those out-of-sample years together shows what an adaptive "re-tune every year"
procedure would really have delivered.
"""

import secretshield

import numpy as np
import pandas as pd

from portfolio.metrics import max_drawdown, sharpe_ratio


def summarize(returns, rf=0.0):
    """annual return, Sharpe (in excess of the annual rate rf) and max drawdown of daily returns."""
    r = returns.fillna(0.0)
    eq = (1 + r).cumprod()
    return {"annual": float(eq.iloc[-1] ** (252 / len(eq)) - 1),
            "sharpe": float(sharpe_ratio(r, rf)),
            "max_dd": float(max_drawdown(eq))}


def walk_forward(streams, min_train_years=8, step_years=1, rolling=False, rf=0.0):
    """Re-choose the best parameter every `step_years` using only earlier data.

    streams: {parameter: Series of daily strategy returns}. Each must be causal: the return on a
        date may only use information available before it (true for the backtest engine).
    min_train_years: history required before the first out-of-sample year; with rolling=True it
        is also the length of the training window, otherwise the window expands.
    rf: annual risk-free rate; parameters are ranked by Sharpe in excess of it.

    Returns {"oos": DataFrame(wf_return, chosen), "choices": DataFrame, "frame": all streams
    over the out-of-sample dates}.
    """
    params = list(streams)
    frame = pd.DataFrame(streams).sort_index().fillna(0.0)
    first_year, last_year = frame.index[0].year, frame.index[-1].year
    start_year = first_year + min_train_years
    if start_year > last_year:
        raise ValueError(f"not enough history: {first_year}-{last_year} leaves no out-of-sample year "
                         f"after {min_train_years} training years")

    parts, choices = [], []
    year = start_year
    while year <= last_year:
        end_year = min(year + step_years - 1, last_year)
        boundary = pd.Timestamp(f"{year}-01-01")
        test = frame.loc[boundary:pd.Timestamp(f"{end_year}-12-31")]
        train = frame.loc[:boundary - pd.Timedelta(days=1)]          # strictly before the test period
        if rolling:
            train = train.loc[train.index >= boundary - pd.DateOffset(years=min_train_years)]
        if len(test):
            sharpes = {p: sharpe_ratio(train[p], rf) for p in params}
            best = max(params, key=lambda p: sharpes[p] if np.isfinite(sharpes[p]) else -np.inf)
            parts.append(pd.DataFrame({"wf_return": test[best], "chosen": best}))
            choices.append({"from": year, "to": end_year, "chosen": best,
                            "train_sharpe": float(sharpes[best])})
        year += step_years
    oos = pd.concat(parts)
    return {"oos": oos, "choices": pd.DataFrame(choices), "frame": frame.loc[oos.index]}
