import secretshield

import numpy as np

from portfolio.annualization import periods_per_year


def total_return(equity):
    if equity is None or len(equity) == 0:
        return 0.0
    return equity.iloc[-1] / equity.iloc[0] - 1


def annual_return(equity):
    if equity is None or len(equity) < 2:
        return 0.0
    years = len(equity) / periods_per_year()
    if years <= 0:
        return 0.0
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def sharpe_ratio(returns, rf=0.0):
    """Annualised Sharpe. rf is an annual risk-free (cash) rate subtracted from the
    daily returns; the default 0.0 gives the plain mean/std version."""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    std = r.std()
    if std == 0:
        return 0.0
    return (r.mean() - rf / periods_per_year()) / std * np.sqrt(periods_per_year())


def max_drawdown(equity):
    peak = equity.cummax()
    return ((equity - peak) / peak).min()


def summary(df, rf=0.0):
    return {
        "total_return": total_return(df["equity"]),
        "annual_return": annual_return(df["equity"]),
        "sharpe": sharpe_ratio(df["strategy_return"].fillna(0), rf),
        "max_drawdown": max_drawdown(df["equity"]),
        "buy_hold_return": total_return(df["buy_hold"]),
        "buy_hold_drawdown": max_drawdown(df["buy_hold"]),
    }


def regime_breakdown(df):
    tmp = df.assign(prev_regime=df["regime"].shift(1))
    tmp["strategy_return"] = tmp["strategy_return"].fillna(0)
    return tmp.groupby("prev_regime")["strategy_return"].agg(
        days="count",
        avg_daily="mean",
        total=lambda x: (1 + x).prod() - 1,
    )
