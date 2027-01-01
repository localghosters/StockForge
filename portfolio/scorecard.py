import secretshield

import numpy as np
import pandas as pd

TARGET_SHARPE = 1.0
GOAL_SHARPE = 1.2
MIN_TRADES = 100
LUCK_P = 0.05                 # final validation goal
LUCK_P_DEVELOPMENT = 0.15     # bar while strategies are still being developed
RANDOM_TIMING_RUNS = 2000
MIN_GOOD_YEARS = 2 / 3


def sharpe(returns, rf=0.0):
    """Annualised Sharpe; rf is an annual cash rate subtracted from the daily returns (default: none)."""
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return (x.mean() - rf / 252) / x.std(ddof=1) * np.sqrt(252)


def _align_sleeve_equity(equity, index, common_index):
    if index.equals(common_index):
        return equity
    return (
        pd.DataFrame(equity.T, index=index)
        .reindex(common_index)
        .ffill()
        .fillna(1.0)
        .to_numpy(dtype=float)
        .T
    )


def _equity_returns(equity):
    returns = np.zeros_like(equity)
    if equity.shape[1]:
        returns[:, 0] = equity[:, 0] - 1.0
    if equity.shape[1] > 1:
        returns[:, 1:] = equity[:, 1:] / equity[:, :-1] - 1.0
    return returns


def _aggregate_sleeve_paths(return_paths, indexes):
    if not return_paths:
        raise ValueError("at least one sleeve return path is required")
    if len(return_paths) != len(indexes):
        raise ValueError("each sleeve return path must have one index")
    run_count = return_paths[0].shape[0]
    if run_count < 1:
        raise ValueError("sleeve return paths must contain at least one run")
    common_index = indexes[0]
    for index in indexes[1:]:
        common_index = common_index.union(index)
    common_index = common_index.sort_values()
    portfolio_equity = np.zeros((run_count, len(common_index)), dtype=float)
    for path, index in zip(return_paths, indexes):
        values = np.asarray(path, dtype=float)
        if (
            values.ndim != 2 or values.shape != (run_count, len(index))
            or not np.isfinite(values).all()
        ):
            raise ValueError("sleeve return paths must be finite and aligned to their indexes")
        sleeve_equity = np.cumprod(1.0 + values, axis=1)
        portfolio_equity += _align_sleeve_equity(
            sleeve_equity, index, common_index
        )
    portfolio_equity /= len(return_paths)
    return _equity_returns(portfolio_equity), common_index


def equal_weight_sleeve_returns(sleeve_returns):
    """Returns from initially equal-sized sleeves whose weights drift over time."""
    values = np.asarray(sleeve_returns, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] == 0:
        raise ValueError("sleeve_returns must be a non-empty 2D array")
    if not np.isfinite(values).all():
        raise ValueError("sleeve_returns must contain finite observations")
    indexes = [pd.RangeIndex(values.shape[1]) for _ in range(values.shape[0])]
    paths = [values[i:i + 1] for i in range(values.shape[0])]
    return _aggregate_sleeve_paths(paths, indexes)[0][0]


def annualized_compound_return(returns):
    """Annualized geometric return for daily returns, using 252 sessions per year."""
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    equity = np.cumprod(1.0 + values)
    if equity[-1] <= 0:
        return -1.0
    return float(equity[-1] ** (252.0 / len(values)) - 1.0)


def max_drawdown_from_returns(returns):
    equity = (1 + returns.fillna(0)).cumprod()
    return (equity / equity.cummax() - 1).min()


def count_entries(position):
    side = np.sign(position)
    started = (side != side.shift(fill_value=0)) & (side != 0)
    return int(started.sum())


def bootstrap_interval(returns, n=1000, block=20, seed=1, rf=0.0):
    rng = np.random.default_rng(seed)
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x)]
    size = len(x)
    if size < block * 2:
        return (np.nan, np.nan)
    pieces = int(np.ceil(size / block))
    values = []
    for _ in range(n):
        starts = rng.integers(0, size - block + 1, pieces)
        sample = np.concatenate([x[s:s + block] for s in starts])[:size]
        values.append(sharpe(sample, rf))
    low, high = np.percentile(values, [2.5, 97.5])
    return (low, high)


def simple_returns(position, asset_return, fee_rate, cash_rate=0.0, borrow_rate=0.0):
    turnover = position.diff().abs().fillna(0)
    turnover.iloc[0] = abs(position.iloc[0])
    cash = (1 - position.abs()).clip(lower=0) * cash_rate / 252
    borrow = (-position).clip(lower=0) * borrow_rate / 252
    return position * asset_return.fillna(0) - turnover * fee_rate + cash - borrow


def next_open_returns(position, open_prices, close_prices, fee_rate, cash_rate=0.0,
                      borrow_rate=0.0):
    """Daily returns when a target position is filled at the next open.

    Mirrors the next-open timing of backtesting.engine: the position held into a bar
    earns the overnight gap from the previous close to the open, the position held after
    the open earns the intraday move from the open to the close, trades pay the fee on
    the change in position, idle capital earns the cash rate split across the two
    sessions, and borrow is charged on the post-open position.
    """
    position = pd.Series(position, dtype=float).rename("position")
    open_ = pd.Series(open_prices, dtype=float).reindex(position.index)
    close = pd.Series(close_prices, dtype=float).reindex(position.index)
    held = position.shift(1).fillna(0.0)
    overnight = (open_ / close.shift(1) - 1.0).fillna(0.0)
    intraday = (close / open_ - 1.0).fillna(0.0)
    gross = (1.0 + held * overnight) * (1.0 + position * intraday) - 1.0
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])
    cash = (
        (1.0 - held.abs()).clip(lower=0.0) + (1.0 - position.abs()).clip(lower=0.0)
    ) * 0.5 * cash_rate / 252
    borrow = (-position).clip(lower=0.0) * borrow_rate / 252
    return gross + cash - turnover * fee_rate - borrow


def _part_returns(position, market, fee_rate, cash_rate, borrow_rate=0.0):
    """One stock's return series. `market` is a price frame (open and close) or a
    daily close-to-close return series."""
    if isinstance(market, pd.DataFrame) and {"open", "close"} <= set(market.columns):
        return next_open_returns(
            position, market["open"], market["close"], fee_rate, cash_rate,
            borrow_rate,
        )
    return simple_returns(position, market, fee_rate, cash_rate, borrow_rate)


def portfolio_sharpe(parts, fee_rate, rolls=None, cash_rate=0.0, borrow_rate=0.0):
    return_paths, indexes = [], []
    for i, (position, market) in enumerate(parts):
        p = pd.Series(position, dtype=float)
        if rolls is not None:
            p = pd.Series(np.roll(p.to_numpy(), rolls[i]), index=p.index)
        returns = _part_returns(p, market, fee_rate, cash_rate, borrow_rate)
        return_paths.append(returns.to_numpy(dtype=float)[None, :])
        indexes.append(returns.index)
    if not return_paths:
        return float("nan")
    combined, index = _aggregate_sleeve_paths(return_paths, indexes)
    return sharpe(pd.Series(combined[0], index=index), cash_rate)


def _timed_return_matrix(positions, market, fee_rate, cash_rate, borrow_rate=0.0):
    """Vectorised returns for a (runs x days) matrix of target positions.

    `market` is a price frame (open and close) for next-open timing, or a daily
    close-to-close return series for the close-fill approximation. Same rules as
    next_open_returns and simple_returns.
    """
    held = np.zeros_like(positions)
    held[:, 1:] = positions[:, :-1]
    turnover = np.zeros_like(positions)
    turnover[:, 0] = np.abs(positions[:, 0])
    turnover[:, 1:] = np.abs(np.diff(positions, axis=1))
    if isinstance(market, pd.DataFrame) and {"open", "close"} <= set(market.columns):
        open_ = market["open"].to_numpy(dtype=float)
        close = market["close"].to_numpy(dtype=float)
        previous_close = np.r_[np.nan, close[:-1]]
        overnight = np.nan_to_num(open_ / previous_close - 1.0)
        intraday = np.nan_to_num(close / open_ - 1.0)
        gross = (1.0 + held * overnight) * (1.0 + positions * intraday) - 1.0
        cash = (
            np.clip(1.0 - np.abs(held), 0.0, None)
            + np.clip(1.0 - np.abs(positions), 0.0, None)
        ) * 0.5 * cash_rate / 252
    else:
        asset_return = np.nan_to_num(np.asarray(market, dtype=float))
        gross = positions * asset_return
        cash = np.clip(1.0 - np.abs(positions), 0.0, None) * cash_rate / 252
    borrow = np.maximum(-positions, 0.0) * borrow_rate / 252
    return gross + cash - turnover * fee_rate - borrow


def random_timing_p(parts, fee_rate, n=RANDOM_TIMING_RUNS, seed=7, cash_rate=0.0,
                    min_shift=20, borrow_rate=0.0):
    """Share of random timings that do at least as well as the real strategy.
    `borrow_rate` is annual and is charged on each simulated short position. Asset
    paths are combined as equal-starting-capital sleeves whose weights drift.

    Every stock's actual position path is circularly shifted by a random offset, so a
    random timing keeps the same exposure, holding periods and trade count and pays
    the same fees under the same timing rule as the real strategy. p is computed with
    the add-one correction, (as good + 1) / (n + 1), so it is never zero.

    `parts` is a list of (position, market) pairs. `market` is a price frame with open
    and close columns (next-open timing, the preferred input) or a daily return
    series (close-to-close approximation).
    """
    if not parts:
        return float("nan")
    rng = np.random.default_rng(seed)
    positions, markets, indexes = [], [], []
    for position, market in parts:
        position = pd.Series(position, dtype=float)
        index = position.index
        size = len(position)
        if size == 0:
            return float("nan")
        path = position.to_numpy(dtype=float)
        positions.append(path)
        markets.append(
            market.reindex(index) if isinstance(market, pd.DataFrame) else
            pd.Series(market, dtype=float).reindex(index)
        )
        indexes.append(index)
    common_index = indexes[0]
    for index in indexes[1:]:
        common_index = common_index.union(index)
    common_index = common_index.sort_values()
    actual_equity = np.zeros((1, len(common_index)), dtype=float)
    simulated_equity = np.zeros((n, len(common_index)), dtype=float)
    for path, market, index in zip(positions, markets, indexes):
        size = len(path)
        if size > 2 * min_shift:
            rolls = rng.integers(min_shift, size - min_shift, n)
        else:
            rolls = np.zeros(n, dtype=int)
        idx = (np.arange(size)[None, :] - rolls[:, None]) % size
        actual_returns = _timed_return_matrix(
            path.reshape(1, size), market, fee_rate, cash_rate, borrow_rate
        )
        random_returns = _timed_return_matrix(
            path[idx], market, fee_rate, cash_rate, borrow_rate
        )
        actual_equity += _align_sleeve_equity(
            np.cumprod(1.0 + actual_returns, axis=1), index, common_index
        ) / len(parts)
        simulated_equity += _align_sleeve_equity(
            np.cumprod(1.0 + random_returns, axis=1), index, common_index
        ) / len(parts)
    actual = _equity_returns(actual_equity)
    simulated = _equity_returns(simulated_equity)
    real = sharpe(pd.Series(actual[0], index=common_index), cash_rate)
    means = simulated.mean(axis=1)
    stds = simulated.std(axis=1, ddof=1)
    safe = np.where(stds > 0, stds, 1.0)
    sharpes = np.where(
        stds > 0, (means - cash_rate / 252) / safe * np.sqrt(252), 0.0
    )
    as_good = int(np.sum(sharpes >= real))
    return (as_good + 1) / (n + 1)


def yearly_hits(returns):
    good, total = 0, 0
    for _, x in returns.groupby(returns.index.year):
        if len(x) >= 60:
            total += 1
            good += int((1 + x.fillna(0)).prod() - 1 > 0)
    return good, total


def grade(net, bench, entries, stressed, parts, fee_rate, cash_rate=0.0, luck_p=None,
          borrow_rate=0.0):
    """Grade a strategy. With cash_rate > 0 every Sharpe here is in excess of it.

    `luck_p` is the random-timing threshold to pass. It defaults to the development
    bar LUCK_P_DEVELOPMENT; LUCK_P stays the final validation goal.
    """
    bar = LUCK_P_DEVELOPMENT if luck_p is None else float(luck_p)
    s = sharpe(net, cash_rate)
    low, _ = bootstrap_interval(net, rf=cash_rate)
    p = random_timing_p(
        parts, fee_rate, cash_rate=cash_rate, borrow_rate=borrow_rate
    )
    good, total = yearly_hits(net)
    stress = sharpe(stressed, cash_rate)

    checks = [
        ("Sharpe ratio", f"{s:.2f}", f"at least {TARGET_SHARPE}", s >= TARGET_SHARPE),
        ("Sharpe low estimate", f"{low:.2f}", "above 0", bool(low > 0)),
        ("Number of trades", f"{entries}", f"at least {MIN_TRADES}", entries >= MIN_TRADES),
        ("Random timing p", f"{p:.3f}", f"below {bar:g} (goal {LUCK_P:g})", p < bar),
        ("Winning years", f"{good} of {total}", "two thirds", total > 0 and good / total >= MIN_GOOD_YEARS),
        ("Sharpe, costs doubled", f"{stress:.2f}", "above 0", stress > 0),
    ]
    values = {
        "sharpe": float(s),
        "sharpe_low": float(low),
        "trades": int(entries),
        "random_p": float(p),
        "random_p_goal": bool(p < LUCK_P),
        "luck_bar": float(bar),
        "years_good": int(good),
        "years_total": int(total),
        "stressed_sharpe": float(stress),
        "bh_sharpe": float(sharpe(bench, cash_rate)),
        "strategy_drawdown": float(max_drawdown_from_returns(net)),
        "bh_drawdown": float(max_drawdown_from_returns(bench)),
        "strategy_annual": annualized_compound_return(net),
        "bh_annual": annualized_compound_return(bench),
    }
    info = [
        ("Buy and hold Sharpe", f"{values['bh_sharpe']:.2f}"),
        ("Strategy worst fall", f"{values['strategy_drawdown']:.1%}"),
        ("Buy and hold worst fall", f"{values['bh_drawdown']:.1%}"),
        ("Strategy CAGR", f"{values['strategy_annual']:.1%}"),
        ("Buy and hold CAGR", f"{values['bh_annual']:.1%}"),
    ]
    passed = sum(1 for c in checks if c[3])
    return checks, info, passed, values


def print_report(checks, info, passed):
    print(f"\n{'Check':<26}{'Result':<12}{'Needed':<18}Grade")
    print("-" * 62)
    for name, value, need, ok in checks:
        print(f"{name:<26}{value:<12}{need:<18}{'PASS' if ok else 'FAIL'}")
    print()
    for name, value in info:
        print(f"{name:<26}{value}")
    print()
    if passed == len(checks):
        print("Verdict: QUALIFIES. All checks passed.")
        print(f"Goal Sharpe is {GOAL_SHARPE}. Next step is paper trading.")
    else:
        print(f"Verdict: NOT YET. Passed {passed} of {len(checks)} checks.")