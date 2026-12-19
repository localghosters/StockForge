import secretshield

import numpy as np
import pandas as pd

TARGET_SHARPE = 1.0
GOAL_SHARPE = 1.2
MIN_TRADES = 100
LUCK_P = 0.05
MIN_GOOD_YEARS = 2 / 3


def sharpe(returns, rf=0.0):
    """Annualised Sharpe; rf is an annual cash rate subtracted from the daily returns (default: none)."""
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std() == 0:
        return 0.0
    return (x.mean() - rf / 252) / x.std() * np.sqrt(252)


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


def simple_returns(position, asset_return, fee_rate, cash_rate=0.0):
    turnover = position.diff().abs().fillna(0)
    cash = (1 - position.abs()).clip(lower=0) * cash_rate / 252
    return position * asset_return.fillna(0) - turnover * fee_rate + cash


def portfolio_sharpe(parts, fee_rate, rolls=None, cash_rate=0.0):
    series = []
    for i, (position, asset_return) in enumerate(parts):
        p = position
        if rolls is not None:
            p = pd.Series(np.roll(position.to_numpy(), rolls[i]), index=position.index)
        series.append(simple_returns(p, asset_return, fee_rate, cash_rate))
    combined = pd.concat(series, axis=1).mean(axis=1)
    return sharpe(combined, cash_rate)


def random_timing_p(parts, fee_rate, n=300, seed=7, cash_rate=0.0):
    rng = np.random.default_rng(seed)
    real = portfolio_sharpe(parts, fee_rate, cash_rate=cash_rate)
    as_good = 0
    for _ in range(n):
        rolls = [int(rng.integers(20, max(21, len(pos) - 20))) for pos, _ in parts]
        if portfolio_sharpe(parts, fee_rate, rolls, cash_rate) >= real:
            as_good += 1
    return as_good / n


def yearly_hits(returns):
    good, total = 0, 0
    for _, x in returns.groupby(returns.index.year):
        if len(x) >= 60:
            total += 1
            good += int((1 + x.fillna(0)).prod() - 1 > 0)
    return good, total


def grade(net, bench, entries, stressed, parts, fee_rate, cash_rate=0.0):
    """Grade a strategy. With cash_rate > 0 every Sharpe here is in excess of it."""
    s = sharpe(net, cash_rate)
    low, _ = bootstrap_interval(net, rf=cash_rate)
    p = random_timing_p(parts, fee_rate, cash_rate=cash_rate)
    good, total = yearly_hits(net)
    stress = sharpe(stressed, cash_rate)

    checks = [
        ("Sharpe ratio", f"{s:.2f}", f"at least {TARGET_SHARPE}", s >= TARGET_SHARPE),
        ("Sharpe low estimate", f"{low:.2f}", "above 0", bool(low > 0)),
        ("Number of trades", f"{entries}", f"at least {MIN_TRADES}", entries >= MIN_TRADES),
        ("Random timing p", f"{p:.3f}", f"below {LUCK_P}", p < LUCK_P),
        ("Winning years", f"{good} of {total}", "two thirds", total > 0 and good / total >= MIN_GOOD_YEARS),
        ("Sharpe, costs doubled", f"{stress:.2f}", "above 0", stress > 0),
    ]
    values = {
        "sharpe": float(s),
        "sharpe_low": float(low),
        "trades": int(entries),
        "random_p": float(p),
        "years_good": int(good),
        "years_total": int(total),
        "stressed_sharpe": float(stress),
        "bh_sharpe": float(sharpe(bench, cash_rate)),
        "strategy_drawdown": float(max_drawdown_from_returns(net)),
        "bh_drawdown": float(max_drawdown_from_returns(bench)),
        "strategy_annual": float(net.mean() * 252),
        "bh_annual": float(bench.mean() * 252),
    }
    info = [
        ("Buy and hold Sharpe", f"{values['bh_sharpe']:.2f}"),
        ("Strategy worst fall", f"{values['strategy_drawdown']:.1%}"),
        ("Buy and hold worst fall", f"{values['bh_drawdown']:.1%}"),
        ("Strategy return per year", f"{values['strategy_annual']:.1%}"),
        ("Buy and hold per year", f"{values['bh_annual']:.1%}"),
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