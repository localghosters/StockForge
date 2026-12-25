"""Follow-up measurements on the live trend rule. Measurement only, nothing is fitted.

    python -m research.trend_diagnostics --save-prices      # once, to save the prices
    python -m research.trend_investigation --csv-dir results/trend_diagnostics/prices

Covers what trend_diagnostics does not: the split of the gap to buy & hold into "held
less" and "timing", component interactions, short exit spells, late exits, idle capital
during advances, and the 1/N live portfolio with its drawdown guard. Only the
development and validation periods are read. Exit and drawdown-episode tables use
hindsight: they describe what happened and are not trading rules.
"""

import secretshield

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import config
from live.signals_today import apply_live_drawdown_guard
from live.track import MIN_DAYS_TO_JUDGE, simulate
from portfolio.robustness import sharpe_diff_ci
from research import trend_diagnostics as td
from research.capital_utilization import load, market_regime

PERIODS = {k: v for k, v in td.PERIODS.items() if k != "test"}
# Window, wholly before the scored periods, used to size the constant-mix benchmark.
# 2007 is the first full year in which all nine ETFs have a 200-day average.
MATCH_WINDOW = ("2007-01-01", "2011-12-31")
LIVE = frozenset(td.FACTORS)


def gap_split(result):
    """Annualised arithmetic (strategy - market) return as four parts that add up exactly.

    held_less: the average exposure held constantly instead of 100%.
    timing: covariance of exposure with the market's return. Negative is poor timing.
    fill: next-open execution against close-to-close market returns.
    costs: fees, as a negative number.
    """
    position, market = result["position"], result["market_return"]
    n = len(result)
    held_less = (position.mean() - 1) * market.sum()
    timing = ((position - position.mean()) * (market - market.mean())).sum()
    fill = (result["gross_strategy_return"] - position * market).sum()
    costs = -result["execution_cost_fraction"].sum()
    parts = {"held_less": held_less, "timing": timing, "fill": fill, "costs": costs}
    return {**{k: float(v * 252 / n) for k, v in parts.items()},
            "gap": float((result["strategy_return"] - market).sum() * 252 / n)}


def timing_ci(position, market, n_boot=2000, block=20, seed=0):
    """95% paired circular block bootstrap range for the annualised timing term.

    Pass one column per asset to get the range for their 1/N average. Whole dates are
    resampled, so the link between assets is kept.
    """
    position, market = np.asarray(position, dtype=float), np.asarray(market, dtype=float)
    if position.ndim == 1:
        position, market = position[:, None], market[:, None]
    n = len(position)
    starts = np.random.default_rng(seed).integers(0, n, (n_boot, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    values = np.zeros(n_boot)
    for p, m in zip(position.T, market.T):
        p, m = p[index], m[index]
        values += ((p - p.mean(1, keepdims=True)) * (m - m.mean(1, keepdims=True))).mean(1) * 252
    values /= position.shape[1]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def interactions(values):
    """Main effects and interactions; with `values[frozenset()]` they add up to the live rule."""
    out = {}
    for size in range(1, len(td.FACTORS) + 1):
        for group in combinations(td.FACTORS, size):
            out[" x ".join(group)] = sum(
                (-1) ** (size - k) * values[frozenset(sub)]
                for k in range(size + 1) for sub in combinations(group, k))
    return out


def late_exits(prices, vote, episodes):
    """For each market fall: how far had it already gone when the trend vote first left?"""
    rows = []
    for episode in episodes.itertuples():
        window = vote["position"].loc[episode.peak:episode.trough]
        out = window[window < 0.5]
        first = out.index[0] if len(out) else None
        rows.append({
            "peak": episode.peak, "trough": episode.trough, "market_fall": episode.market_fall,
            "days_peak_to_exit": (window.index.get_loc(first) if first is not None else np.nan),
            "fall_before_exit": (np.nan if first is None else
                                 min(prices["open"].loc[first] / prices["close"].loc[episode.peak] - 1, 0.0)),
        })
    return pd.DataFrame(rows)


def guarded_targets(targets, prices, fee_rate, cash_rate):
    """Apply the live drawdown guard day by day, using only the paper equity known that day.

    Same rule as `apply_live_drawdown_guard`, with the tracker's next-open fills.
    Returns (scaled targets, scale by date).
    """
    opens = pd.DataFrame({t: prices[t]["open"] for t in targets}).reindex(targets.index)
    closes = pd.DataFrame({t: prices[t]["close"] for t in targets}).reindex(targets.index)
    overnight = (opens / closes.shift(1) - 1).fillna(0.0).to_numpy()
    intraday = (closes / opens - 1).fillna(0.0).to_numpy()
    raw = targets.to_numpy(dtype=float)
    scaled, scales = raw.copy(), np.ones(len(raw))
    equity = peak = 1.0
    reduced, previous = False, np.zeros(raw.shape[1])
    for day in range(len(raw)):
        if day:                                   # the signal of the day before fills today
            new = scaled[day - 1]
            gross = (1 + previous @ overnight[day]) * (1 + new @ intraday[day]) - 1
            cash = max(0.0, 1 - new.sum()) * cash_rate / 252
            equity *= 1 + gross - np.abs(new - previous).sum() * fee_rate + cash
            previous = new
            peak = max(peak, equity)
        drawdown = equity / peak - 1
        if reduced:
            reduced = drawdown < config.LIVE_DRAWDOWN_REACTIVATION
        else:
            reduced = drawdown <= config.LIVE_DRAWDOWN_REDUCTION
        if reduced and day >= MIN_DAYS_TO_JUDGE:
            scales[day] = config.LIVE_DRAWDOWN_REDUCED_EXPOSURE
        scaled[day] = raw[day] * scales[day]
    return (pd.DataFrame(scaled, index=targets.index, columns=targets.columns),
            pd.Series(scales, index=targets.index))


def follow(targets, data, fee_rate, cash_rate):
    """`live.track.simulate`, stopped at the last target date.

    On its own the tracker carries the last weights on to the end of the price data, which
    would leak later periods into an earlier one.
    """
    end = targets.index[-1]
    return simulate(targets, {t: f.loc[:end] for t, f in data.items()}, fee_rate, cash_rate)


def portfolio_metrics(returns, invested, turnover):
    wealth = (1 + returns).cumprod()
    drawdown = float((wealth / np.maximum(wealth.cummax(), 1.0) - 1).min())
    cagr = float(wealth.iloc[-1] ** (252 / len(returns)) - 1)
    return {
        "cagr": cagr, "volatility": float(returns.std() * np.sqrt(252)),
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(252)),
        "max_drawdown": drawdown, "calmar": cagr / abs(drawdown) if drawdown < 0 else np.nan,
        "mean_invested": float(invested.mean()),
        "turnover_per_year": float(turnover.sum() * 252 / len(returns)),
    }


def portfolio(data, fee_rate, cash_rate):
    """The 1/N live portfolio and its benchmarks, each scored period starting fresh.

    A fresh start per period means the guard's peak does not carry over from earlier years.
    """
    index = data[next(iter(data))].index
    for frame in data.values():
        index = index.intersection(frame.index)
    data = {t: f.loc[index] for t, f in data.items()}
    n = len(data)
    variants = {}
    for bits in range(8):
        on = frozenset(f for i, f in enumerate(td.FACTORS) if bits >> i & 1)
        variants[on] = pd.DataFrame(
            {t: td.signal_variant(f, **{x: x in on for x in td.FACTORS}) for t, f in data.items()}) / n
    hold = variants[frozenset()]

    first, last = MATCH_WINDOW
    matched = {name: follow(table.loc[first:last], data, fee_rate, cash_rate)["paper_return"]
               for name, table in (("live", variants[LIVE]), ("hold", hold))}
    weight = min(float(matched["live"].std() / matched["hold"].std()), 1.0)

    rows, parts, guard_days = [], [], []
    for period, (start, end) in PERIODS.items():
        if len(index[(index >= start) & (index <= end)]) < 120:
            continue
        # One extra signal date before the period, so its first day is already invested.
        begin = index[max(index.searchsorted(pd.Timestamp(start)) - 1, 0)]
        books = {"live_rule_1_over_n": variants[LIVE].loc[begin:end],
                 "buy_hold_1_over_n": hold.loc[begin:end],
                 "constant_mix_sized_pre_2012": hold.loc[begin:end] * weight}
        books["live_rule_with_guard"], scale = guarded_targets(
            books["live_rule_1_over_n"], data, fee_rate, cash_rate)
        sims = {name: follow(table, data, fee_rate, cash_rate) for name, table in books.items()}
        for name, sim in sims.items():
            row = {"period": period, "portfolio": name,
                   "first_day": sim.index[0].date(), "last_day": sim.index[-1].date(),
                   **portfolio_metrics(sim["paper_return"], sim["invested"], sim["turnover"])}
            for other in ("buy_hold_1_over_n", "constant_mix_sized_pre_2012"):
                if name.startswith("live") and len(sim) >= 40:
                    diff, low, high = sharpe_diff_ci(sim["paper_return"], sims[other]["paper_return"])
                    row.update({f"sharpe_minus_{other}": diff, f"low_{other}": low,
                                f"high_{other}": high})
            rows.append(row)
        guard_days.append({"period": period, "share_of_days_reduced": float((scale < 1).mean()),
                           "constant_mix_weight": weight})
        measured = {}
        for on, table in variants.items():
            sim = follow(table.loc[begin:end], data, fee_rate, cash_rate)
            measured[on] = portfolio_metrics(sim["paper_return"], sim["invested"], sim["turnover"])
        for metric in ("cagr", "sharpe", "max_drawdown"):
            values = {on: m[metric] for on, m in measured.items()}
            parts.append({"period": period, "metric": metric, "buy_hold": values[frozenset()],
                          **interactions(values), "live_rule": values[LIVE]})
    return pd.DataFrame(rows), pd.DataFrame(parts), pd.DataFrame(guard_days)


def investigate(data, fee_rate=config.LIVE_FEE_RATE, cash_rate=0.0):
    last = PERIODS["validation"][1]
    data = {t: f.loc[:last] for t, f in data.items()}
    tables = {name: [] for name in
              ("gap_split", "interactions", "spells", "late_exits", "idle_in_advances", "fill_check")}
    series = {}
    for ticker, prices in data.items():
        info = {"asset": ticker, "asset_class": td.ASSET_CLASS.get(ticker, "other")}
        start = PERIODS["development"][0]
        runs = {}
        for bits in range(8):
            on = frozenset(f for i, f in enumerate(td.FACTORS) if bits >> i & 1)
            signal = td.signal_variant(prices, **{f: f in on for f in td.FACTORS})
            runs[on] = td.backtest(prices, signal, start, fee_rate, cash_rate)
        trend = frozenset({"trend"})
        state = market_regime(prices["close"])
        for period, (first, end) in PERIODS.items():
            part = {on: r.loc[first:end] for on, r in runs.items()}
            if len(part[LIVE]) < 120:
                continue
            key = {**info, "period": period}
            for rule, on in (("trend_only", trend), ("live_rule", LIVE)):
                low, high = timing_ci(part[on]["position"], part[on]["market_return"])
                series.setdefault((period, rule), []).append(
                    (part[on]["position"], part[on]["market_return"]))
                tables["gap_split"].append(
                    {**key, "rule": rule, **gap_split(part[on]),
                     "timing_low": low, "timing_high": high})
            for metric in ("cagr", "sharpe", "max_drawdown"):
                values = {on: td.metrics(r, cash_rate)[metric] for on, r in part.items()}
                tables["interactions"].append({**key, "metric": metric, **interactions(values)})

            exits = td.exits(prices, part[trend])
            if len(exits):
                exits = exits.assign(length=pd.cut(
                    exits["days_out"], [-1, 5, 20, np.inf], labels=["1-5", "6-20", "21+"]))
                for length, chunk in exits.groupby("length", observed=True):
                    tables["spells"].append({
                        **key, "days_out": length, "exits": len(chunk),
                        "back_higher": int((chunk["market_move_while_out"] > 0).sum()),
                        "sum_market_move": float(chunk["market_move_while_out"].sum())})
            episodes = td.episodes(prices, part[LIVE], part[trend])
            if len(episodes):
                tables["late_exits"].extend(
                    {**key, **row} for row in late_exits(prices, part[trend], episodes).to_dict("records"))

            advance = state.loc[part[LIVE].index] == "above_200d"
            held = {name: part[on].loc[advance, "position"].mean() for name, on in (
                ("vote", trend), ("vol", frozenset({"trend", "vol_target"})), ("live", LIVE))}
            tables["idle_in_advances"].append({
                **key, "days_share": float(advance.mean()), "invested": held["live"],
                "idle_trend_vote": 1 - held["vote"], "idle_vol_target": held["vote"] - held["vol"],
                "idle_band": held["vol"] - held["live"]})

            # random_timing_test fills at the close; how far is that from next-open at zero shift?
            live = part[LIVE]
            approx = live["position"] * live["return"].fillna(0) - live["trade"] * fee_rate
            actual = live["strategy_return"]
            tables["fill_check"].append({
                **key, "sharpe_next_open": float(actual.mean() / actual.std() * np.sqrt(252)),
                "sharpe_close_approx": float(approx.mean() / approx.std() * np.sqrt(252))})
    out = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    basket = []
    for period in PERIODS:
        for rule in ("trend_only", "live_rule"):
            if (period, rule) not in series:
                continue
            position, market = (pd.concat(column, axis=1, join="inner")
                                for column in zip(*series[period, rule]))
            low, high = timing_ci(position, market)
            split = out["gap_split"].query("period == @period and rule == @rule")
            basket.append({"period": period, "rule": rule, "timing": split["timing"].mean(),
                           "timing_low": low, "timing_high": high})
    out["basket_timing"] = pd.DataFrame(basket)
    out["portfolio"], out["portfolio_interactions"], out["guard"] = portfolio(data, fee_rate, cash_rate)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Follow-up measurements on the live trend rule.")
    parser.add_argument("tickers", nargs="*", default=list(config.LIVE_TICKERS))
    parser.add_argument("--csv-dir")
    parser.add_argument("--fee-rate", type=float, default=config.LIVE_FEE_RATE)
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE)
    parser.add_argument("--output", default=str(config.BASE_DIR / "results" / "trend_investigation"))
    args = parser.parse_args(argv)
    data = load(args.tickers or config.LIVE_TICKERS, args.csv_dir)
    if not data:
        print("No price data, nothing to report.")
        return 1
    tables = investigate(data, args.fee_rate, args.cash_rate)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Tables written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
