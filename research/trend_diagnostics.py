"""Why does the live rule trail its benchmarks? Measurement only, nothing is fitted.

    python -m research.trend_diagnostics                 # development and validation periods
    python -m research.trend_diagnostics --include-test  # also 2022 onwards
    python -m research.trend_diagnostics --csv-dir DIR   # <TICKER>.csv files, no network

Signals use only past closes and fill at the next open. Unless --include-test is given,
prices after the validation period are dropped before anything is calculated.
Drawdown episodes and exit outcomes use hindsight and describe what happened; they must not
be turned into trading rules. The old full-period exposure and volatility comparisons used
future information and have been removed.
The previously reported 2022+ period informed the retired defaults, so it is not an
untouched holdout even when included here.
"""

import secretshield

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

import config
from backtesting.engine import run_backtest
from backtesting.execution import ExecutionCostModel
from portfolio.metrics import sharpe_ratio
from portfolio.robustness import random_timing_test, sharpe_diff_ci
from research.capital_utilization import load, market_regime
from strategies import trend_filter

PERIODS = {
    "development": ("2012-01-01", "2017-12-31"),
    "validation": ("2018-01-01", "2021-12-31"),
    "test": ("2022-01-01", None),
}
ASSET_CLASS = {
    "SPY": "us_equity", "QQQ": "us_equity", "EFA": "international_equity",
    "EEM": "international_equity", "TLT": "bond", "IEF": "bond", "GLD": "commodity",
    "DBC": "commodity", "VNQ": "real_estate",
}
FACTORS = ("trend", "vol_target", "band")
DRAWDOWN_EPISODE = -0.10


def signal_variant(prices, trend=True, vol_target=True, band=True):
    """The live rule with any of its three parts switched off."""
    width = config.LIVE_BAND if band else 0.0
    target = (config.LIVE_VOL_TARGET or None) if vol_target else None
    if trend:
        return trend_filter.signal(prices, lookbacks=tuple(config.LIVE_LOOKBACKS),
                                   target_vol=target, band=width)
    raw = pd.Series(1.0, index=prices.index)
    if target:
        vol = prices["close"].pct_change().rolling(60).std() * np.sqrt(252)
        raw = (target / vol).clip(upper=1.0).fillna(0.0)
    return trend_filter.apply_band(raw, width)


def backtest(prices, signal, start, fee_rate, cash_rate, spread_bps=0.0,
             slippage_bps=0.0):
    frame = prices.assign(signal=signal).loc[start:]
    if spread_bps or slippage_bps:
        cost_model = ExecutionCostModel(
            commission_percent=fee_rate,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
        )
        result = run_backtest(
            frame, config.INITIAL_CAPITAL, 0.0, 0.0, "next_open", cash_rate,
            execution_cost=cost_model,
        )
    else:
        result = run_backtest(
            frame, config.INITIAL_CAPITAL, fee_rate, 0.0, "next_open", cash_rate
        )
    # Stored per day so that selecting rows later cannot join returns across gaps.
    result["market_return"] = result["buy_hold"].pct_change().fillna(0.0)
    return result


def metrics(result, cash_rate=0.0):
    returns = result["strategy_return"]
    wealth = (1 + returns).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    drawdown = float((wealth / peak - 1).min())
    cagr = float(wealth.iloc[-1] ** (252 / len(returns)) - 1)
    exposure = result["position"].abs()
    transaction_costs = float(result["transaction_cost"].sum())
    return {
        "total_return": float(wealth.iloc[-1] - 1),
        "cagr": cagr,
        "volatility": float(returns.std() * np.sqrt(252)),
        "sharpe": float(sharpe_ratio(returns, cash_rate)),
        "max_drawdown": drawdown,
        "calmar": cagr / abs(drawdown) if drawdown < 0 else np.nan,
        "mean_exposure": float(exposure.mean()),
        "mean_cash_balance": float(
            (result["equity"] * (1.0 - exposure).clip(lower=0.0)).mean()
        ),
        "turnover": float(result["trade"].fillna(0.0).sum()),
        "transaction_costs": transaction_costs,
        "cost_fraction_of_initial_capital": transaction_costs / config.INITIAL_CAPITAL,
        "cash_return_contribution": float(result["cash"].fillna(0.0).sum()),
        "borrow_cost_return_contribution": float(result["borrow"].fillna(0.0).sum()),
    }


def shapley(values):
    """Average marginal effect of each factor over all orders; the effects add up exactly.

    `values` maps frozenset(switched-on factors) to a number.
    """
    orders = list(permutations(FACTORS))
    effects = dict.fromkeys(FACTORS, 0.0)
    for order in orders:
        on = frozenset()
        for factor in order:
            effects[factor] += (values[on | {factor}] - values[on]) / len(orders)
            on = on | {factor}
    return effects


def opportunity_cost(result):
    """Split the arithmetic sum of daily (strategy - market) returns into three parts."""
    market = result["market_return"]
    gap = result["gross_strategy_return"] - market
    missed = float(-gap[market > 0].sum())
    avoided = float(gap[market <= 0].sum())
    costs = float(result["execution_cost_fraction"].sum())
    return {
        "missed_upside": missed, "avoided_loss": avoided, "costs": costs,
        "net_gap": float((result["strategy_return"] - market).sum()),
    }


def episodes(prices, result, vote, threshold=DRAWDOWN_EPISODE):
    """Market falls of at least `threshold`, how late the trend vote came back, and what
    the strategy captured of the recovery.

    `result` is the live rule; `vote` is the trend vote alone, so that volatility scaling
    is not mistaken for a trend exit.
    """
    close = prices["close"].loc[result.index]
    drawdown = close / close.cummax() - 1
    group = (drawdown == 0).cumsum()
    exposure = vote["position"]
    rows = []
    for _, chunk in drawdown.groupby(group):
        if chunk.min() > threshold:
            continue
        peak, trough, last = chunk.index[0], chunk.idxmin(), chunk.index[-1]
        after = exposure.loc[trough:]
        back = after[after >= 0.5]
        reentry = back.index[0] if len(back) else None
        fall = result["strategy_return"].loc[peak:trough].iloc[1:]
        rise = result["strategy_return"].loc[trough:last].iloc[1:]
        rows.append({
            "market_recovery": close.loc[last] / close.loc[trough] - 1,
            "strategy_recovery": float((1 + rise).prod() - 1),
            "peak": peak, "trough": trough, "market_fall": chunk.min(),
            "strategy_over_fall": float((1 + fall).prod() - 1),
            "recovered": bool((close.loc[last:].iloc[1:2] >= close.loc[peak]).any()),
            "exposure_at_trough": exposure.loc[trough],
            "days_to_reinvest": (close.index.get_loc(reentry) - close.index.get_loc(trough)
                                 if reentry is not None else np.nan),
            # Re-entry fills at that day's open, so the rest of the day is not "before" it.
            # Zero when the vote was still on at the trough.
            "market_rebound_before_reinvest": (
                np.nan if reentry is None else 0.0 if reentry == trough
                else prices["open"].loc[reentry] / close.loc[trough] - 1),
        })
    return pd.DataFrame(rows)


def exits(prices, vote):
    """Each time the trend vote drops below one half: what did the market do until it came back?"""
    result = vote
    close = prices["close"].loc[result.index]
    opens = prices["open"].loc[result.index]
    # 252-day closing high and close as known when the exit order was decided.
    high = prices["close"].rolling(252, min_periods=1).max().shift(1).loc[result.index]
    prior = prices["close"].shift(1).loc[result.index]
    invested = result["position"] >= 0.5
    previous = invested.shift(1, fill_value=False)
    reentries = result.index[invested & ~previous]
    rows = []
    for date in result.index[~invested & previous]:
        later = reentries[reentries > date]
        back = later[0] if len(later) else None
        end = back if back is not None else result.index[-1]
        price = opens.loc[date]
        # Prices seen while out: closes before the re-entry day, then the re-entry fill.
        if back is None:
            seen = close.loc[date:]
        else:
            seen = pd.concat([close.loc[date:back].iloc[:-1], opens.loc[[back]]])
        rows.append({
            "exit": date,
            "drawdown_from_high_at_exit": prior.loc[date] / high.loc[date] - 1,
            "reentry": back,
            "days_out": close.index.get_loc(end) - close.index.get_loc(date),
            "market_move_while_out": (opens.loc[back] if back is not None else close.iloc[-1]) / price - 1,
            "further_fall_while_out": min(seen.min() / price - 1, 0.0),
        })
    return pd.DataFrame(rows)


def diagnose(data, fee_rate, cash_rate, include_test=False, n_random=500,
             spread_bps=0.0, slippage_bps=0.0):
    periods = {k: v for k, v in PERIODS.items() if include_test or k != "test"}
    start = PERIODS["development"][0]
    last = None if include_test else PERIODS["validation"][1]
    tables = {name: [] for name in
              ("benchmarks", "components", "opportunity", "episodes", "exits")}
    for ticker, full in data.items():
        prices = full.loc[:last]
        info = {"asset": ticker, "asset_class": ASSET_CLASS.get(ticker, "other")}
        runs = {}
        for bits in range(8):
            on = frozenset(f for i, f in enumerate(FACTORS) if bits >> i & 1)
            signal = signal_variant(prices, **{f: f in on for f in FACTORS})
            runs[on] = backtest(
                prices, signal, start, fee_rate, cash_rate, spread_bps, slippage_bps
            )
        live, hold = runs[frozenset(FACTORS)], runs[frozenset()]
        live_signal = signal_variant(prices)
        # Exposure known at the time: the average of the rule's own past targets.
        past = live_signal.loc[start:].expanding().mean().reindex(prices.index).fillna(0.0)
        causal = backtest(
            prices, past, start, fee_rate, cash_rate, spread_bps, slippage_bps
        )
        development_start, development_end = PERIODS["development"]
        development_positions = live.loc[
            development_start:development_end, "position"
        ].abs()
        if len(development_positions) < 120 or not np.isfinite(
            development_positions.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{ticker}: at least 120 valid development-period observations "
                "are required for the exposure-matched benchmark"
            )
        development_exposure = float(development_positions.mean())

        for period, (first, end) in periods.items():
            part = {k: v.loc[first:end] for k, v in runs.items()}
            strategy, market = part[frozenset(FACTORS)], part[frozenset()]
            if len(strategy) < 120:
                continue
            key = {
                **info,
                "period": period,
                "commission_bps": fee_rate * 10000,
                "spread_bps": spread_bps,
                "slippage_bps": slippage_bps,
                "cash_rate": cash_rate,
                "fill": "next_open",
            }
            comparisons = {
                "strategy": strategy,
                "buy_hold": market,
                "cash": backtest(
                    prices.loc[:end], 0.0, first, fee_rate, cash_rate,
                    spread_bps, slippage_bps,
                ),
                "development_exposure_matched": backtest(
                    prices.loc[:end], development_exposure, first, fee_rate, cash_rate,
                    spread_bps, slippage_bps,
                ),
                "past_exposure_only": causal.loc[first:end],
            }
            for name, result in comparisons.items():
                row = {**key, "benchmark": name, **metrics(result, cash_rate)}
                if name == "development_exposure_matched":
                    row["target_exposure"] = development_exposure
                if name == "cash":
                    row.update({
                        "strategy_sharpe_minus_this": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    })
                elif name != "strategy":
                    strategy_excess = strategy["strategy_return"] - cash_rate / 252
                    benchmark_excess = result["strategy_return"] - cash_rate / 252
                    if strategy_excess.std() == 0.0 or benchmark_excess.std() == 0.0:
                        row.update({
                            "strategy_sharpe_minus_this": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                        })
                    else:
                        diff, low, high = sharpe_diff_ci(
                            strategy_excess, benchmark_excess, n_boot=1000)
                        row.update({
                            "strategy_sharpe_minus_this": diff,
                            "ci_low": low,
                            "ci_high": high,
                        })
                tables["benchmarks"].append(row)
            random = random_timing_test(
                strategy.assign(equity=(1 + strategy["strategy_return"]).cumprod()),
                fee_rate + (spread_bps / 2 + slippage_bps) / 10000,
                n=n_random, cash_rate=cash_rate)
            tables["benchmarks"][-len(comparisons)].update({
                "timing_p_value": random["p_value"], "drawdown_p_value": random["p_drawdown"]})

            measured = {on: metrics(result, cash_rate) for on, result in part.items()}
            for metric in ("cagr", "sharpe", "max_drawdown", "mean_exposure"):
                values = {on: m[metric] for on, m in measured.items()}
                tables["components"].append({
                    **key, "metric": metric, "buy_hold": values[frozenset()],
                    **shapley(values), "live_rule": values[frozenset(FACTORS)],
                })
            state = market_regime(prices["close"]).loc[strategy.index]
            tables["opportunity"].append(
                {**key, "market_state": "all", **opportunity_cost(strategy)})
            for label, chunk in strategy.groupby(state):
                tables["opportunity"].append(
                    {**key, "market_state": label, **opportunity_cost(chunk)})
            vote = part[frozenset({"trend"})]
            for name, table in (("episodes", episodes(prices, strategy, vote)),
                                ("exits", exits(prices, vote))):
                tables[name].extend({**key, **row} for row in table.to_dict("records"))
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def summarize_exits(table):
    if table.empty:
        return table
    table = table.assign(
        pullback=np.where(table["drawdown_from_high_at_exit"] > DRAWDOWN_EPISODE,
                          "under_10pct", "10pct_or_more"),
        market_higher_after=table["market_move_while_out"] > 0)
    return table.groupby(["period", "asset_class", "pullback"]).agg(
        exits=("exit", "size"), share_market_higher_after=("market_higher_after", "mean"),
        median_move_while_out=("market_move_while_out", "median"),
        median_further_fall=("further_fall_while_out", "median"),
        median_days_out=("days_out", "median")).reset_index()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose trend-rule opportunity cost.")
    parser.add_argument("tickers", nargs="*", default=list(config.LIVE_TICKERS))
    parser.add_argument("--csv-dir")
    parser.add_argument("--include-test", action="store_true",
                        help="also score 2022 onwards; this is not an untouched holdout")
    parser.add_argument("--save-prices", action="store_true",
                        help="also write the prices used, so the run can be reproduced")
    parser.add_argument("--fee-rate", type=float, default=config.FEE_RATE)
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE)
    parser.add_argument("--spread-bps", type=float, default=2.0,
                        help="quoted spread assumption (charged half per side)")
    parser.add_argument("--slippage-bps", type=float, default=2.0,
                        help="adverse slippage per side")
    parser.add_argument("--output", default=str(config.BASE_DIR / "results" / "trend_diagnostics"))
    args = parser.parse_args(argv)
    data = load(args.tickers or config.LIVE_TICKERS, args.csv_dir)
    if not data:
        print("No price data, nothing to report.")
        return 1
    tables = diagnose(
        data, args.fee_rate, args.cash_rate, args.include_test,
        spread_bps=args.spread_bps, slippage_bps=args.slippage_bps,
    )
    tables["exit_summary"] = summarize_exits(tables["exits"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.save_prices:
        (output / "prices").mkdir(exist_ok=True)
        last = None if args.include_test else PERIODS["validation"][1]
        for ticker, frame in data.items():
            frame.loc[:last].to_csv(output / "prices" / f"{ticker}.csv", index_label="date")
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    bench = tables["benchmarks"]
    print("\nSharpe by asset class (mean over assets)")
    print(bench.pivot_table(index=["period", "asset_class"], columns="benchmark",
                            values="sharpe").round(2).to_string())
    print("\nEffect of each part on CAGR, Sharpe, max drawdown and exposure (mean over assets)")
    print(tables["components"].groupby(["period", "metric"])[
        ["buy_hold", *FACTORS, "live_rule"]].mean().round(3).to_string())
    print(f"\nTables written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
