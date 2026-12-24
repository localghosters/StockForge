"""How much capital does each strategy actually deploy, and why is the rest idle?

    python -m research.capital_utilization                       # config.TICKERS, downloads prices
    python -m research.capital_utilization SPY TLT DBC
    python -m research.capital_utilization --csv-dir my_prices   # <TICKER>.csv files, no network

Writes CSV tables to results/capital_utilization/. It only measures: no parameter is
changed or fitted. The single-asset engine holds `position` as a fraction of equity, so
cash = equity * (1 - |position|); no cash is reserved and nothing is pending between bars.

The "same exposure" benchmark holds the strategy's average exposure constantly, without
costs. It uses the full-period average, so it is a diagnostic, not a tradable rule.
"""

import secretshield

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
from backtesting.engine import run_backtest
from portfolio.backtest import backtest_portfolio
from portfolio.metrics import max_drawdown, sharpe_ratio, total_return
from portfolio.risk_controls import DrawdownControl
from strategies import trend_filter
from strategies.registry import STRATEGIES

DEFAULT_STRATEGIES = ["live_rule", "trend_filter", "regime_long", "sma_crossover"]


def utilization(result, cash_rate=0.0):
    """Exposure, cash and return statistics for one `run_backtest` result."""
    exposure = result["position"].abs()
    cash = result["equity"] * (1 - exposure).clip(lower=0)
    held = exposure[exposure > 1e-9]
    market = result["buy_hold"].pct_change().fillna(0.0)
    constant = exposure.mean()
    matched = (1 + constant * market + max(0.0, 1 - constant) * cash_rate / 252).cumprod()
    return {
        "mean_exposure": constant,
        "median_exposure": exposure.median(),
        "max_exposure": exposure.max(),
        "mean_idle": (1 - exposure).clip(lower=0).mean(),
        "mean_cash_balance": cash.mean(),
        "median_cash_balance": cash.median(),
        "time_in_market": (exposure > 1e-9).mean(),
        "mean_position_when_in": held.mean() if len(held) else 0.0,
        "median_position_when_in": held.median() if len(held) else 0.0,
        "strategy_return": total_return(result["equity"]),
        "buy_hold_return": total_return(result["buy_hold"]),
        "same_exposure_return": total_return(matched),
        "strategy_sharpe": sharpe_ratio(result["strategy_return"], cash_rate),
        "buy_hold_sharpe": sharpe_ratio(market, cash_rate),
        "strategy_max_dd": max_drawdown(result["equity"]),
        "buy_hold_max_dd": max_drawdown(result["buy_hold"]),
        "same_exposure_max_dd": max_drawdown(matched),
    }


def market_regime(close):
    """Descriptive label from the previous close: above or below its 200-day average."""
    average = close.rolling(200).mean()
    label = pd.Series(np.where(close > average, "above_200d", "below_200d"), index=close.index)
    return label.where(average.notna(), "warmup").shift(1)


def live_rule_idle_split(prices, start):
    """Split the live rule's idle capital into its causes (the three add up)."""
    votes = trend_filter.signal(prices, lookbacks=tuple(config.LIVE_LOOKBACKS))
    target = config.LIVE_VOL_TARGET or None
    scaled = trend_filter.signal(prices, lookbacks=tuple(config.LIVE_LOOKBACKS), target_vol=target)
    final = STRATEGIES["live_rule"](prices)["signal"]
    votes, scaled, final = (s.shift(1).fillna(0).loc[start:].mean() for s in (votes, scaled, final))
    return {
        "idle_from_trend_vote": 1 - votes,
        "idle_from_vol_target": votes - scaled,
        "idle_from_rebalance_band": scaled - final,
    }


def regime_long_activity(prices, start):
    """Share of days in each ADX/volatility regime; NEUTRAL, CRISIS and WARMUP hold cash."""
    regime = STRATEGIES["regime_long"](prices)["regime"].shift(1).loc[start:]
    return regime.value_counts(normalize=True).to_dict()


def analyse(data, start, strategies, fee_rate, cash_rate):
    rows, yearly, regimes, splits, activity = [], [], [], [], []
    for ticker, prices in data.items():
        splits.append({"asset": ticker, **live_rule_idle_split(prices, start)})
        activity.append({"asset": ticker, **regime_long_activity(prices, start)})
        labels = market_regime(prices["close"])
        for name in strategies:
            frame = STRATEGIES[name](prices).loc[start:]
            result = run_backtest(frame, config.INITIAL_CAPITAL, fee_rate,
                                  config.SHORT_BORROW_RATE, "next_open", cash_rate)
            key = {"asset": ticker, "strategy": name}
            rows.append({**key, **utilization(result, cash_rate)})
            exposure = result["position"].abs()
            for year, value in exposure.groupby(exposure.index.year).mean().items():
                yearly.append({**key, "year": year, "mean_exposure": value})
            for label, chunk in result.groupby(labels.reindex(result.index)):
                regimes.append({
                    **key, "regime": label, "days": len(chunk),
                    "mean_exposure": chunk["position"].abs().mean(),
                    "strategy_return": (1 + chunk["strategy_return"]).prod() - 1,
                    "market_return": (1 + chunk["return"].fillna(0)).prod() - 1,
                })
    return {
        "per_asset": pd.DataFrame(rows),
        "exposure_by_year": pd.DataFrame(yearly),
        "by_regime": pd.DataFrame(regimes),
        "live_rule_idle_split": pd.DataFrame(splits),
        "regime_long_days": pd.DataFrame(activity).fillna(0.0),
    }


def portfolio_utilization(data, start, fee_rate, cash_rate):
    """Basket-level exposure: the live 1/N rule, and equal weight with/without the guard."""
    signals = pd.DataFrame({t: STRATEGIES["live_rule"](p)["signal"].shift(1) for t, p in data.items()})
    live = signals.loc[start:].dropna().mean(axis=1)
    series = {"live_rule_1_over_N": live}
    returns = pd.DataFrame({t: p["close"] for t, p in data.items()}).dropna().pct_change()
    reduction = config.LIVE_DRAWDOWN_REDUCTION
    guard = DrawdownControl(reduction / 2, reduction, config.LIVE_DRAWDOWN_REACTIVATION,
                            config.LIVE_DRAWDOWN_REDUCED_EXPOSURE)
    for name, controls in (("equal_weight_with_guard", {"drawdown": guard}),
                           ("equal_weight_no_guard", {})):
        result = backtest_portfolio(returns, start=start, fee_rate=fee_rate,
                                    cash_rate=cash_rate, risk_controls=controls)
        series[name] = result["weights"].drop(columns="cash").sum(axis=1)
    summary = pd.DataFrame([{
        "portfolio": name, "mean_exposure": value.mean(), "median_exposure": value.median(),
        "max_exposure": value.max(), "mean_idle": 1 - value.mean(),
        "time_in_market": (value > 1e-9).mean(),
    } for name, value in series.items()])
    return summary, pd.DataFrame(series)


def load(tickers, csv_dir):
    data = {}
    for ticker in tickers:
        if csv_dir:
            path = Path(csv_dir) / f"{ticker}.csv"
            if not path.exists():
                print(f"skipping {ticker}: {path} not found")
                continue
            frame = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
        else:
            from data.fetch import download_prices
            frame = download_prices(ticker, config.START_DATE, config.END_DATE)
        if len(frame) < 300:
            print(f"skipping {ticker}: not enough data")
            continue
        data[ticker] = frame
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capital utilization by asset and strategy.")
    parser.add_argument("tickers", nargs="*", default=list(config.TICKERS))
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES, choices=list(STRATEGIES))
    parser.add_argument("--start", default=config.EVAL_START)
    parser.add_argument("--csv-dir", help="folder of <TICKER>.csv with date,open,high,low,close,volume")
    parser.add_argument("--fee-rate", type=float, default=config.FEE_RATE)
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE)
    parser.add_argument("--output", default=str(config.BASE_DIR / "results" / "capital_utilization"))
    args = parser.parse_args(argv)

    data = load(args.tickers or config.TICKERS, args.csv_dir)
    if not data:
        print("No price data, nothing to report.")
        return 1
    tables = analyse(data, args.start, args.strategies, args.fee_rate, args.cash_rate)
    tables["portfolio"], tables["portfolio_exposure_daily"] = portfolio_utilization(
        data, args.start, args.fee_rate, args.cash_rate)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=name == "portfolio_exposure_daily")
    pd.set_option("display.width", 250)
    for name in ("per_asset", "live_rule_idle_split", "regime_long_days", "portfolio"):
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")
    print(f"\nTables written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
