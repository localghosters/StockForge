"""Chronological parameter research for the Donchian and RSI(2) baselines.

Run with ``python -m research.strategy_tuning``. Parameters are chosen only on
the training window and judged once on the later scorecard period.
"""

import argparse
from itertools import product

import pandas as pd

import config
from backtesting.engine import run_backtest
from data.universe import ETF_ASSETS
from optimisation.evaluation import build_signal_series
from portfolio.scorecard import sharpe
from research.scorecard import get_prices, run_scorecard


BASELINES = {
    "donchian_breakout": {"entry_window": 20, "exit_window": 10},
    "rsi2_mean_reversion": {"rsi_entry": 10, "exit_window": 5},
}


def candidate_parameters(strategy):
    """Return a small, predeclared candidate set including the current baseline."""
    if strategy == "donchian_breakout":
        candidates = [
            {"entry_window": entry, "exit_window": exit_}
            for entry, exit_ in product((10, 20, 30, 40, 55), (5, 10, 15))
            if exit_ < entry
        ]
    elif strategy == "rsi2_mean_reversion":
        candidates = [
            {"rsi_entry": entry, "exit_window": exit_}
            for entry, exit_ in product((5, 10, 15, 20), (3, 5, 7, 10))
        ]
    else:
        raise ValueError(f"unsupported tuning strategy {strategy!r}")
    return tuple(candidates)


def training_sharpe(prices_by_asset, strategy, params, start, end, fee, borrow, cash_rate):
    """Equal-weight training-period Sharpe, with each signal generated causally."""
    returns = []
    for asset, prices in prices_by_asset.items():
        window = prices.loc[:end]
        if window.empty:
            continue
        signal = build_signal_series(strategy, window, params)
        frame = window.loc[start:end].copy()
        if len(frame) < 120:
            continue
        frame["signal"] = signal.reindex(frame.index)
        result = run_backtest(
            frame,
            config.INITIAL_CAPITAL,
            fee,
            borrow,
            fill="next_open",
            cash_rate=cash_rate,
        )
        returns.append(result["strategy_return"].fillna(0.0))
    if not returns:
        return None
    return sharpe(pd.concat(returns, axis=1).mean(axis=1), cash_rate)


def select_parameters(prices_by_asset, strategy, start, end, fee, borrow, cash_rate=0.0):
    """Pick the best training Sharpe; ties prefer the established baseline."""
    baseline = BASELINES[strategy]
    candidates = candidate_parameters(strategy)
    if baseline not in candidates:
        candidates = (baseline, *candidates)
    scores = {
        tuple(sorted(params.items())): training_sharpe(
            prices_by_asset, strategy, params, start, end, fee, borrow, cash_rate
        )
        for params in candidates
    }
    valid = [(params, score) for params in candidates
             if (score := scores[tuple(sorted(params.items()))]) is not None]
    if not valid:
        raise ValueError(f"{strategy}: no candidates had enough training data")
    selected, selected_score = max(
        valid,
        key=lambda item: (item[1], item[0] == baseline),
    )
    return {
        "baseline": baseline,
        "selected": selected,
        "training_sharpe": float(selected_score),
        "candidate_scores": [
            {"params": params, "sharpe": scores[tuple(sorted(params.items()))]}
            for params in candidates
        ],
    }


def _wins_oos_baseline(candidate, baseline):
    """Require higher OOS Sharpe without worse luck or year-to-year consistency."""
    candidate_values, baseline_values = candidate["values"], baseline["values"]
    candidate_year_share = (
        candidate_values["years_good"] / candidate_values["years_total"]
        if candidate_values["years_total"] else 0.0
    )
    baseline_year_share = (
        baseline_values["years_good"] / baseline_values["years_total"]
        if baseline_values["years_total"] else 0.0
    )
    return bool(
        candidate_values["sharpe"] > baseline_values["sharpe"]
        and candidate_values["random_p"] <= baseline_values["random_p"]
        and candidate_year_share >= baseline_year_share
        and candidate_values["stressed_sharpe"] > 0
    )


def run_tuning(prices_by_asset, strategy, train_start, train_end, test_start,
               fee=None, borrow=None, cash_rate=None, extra_tickers=None):
    """Train candidate parameters chronologically and compare them on the later scorecard."""
    fee = config.FEE_RATE if fee is None else fee
    borrow = config.SHORT_BORROW_RATE if borrow is None else borrow
    cash_rate = config.CASH_RATE if cash_rate is None else cash_rate
    selection = select_parameters(
        prices_by_asset, strategy, train_start, train_end, fee, borrow, cash_rate
    )
    baseline = run_scorecard(
        strategy, start=test_start, fee=fee, borrow=borrow, cash_rate=cash_rate,
        extra_tickers=extra_tickers, strategy_params=selection["baseline"],
    )
    selected = run_scorecard(
        strategy, start=test_start, fee=fee, borrow=borrow, cash_rate=cash_rate,
        extra_tickers=extra_tickers, strategy_params=selection["selected"],
    )
    if baseline is None or selected is None:
        raise ValueError(f"{strategy}: no assets had enough out-of-sample data for the scorecard")
    selection["test_start"] = test_start
    selection["baseline_oos"] = baseline
    selection["selected_oos"] = selected
    selection["improved"] = _wins_oos_baseline(selected, baseline)
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Select Donchian/RSI parameters before a chronological scorecard test."
    )
    parser.add_argument("--train-start", default=config.START_DATE)
    parser.add_argument("--train-end", default="2011-12-31")
    parser.add_argument("--test-start", default=config.EVAL_START)
    parser.add_argument("--ticker", action="append", default=[],
                        help="additional asset to append to the default nine-ETF basket")
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE)
    args = parser.parse_args(argv)

    extras = list(dict.fromkeys(ticker.strip().upper() for ticker in args.ticker if ticker.strip()))
    tickers = list(dict.fromkeys([*ETF_ASSETS, *extras]))
    prices = {}
    for ticker in tickers:
        frame = get_prices(ticker)
        if not frame.empty:
            prices[ticker] = frame
    if not prices:
        raise SystemExit("No usable price history was downloaded.")

    for strategy in BASELINES:
        result = run_tuning(
            prices, strategy, args.train_start, args.train_end, args.test_start,
            cash_rate=args.cash_rate, extra_tickers=extras,
        )
        selected = result["selected"]
        baseline_metrics = result["baseline_oos"]["values"]
        selected_metrics = result["selected_oos"]["values"]
        print(f"\n{strategy}: train {args.train_start} through {args.train_end}")
        print(f"  baseline: {result['baseline']}")
        print(f"  training-selected candidate: {selected} (Sharpe {result['training_sharpe']:.3f})")
        print(f"  OOS Sharpe: {baseline_metrics['sharpe']:.3f} -> {selected_metrics['sharpe']:.3f}")
        print(f"  OOS random-timing p: {baseline_metrics['random_p']:.3f} -> "
              f"{selected_metrics['random_p']:.3f}")
        print(f"  OOS positive years: {baseline_metrics['years_good']}/{baseline_metrics['years_total']} -> "
              f"{selected_metrics['years_good']}/{selected_metrics['years_total']}")
        if result["improved"]:
            print("  Result: candidate meets the predeclared improvement checks.")
        else:
            print("  Result: keep the current baseline; no robust improvement established.")


if __name__ == "__main__":
    main()
