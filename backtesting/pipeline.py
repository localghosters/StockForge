"""Single entry point that turns a prices frame into everything the UI/CLI needs.

Pure pandas: no network, no database, no plotting. main.py and dashboard.py
can both call this so the numbers always agree.
"""

import secretshield

import numpy as np
import pandas as pd

import config
from portfolio.annualization import annualization, periods_per_year as bars_per_year
from data.evaluation import evaluation_profile
from data.markets import infer_market
from portfolio.metrics import max_drawdown, sharpe_ratio, summary, total_return
from portfolio.ratios import (
    alpha_t_statistic, deflated_sharpe_ratio, omega_ratio,
    probabilistic_sharpe_ratio, probability_of_backtest_overfitting,
    sharpe_t_statistic,
)
from strategies.registry import STRATEGIES
from portfolio.diagnostics import (
    trade_log, action_log, trade_stats, regime_table,
    strategy_contribution, yearly_table,
)
from strategies.selector import build_signal
from research.canonical_evaluation import EvaluationConfig, evaluate_strategy


def run_pipeline(*args, periods_per_year=252, **kwargs):
    """Run the pipeline; `periods_per_year` is the number of bars in a year."""
    with annualization(periods_per_year):
        return _run_pipeline(*args, **kwargs)


def _strategy_family_returns(prices, index):
    """Daily returns of every built-in strategy on the same prices.

    This is the family of trials used by the Probability of Backtest Overfitting and
    the Deflated Sharpe Ratio. Each signal is applied one bar later (next-bar
    execution) and costs are ignored; only the relative ranking of the candidates
    matters for these two ratios. Returns None when there are fewer than two candidates.
    """
    if not isinstance(prices, pd.DataFrame) or "close" not in prices or not len(prices):
        return None
    asset_returns = prices["close"].astype(float).pct_change(fill_method=None)
    columns = {}
    for name, make_signal in STRATEGIES.items():
        try:
            frame = make_signal(prices)
        except Exception:
            continue
        if not isinstance(frame, pd.DataFrame) or "signal" not in frame:
            continue
        signal = pd.to_numeric(frame["signal"], errors="coerce")
        signal = signal.reindex(prices.index).fillna(0.0)
        candidate = (signal.shift(1) * asset_returns).reindex(index).fillna(0.0)
        if np.isfinite(candidate.to_numpy()).all():
            columns[name] = candidate
    if len(columns) < 2:
        return None
    return pd.DataFrame(columns, index=index)


def _advanced_ratios(prices, result, cash_rate):
    """Omega, PSR, DSR, PBO and t-statistics for one backtest result."""
    annual = bars_per_year()
    returns = result["strategy_return"].iloc[1:].fillna(0.0)
    benchmark_returns = None
    if "buy_hold" in result:
        benchmark_returns = result["buy_hold"].pct_change(fill_method=None).reindex(
            returns.index
        )
    family = _strategy_family_returns(prices, result.index)
    trial_sharpes = []
    if family is not None:
        trial_sharpes = [
            sharpe_ratio(family[name], cash_rate) for name in family
        ]
    return {
        "omega_ratio": omega_ratio(
            returns, threshold=cash_rate, periods_per_year=annual
        ),
        "probabilistic_sharpe_ratio": probabilistic_sharpe_ratio(
            returns, benchmark_sharpe=0.0, rf=cash_rate, periods_per_year=annual
        ),
        "deflated_sharpe_ratio": deflated_sharpe_ratio(
            returns, trial_sharpes, rf=cash_rate, periods_per_year=annual
        ),
        "probability_of_backtest_overfitting": (
            probability_of_backtest_overfitting(family) if family is not None else None
        ),
        "sharpe_t_statistic": sharpe_t_statistic(
            returns, rf=cash_rate, periods_per_year=annual
        ),
        "alpha_t_statistic": (
            alpha_t_statistic(
                returns, benchmark_returns, rf=cash_rate, periods_per_year=annual
            ) if benchmark_returns is not None else None
        ),
    }


def _run_pipeline(prices, eval_start, capital, fee, borrow=0.0,
                 allow_short=False, strategy_params=None, fill="next_open",
                 strategies=None, cash_rate=0.0, gated=True, profit_stop=None,
                 execution_cost=None, liquidity=None, market=None, asset="asset",
                 benchmark_prices=None, benchmark_name=None):
    signals = build_signal(prices, strategies=strategies, allow_short=allow_short,
                           params=strategy_params, gated=gated)
    profile = evaluation_profile(
        market or infer_market(asset).market
    )
    canonical = evaluate_strategy(
        prices,
        market=profile.market,
        signal=signals["signal"],
        asset=asset,
        start=eval_start,
        config=EvaluationConfig(
            market=profile.market,
            currency=profile.currency,
            fill=fill,
            initial_capital=capital,
            fee_rate=fee,
            cash_rate=cash_rate,
            risk_free_rate=cash_rate,
            borrow_rate=borrow,
            allow_short=allow_short,
            periods_per_year=bars_per_year(),
        ),
        costs=execution_cost,
        liquidity=liquidity,
        profit_stop=profit_stop,
        benchmark_prices=benchmark_prices,
        benchmark_name=benchmark_name,
    )
    result = canonical["result"]
    extra_columns = [column for column in signals if column not in result.columns]
    if extra_columns:
        result[extra_columns] = signals.loc[result.index, extra_columns]
    trades = trade_log(result)
    stats = trade_stats(trades, result, fee)
    summary_metrics = summary(result, rf=cash_rate)
    ratios = _advanced_ratios(prices, result, cash_rate)
    summary_metrics.update({
        "sharpe": canonical["report"]["metrics"]["sharpe_ratio"],
        "cagr": canonical["report"]["metrics"]["cagr"],
        "annual_return": canonical["report"]["metrics"]["cagr"],
        "annualized_volatility": canonical["report"]["metrics"]["annualized_volatility"],
        "sharpe_ratio": canonical["report"]["metrics"]["sharpe_ratio"],
        "sortino_ratio": canonical["report"]["metrics"]["sortino_ratio"],
        "calmar_ratio": canonical["report"]["metrics"]["calmar_ratio"],
        "win_rate": canonical["report"]["metrics"]["win_rate"],
        "profit_factor": canonical["report"]["metrics"]["profit_factor"],
        "turnover": canonical["report"]["metrics"]["turnover"],
        "average_exposure": canonical["report"]["metrics"]["average_exposure"],
        "transaction_costs": canonical["report"]["metrics"]["transaction_costs"],
        "borrow_costs": canonical["report"]["metrics"]["borrow_costs"],
        "gross_total_return": canonical["report"]["metrics"]["gross_total_return"],
        "net_total_return": canonical["report"]["metrics"]["net_total_return"],
        "completed_trade_count": canonical["report"]["metrics"]["completed_trade_count"],
        "open_trade_count": canonical["report"]["metrics"]["open_trade_count"],
        "average_holding_period": canonical["report"]["metrics"]["average_holding_period"],
        "benchmark_relative_performance": canonical["report"]["metrics"][
            "benchmark_relative_performance"
        ],
        "omega_ratio": ratios["omega_ratio"],
        "probabilistic_sharpe_ratio": ratios["probabilistic_sharpe_ratio"],
        "deflated_sharpe_ratio": ratios["deflated_sharpe_ratio"],
        "probability_of_backtest_overfitting": ratios[
            "probability_of_backtest_overfitting"
        ],
        "sharpe_t_statistic": ratios["sharpe_t_statistic"],
        "alpha_t_statistic": ratios["alpha_t_statistic"],
        "canonical_report": canonical["report"],
    })
    return {
        "result": result,
        "trades": trades,
        "actions": action_log(result),
        "summary": summary_metrics,
        "stats": stats,
        "regimes": regime_table(result, fee),
        "contrib": strategy_contribution(result),
        "yearly": yearly_table(result),
    }


# ------------------------------------------------------------------ sweeps
# name -> ("strategy", strategy_name, kwarg) or ("config", CONFIG_ATTRIBUTE)
SWEEP_PARAMS = {
    "Breakout entry window": ("strategy", "trend_breakout", "entry_window"),
    "Breakout exit window": ("strategy", "trend_breakout", "exit_window"),
    "Mean-reversion RSI entry": ("strategy", "mean_reversion", "rsi_entry"),
    "Mean-reversion exit window": ("strategy", "mean_reversion", "exit_window"),
    "ADX trend threshold": ("config", "ADX_TREND"),
    "ADX range threshold": ("config", "ADX_RANGE"),
    "Volatility cap": ("config", "VOL_CAP"),
}

SWEEP_METRICS = {  # each takes (result, rf); only Sharpe uses the risk-free rate
    "Sharpe": lambda r, rf=0.0: sharpe_ratio(r["strategy_return"].fillna(0), rf),
    "Total return": lambda r, rf=0.0: total_return(r["equity"]),
    "Max drawdown": lambda r, rf=0.0: max_drawdown(r["equity"]),
}


def _apply(name, value, params):
    kind = SWEEP_PARAMS[name]
    if kind[0] == "strategy":
        params.setdefault(kind[1], {})[kind[2]] = value
    else:
        setattr(config, kind[1], value)


def sweep_grid(prices, eval_start, capital, fee, borrow, allow_short,
               x_name, x_values, y_name, y_values, metric="Sharpe",
               base_params=None, cash_rate=0.0):
    """Run one backtest per (x, y) pair. Returns a frame: rows = y, columns = x."""
    saved = {kind[1]: getattr(config, kind[1])
             for kind in SWEEP_PARAMS.values() if kind[0] == "config"}
    grid = pd.DataFrame(index=list(y_values), columns=list(x_values), dtype=float)
    try:
        for y in y_values:
            for x in x_values:
                params = {k: dict(v) for k, v in (base_params or {}).items()}
                _apply(x_name, x, params)
                _apply(y_name, y, params)
                out = run_pipeline(prices, eval_start, capital, fee, borrow,
                                   allow_short, params, cash_rate=cash_rate)
                grid.loc[y, x] = SWEEP_METRICS[metric](out["result"], cash_rate)
    finally:
        for attr, value in saved.items():
            setattr(config, attr, value)
    grid.index.name, grid.columns.name = y_name, x_name
    return grid
