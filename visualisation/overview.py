"""Data for the Backtest Overview tab.

Nothing is recalculated here: every value comes from the `run_pipeline` summary, so the
table matches the canonical evaluation engine and the CLI. No Streamlit, so it can be tested.
"""

import secretshield

import math

import pandas as pd

from portfolio.metric_formatting import format_metric

# column heading -> key in the run_pipeline summary
COLUMNS = {
    "Total Return": "total_return",
    "Buy & Hold Return": "buy_hold_return",
    "Sharpe Ratio": "sharpe",
    "Sortino Ratio": "sortino_ratio",
    "Calmar Ratio": "calmar_ratio",
    "Maximum Drawdown": "max_drawdown",
    "Buy & Hold Maximum Drawdown": "buy_hold_drawdown",
    "Annualized Volatility": "annualized_volatility",
    "Win Rate": "win_rate",
    "Profit Factor": "profit_factor",
    "Turnover": "turnover",
    "Average Holding Period": "average_holding_period",
}


def per_asset_table(tickers, out):
    """One row for every selected ticker, in selection order.

    A metric that is undefined, or a ticker whose backtest did not run, shows N/A, never zero.
    """
    rows = []
    for ticker in dict.fromkeys(tickers):
        summary = out[ticker]["summary"] if ticker in out else {}
        rows.append({"Ticker": ticker, **{
            column: format_metric(key, summary.get(key)) for column, key in COLUMNS.items()
        }})
    return pd.DataFrame(rows, columns=["Ticker", *COLUMNS])


def capital_allocation(out):
    """Invested and cash shares, as equal-weight averages over the backtested tickers.

    `average` uses each backtest's canonical `average_exposure`; `latest` uses the position
    on each ticker's last bar. Cash is what is not invested, as in the Monitoring tab.
    Returns None for both when there is nothing to average.
    """
    def split(values):
        values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        if not values:
            return {"invested": None, "cash": None}
        invested = sum(values) / len(values)
        return {"invested": invested, "cash": max(0.0, 1.0 - invested)}

    return {
        "average": split(o["summary"].get("average_exposure") for o in out.values()),
        "latest": split(abs(o["result"]["position"].iloc[-1]) for o in out.values()),
    }
