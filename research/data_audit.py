"""Audit price anomalies and measure what the validation change does to a backtest.

    python -m research.data_audit                    # download from Yahoo
    python -m research.data_audit --csv-dir folder   # <TICKER>.csv files

"before" is exact comparison (the old rule), "after" allows rounding-level differences.
Both use the same prices, dates, capital, costs and strategy.
"""

import argparse
from pathlib import Path

import pandas as pd

import config
from backtesting.pipeline import run_pipeline
from data import anomalies
from data.providers import DataProviderError
from data.validate import validate_prices
from strategies import trend_breakout

TICKERS = [*config.TICKERS, "AAPL", "MSFT", "HD", "PG", "JNJ", "BAC", "WMT", "ORCL", "CVX",
           "NVDA", "NFLX", "CRM"]
COLUMNS = ["open", "high", "low", "close", "volume"]


def fetch_unvalidated(ticker):
    import yfinance as yf

    frame = yf.download(ticker, start=config.START_DATE, auto_adjust=True, progress=False)
    if frame is None or frame.empty:
        raise DataProviderError(f"{ticker}: no data returned")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    return frame.rename(columns=str.lower)[COLUMNS]


def measure(frame, ticker):
    out = run_pipeline(frame, config.EVAL_START, config.INITIAL_CAPITAL, config.FEE_RATE,
                       config.SHORT_BORROW_RATE, allow_short=config.ALLOW_SHORT,
                       strategies=[trend_breakout], gated=False, asset=ticker)
    result, summary = out["result"], out["summary"]
    equity, hold = result["equity"], result["buy_hold"]
    return {"total_return": equity.iloc[-1] / equity.iloc[0] - 1,
            "cagr": summary["cagr"], "max_drawdown": (equity / equity.cummax() - 1).min(),
            "volatility": summary["annualized_volatility"], "sharpe": summary["sharpe_ratio"],
            "trades": summary["completed_trade_count"], "exposure": summary["average_exposure"],
            "buy_hold_return": hold.iloc[-1] / hold.iloc[0] - 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    parser.add_argument("--csv-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/data_audit"))
    args = parser.parse_args(argv)
    anomalies.clear()
    rows, failed = [], []
    for ticker in args.tickers:
        try:
            if args.csv_dir:
                frame = pd.read_csv(args.csv_dir / f"{ticker}.csv", parse_dates=["date"],
                                    index_col="date").loc[config.START_DATE:, COLUMNS]
            else:
                frame = fetch_unvalidated(ticker)
            strict, _ = validate_prices(frame, ticker, provider="strict-comparison", tolerance=0)
            after, _ = validate_prices(frame, ticker,
                                       provider="csv" if args.csv_dir else "yahoo")
            for label, data in (("before", strict), ("after", after)):
                rows.append({"ticker": ticker, "version": label, "rows": len(data),
                             **measure(data, ticker)})
        except (OSError, KeyError, ValueError, DataProviderError) as exc:
            failed.append(f"{ticker}: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    findings = anomalies.to_frame()
    findings[findings["provider"] != "strict-comparison"].to_csv(
        args.out / "anomalies.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out / "before_after.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    for message in failed:
        print(f"NOT AUDITED {message}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
