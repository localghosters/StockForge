"""Turn target weights into amounts and share counts for your capital and holdings.

    python stockforge.py rebalance --capital 1000000
    python stockforge.py rebalance --capital 1000000 --holdings holdings.csv
    python stockforge.py rebalance --holdings holdings.csv --cash 50000

Reads the latest targets and last closes from results/signals_log.csv (no network). The
optional holdings file has one `TICKER,shares` per line (a header line is fine). The plan uses
whole shares, ignores trades smaller than --min-trade of your capital, and estimates the cost.

Prices are the last logged close, so real fills will differ. One currency is assumed for every
ticker. It places no orders: you decide what to do. Not financial advice.
"""

import secretshield

import argparse
import io
import math
from datetime import date
from pathlib import Path

import pandas as pd

import config
from live.log import read_latest

LOG = config.BASE_DIR / "results" / "signals_log.csv"


def parse_holdings(text):
    """{TICKER: shares} from lines of `TICKER,shares` (blank lines and a header are ignored)."""
    out = {}
    for line in io.StringIO(text or ""):
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        try:
            shares = float(parts[1])
            if math.isfinite(shares) and shares >= 0:
                out[parts[0].upper()] = shares
        except ValueError:
            continue                                   # header or junk
    return out


def plan_rebalance(targets, capital=None, holdings=None, cash=0.0, fee_rate=0.001, min_trade_frac=0.005,
                   today=None):
    """Plan the trades that move `holdings` to `targets`.

    targets: DataFrame with ticker, close, weight (and optionally last_date).
    capital: total portfolio value including cash. If omitted it is the value of `holdings` plus `cash`.
    Returns {"table", "summary", "warnings"}.
    """
    t = targets.set_index("ticker")
    if "close" not in t.columns or "weight" not in t.columns:
        raise ValueError("targets need ticker, close and weight columns")
    if not (t["close"].map(lambda x: math.isfinite(float(x)) and float(x) > 0)).all():
        raise ValueError("all target prices must be finite and positive")
    if not (t["weight"].map(lambda x: math.isfinite(float(x)) and 0 <= float(x) <= 1)).all():
        raise ValueError("target weights must be finite values from 0 to 1")
    if float(t["weight"].sum()) > 1.0 + 1e-12:
        raise ValueError("target weights cannot sum to more than 1")
    if not math.isfinite(float(cash)) or float(cash) < 0:
        raise ValueError("cash must be finite and non-negative")
    if not math.isfinite(float(fee_rate)) or float(fee_rate) < 0:
        raise ValueError("fee_rate must be finite and non-negative")
    if not math.isfinite(float(min_trade_frac)) or float(min_trade_frac) < 0:
        raise ValueError("min_trade must be finite and non-negative")
    holdings = {k.upper(): float(v) for k, v in (holdings or {}).items()}
    if any(not math.isfinite(v) or v < 0 for v in holdings.values()):
        raise ValueError("holdings must contain finite, non-negative share counts")
    warnings = []
    held_value = sum(holdings[k] * t.loc[k, "close"] for k in holdings if k in t.index)
    if capital is None:
        if not holdings:
            raise ValueError("give a capital amount, or a holdings file")
        capital = held_value + cash
    if capital <= 0:
        raise ValueError("capital must be positive")
    for k in holdings:
        if k not in t.index and holdings[k]:
            warnings.append(f"{k} is in your holdings but not in the signal basket; it is not included in this plan")

    rows = []
    for ticker, r in t.iterrows():
        price, w = float(r["close"]), float(r["weight"])
        cur = holdings.get(ticker, 0.0)
        target_shares = math.floor(w * capital / price) if price > 0 else 0
        trade = target_shares - cur
        amount = trade * price
        action = "BUY" if trade > 0 else "SELL" if trade < 0 else "hold"
        if action != "hold" and abs(amount) < min_trade_frac * capital:
            action, trade, amount = "below min trade", 0.0, 0.0
        rows.append({"ticker": ticker, "close": price, "target_weight": w, "target_amount": w * capital,
                     "current_shares": cur, "current_weight": cur * price / capital,
                     "target_shares": target_shares, "trade_shares": trade, "trade_amount": amount,
                     "action": action})
    table = pd.DataFrame(rows)
    after = table["current_shares"] + table["trade_shares"]
    traded = table["trade_amount"].abs().sum()
    est_cost = traded * fee_rate
    invested_after = float((after * table["close"]).sum())
    summary = {"capital": float(capital), "invested_after": invested_after,
               "cash_after": float(capital - invested_after - est_cost), "est_cost": float(est_cost),
               "traded_amount": float(traded), "n_trades": int((table["action"].isin(["BUY", "SELL"])).sum())}

    if "last_date" in t.columns:
        today = today or date.today()
        oldest = min(pd.to_datetime(t["last_date"]).dt.date)
        if (today - oldest).days > 4:
            warnings.append(f"the oldest price in the plan is from {oldest}; run `signals` after the next close for fresh targets")
    return {"table": table, "summary": summary, "warnings": warnings}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn target weights into amounts and share counts.")
    ap.add_argument("--capital", type=float, default=None, help="total portfolio value including cash")
    ap.add_argument("--holdings", default=None, help="file with one TICKER,shares per line")
    ap.add_argument("--cash", type=float, default=0.0, help="cash on top of the holdings (when --capital is omitted)")
    ap.add_argument("--fee-rate", type=float, default=None, help="cost per unit traded (default: config.LIVE_FEE_RATE)")
    ap.add_argument("--min-trade", type=float, default=0.005, help="ignore trades smaller than this fraction of capital (default 0.005)")
    ap.add_argument("--log", default=None, help="signal log (default results/signals_log.csv)")
    ap.add_argument("--output", default=None, help="optional CSV path for the rebalance plan")
    a = ap.parse_args(argv)

    log = Path(a.log) if a.log else LOG
    if not log.exists():
        print(f"Cannot plan yet: no signal log at {log}. Run `python stockforge.py signals` after a market close first.")
        return 1
    targets = read_latest(log)
    if targets.empty:
        print("Cannot plan yet: the signal log has no usable rows.")
        return 1
    try:
        holdings = parse_holdings(Path(a.holdings).read_text()) if a.holdings else None
    except OSError as e:
        print(f"Cannot plan yet: could not read holdings file {a.holdings}: {e}")
        return 1
    fee = config.LIVE_FEE_RATE if a.fee_rate is None else a.fee_rate
    try:
        plan = plan_rebalance(targets, a.capital, holdings, a.cash, fee, a.min_trade)
    except ValueError as e:
        print(f"Cannot plan: {e}")
        return 1

    pd.set_option("display.width", 220)
    cols = ["ticker", "close", "target_weight", "current_shares", "target_shares", "trade_shares", "trade_amount", "action"]
    print(plan["table"][cols].round(4).to_string(index=False))
    s = plan["summary"]
    print(f"\nPortfolio value {s['capital']:,.0f} | invested after plan {s['invested_after']:,.0f} "
          f"({s['invested_after'] / s['capital']:.1%}) | cash after {s['cash_after']:,.0f}")
    print(f"{s['n_trades']} trade(s), {s['traded_amount']:,.0f} traded, estimated cost {s['est_cost']:,.0f} "
          f"at {fee:.2%} per unit traded")
    for w in plan["warnings"]:
        print(f"\nNote: {w}")
    print("\nPrices are the last logged close and fills will differ; one currency is assumed. "
          "No orders are placed. Not financial advice.")
    if a.output:
        try:
            output = Path(a.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            plan["table"].to_csv(output, index=False)
            print(f"\nPlan saved to {output}")
        except OSError as e:
            print(f"Could not save plan to {a.output}: {e}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
