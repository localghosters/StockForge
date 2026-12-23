"""Paper-trading CLI commands using the existing StockForge entry point."""

import argparse
import json

from papertrading.store import PaperTradingStore


def _store(args):
    return PaperTradingStore(args.database) if getattr(args, "database", None) else PaperTradingStore()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Persistent simulated paper-trading accounts.")
    parser.add_argument("--database", default=None)
    sub = parser.add_subparsers(dest="action", required=True)

    create = sub.add_parser("create", help="create a paper account")
    create.add_argument("name")
    create.add_argument("--cash", type=float, required=True)
    create.add_argument("--allow-shorts", action="store_true")

    sub.add_parser("list", help="list paper accounts")

    balance = sub.add_parser("balance", help="show account balance and positions")
    balance.add_argument("account")

    order = sub.add_parser("order", help="submit a simulated order")
    order.add_argument("account")
    order.add_argument("side", choices=["buy", "sell"])
    order.add_argument("symbol")
    order.add_argument("quantity", type=float)
    order.add_argument("--type", dest="order_type", choices=["market", "limit", "stop"], default="market")
    order.add_argument("--limit-price", type=float)
    order.add_argument("--stop-price", type=float)

    cancel = sub.add_parser("cancel", help="cancel a pending paper order")
    cancel.add_argument("order_id", type=int)

    subfills = sub.add_parser("fills", help="show paper fill history")
    subfills.add_argument("account")

    equity = sub.add_parser("equity", help="show paper equity history")
    equity.add_argument("account")

    args = parser.parse_args(argv)
    store = _store(args)

    if args.action == "create":
        account_id = store.create_account(
            args.name,
            args.cash,
            long_only=not args.allow_shorts,
        )
        print(json.dumps({"id": account_id, "name": args.name, "cash": args.cash}, indent=2))
        return 0
    if args.action == "list":
        print(json.dumps(store.list_accounts(), indent=2, default=str))
        return 0
    if args.action in {"balance", "fills", "equity"}:
        try:
            account_id = int(args.account)
        except ValueError:
            matches = [row for row in store.list_accounts() if row["name"] == args.account]
            if not matches:
                parser.error(f"unknown paper account: {args.account}")
            account_id = matches[0]["id"]
    if args.action == "balance":
        account = store.get_account(account_id)
        snapshot = store.snapshot(account_id)
        print(json.dumps({
            "account": account,
            "snapshot": snapshot,
            "positions": store.get_positions(account_id),
        }, indent=2, default=str))
        return 0
    if args.action == "order":
        try:
            account_id = int(args.account)
        except ValueError:
            matches = [row for row in store.list_accounts() if row["name"] == args.account]
            if not matches:
                parser.error(f"unknown paper account: {args.account}")
            account_id = matches[0]["id"]
        order_id = store.submit_order(
            account_id,
            args.symbol,
            args.side,
            args.quantity,
            order_type=args.order_type,
            limit_price=args.limit_price,
            stop_price=args.stop_price,
        )
        print(json.dumps(store.get_order(order_id), indent=2, default=str))
        return 0
    if args.action == "cancel":
        print(json.dumps(store.cancel_order(args.order_id), indent=2, default=str))
        return 0
    if args.action == "fills":
        print(json.dumps(store.list_fills(account_id), indent=2, default=str))
        return 0
    if args.action == "equity":
        frame = store.equity_history(account_id)
        print(frame.to_json(orient="table", indent=2) if not frame.empty else "[]")
        return 0
    parser.error("unknown paper action")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
