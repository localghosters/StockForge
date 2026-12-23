"""SQLite persistence and accounting for paper-trading sessions."""

import json
import math
import sqlite3
from dataclasses import replace
from collections.abc import Mapping
from threading import RLock
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtesting.execution import ExecutionCostModel, LiquidityConstraints, simulate_order
from config import DB_PATH


SCHEMA_VERSION = 2
ORDER_STATES = {"pending", "partially_filled", "filled", "cancelled", "rejected", "expired"}


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, sort_keys=True, default=str)


class PaperTradingStore:
    _fill_lock = RLock()

    def __init__(self, db_path=None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.create_tables()

    def connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def create_tables(self):
        with self.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("CREATE TABLE IF NOT EXISTS paper_schema (version INTEGER PRIMARY KEY)")
            conn.execute(
                "INSERT OR IGNORE INTO paper_schema (version) VALUES (?)",
                (SCHEMA_VERSION,),
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    starting_cash REAL NOT NULL,
                    cash REAL NOT NULL,
                    long_only INTEGER NOT NULL DEFAULT 1,
                    strategy_config TEXT,
                    execution_assumptions TEXT,
                    created_at TEXT NOT NULL,
                    metadata TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_positions (
                    account_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    average_entry REAL NOT NULL,
                    entry_fees REAL NOT NULL DEFAULT 0,
                    realised_pnl REAL NOT NULL,
                    unrealised_pnl REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (account_id, symbol),
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    order_type TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    filled_quantity REAL NOT NULL DEFAULT 0,
                    limit_price REAL,
                    stop_price REAL,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    reason TEXT,
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id INTEGER NOT NULL,
                    account_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    fee REAL NOT NULL,
                    slippage REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    idempotency_key TEXT,
                    UNIQUE(order_id, idempotency_key),
                    FOREIGN KEY (order_id) REFERENCES paper_orders(id),
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL,
                    symbol TEXT,
                    kind TEXT NOT NULL,
                    amount REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT,
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_equity_history (
                    account_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    cash REAL NOT NULL,
                    position_value REAL NOT NULL,
                    equity REAL NOT NULL,
                    realised_pnl REAL NOT NULL,
                    unrealised_pnl REAL NOT NULL,
                    PRIMARY KEY (account_id, timestamp),
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    state TEXT NOT NULL,
                    FOREIGN KEY (account_id) REFERENCES paper_accounts(id)
                )
            """)
            position_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(paper_positions)")
            }
            if "entry_fees" not in position_columns:
                conn.execute(
                    "ALTER TABLE paper_positions ADD COLUMN entry_fees REAL NOT NULL DEFAULT 0"
                )
            conn.execute("DELETE FROM paper_schema")
            conn.execute(
                "INSERT INTO paper_schema (version) VALUES (?)",
                (SCHEMA_VERSION,),
            )

    def create_account(
        self,
        name,
        starting_cash,
        long_only=True,
        strategy_config=None,
        execution_assumptions=None,
        metadata=None,
    ):
        name = str(name).strip()
        if not name:
            raise ValueError("account name cannot be empty")
        if not math.isfinite(float(starting_cash)) or float(starting_cash) <= 0:
            raise ValueError("starting_cash must be finite and positive")
        now = _utc_now()
        with self.connect() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO paper_accounts
                    (name, starting_cash, cash, long_only, strategy_config,
                     execution_assumptions, created_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        float(starting_cash),
                        float(starting_cash),
                        1 if long_only else 0,
                        _json(strategy_config or {}),
                        _json(execution_assumptions or {}),
                        now,
                        _json(metadata or {}),
                    ),
                )
                account_id = cursor.lastrowid
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"paper account already exists: {name}") from exc
            conn.execute(
                "INSERT INTO paper_transactions (account_id, kind, amount, timestamp, metadata) "
                "VALUES (?, 'deposit', ?, ?, ?)",
                (account_id, float(starting_cash), now, _json({"source": "initial_cash"})),
            )
            conn.execute(
                "INSERT INTO paper_equity_history "
                "(account_id, timestamp, cash, position_value, equity, realised_pnl, unrealised_pnl) "
                "VALUES (?, ?, ?, 0, ?, 0, 0)",
                (account_id, now, float(starting_cash), float(starting_cash)),
            )
        return account_id

    def get_account(self, account_id):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_accounts WHERE id = ?",
                (account_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"unknown paper account: {account_id}")
        result = dict(row)
        result["strategy_config"] = json.loads(result["strategy_config"])
        result["execution_assumptions"] = json.loads(result["execution_assumptions"])
        result["metadata"] = json.loads(result["metadata"])
        return result

    def list_accounts(self):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, starting_cash, cash, long_only, created_at "
                "FROM paper_accounts ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def submit_order(
        self,
        account_id,
        symbol,
        side,
        quantity,
        order_type="market",
        limit_price=None,
        stop_price=None,
        expires_at=None,
    ):
        self.get_account(account_id)
        symbol = str(symbol).strip().upper()
        if not symbol:
            raise ValueError("symbol cannot be empty")
        if side not in {"buy", "sell"}:
            raise ValueError("side must be buy or sell")
        if order_type not in {"market", "limit", "stop"}:
            raise ValueError("order_type must be market, limit or stop")
        quantity = float(quantity)
        if not math.isfinite(quantity) or quantity <= 0:
            raise ValueError("quantity must be finite and positive")
        if order_type in {"limit", "stop"}:
            price = limit_price if order_type == "limit" else stop_price
            if price is None or not math.isfinite(float(price)) or float(price) <= 0:
                raise ValueError(f"{order_type}_price must be finite and positive")
        now = _utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO paper_orders
                (account_id, symbol, side, order_type, quantity, filled_quantity,
                 limit_price, stop_price, state, created_at, updated_at, expires_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    account_id,
                    symbol,
                    side,
                    order_type,
                    quantity,
                    float(limit_price) if limit_price is not None else None,
                    float(stop_price) if stop_price is not None else None,
                    now,
                    now,
                    expires_at,
                ),
            )
        return cursor.lastrowid

    def get_order(self, order_id):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM paper_orders WHERE id = ?", (order_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown paper order: {order_id}")
        return dict(row)

    def list_orders(self, account_id):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_orders WHERE account_id = ? ORDER BY id",
                (account_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def cancel_order(self, order_id):
        now = _utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                "UPDATE paper_orders SET state='cancelled', updated_at=?, reason='user_cancelled' "
                "WHERE id=? AND state IN ('pending', 'partially_filled')",
                (now, order_id),
            )
            if cursor.rowcount != 1:
                row = conn.execute(
                    "SELECT state FROM paper_orders WHERE id=?", (order_id,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"unknown paper order: {order_id}")
                raise ValueError(f"cannot cancel order in state {row['state']}")
        return self.get_order(order_id)

    def process_pending_orders(self, account_id, prices, timestamp=None):
        """Process eligible orders using persisted paper execution assumptions."""
        timestamp = timestamp or _utc_now()
        if not isinstance(prices, Mapping):
            raise ValueError("prices must be a mapping of symbol to price")
        account = self.get_account(account_id)
        assumptions = account["execution_assumptions"]
        if not isinstance(assumptions, Mapping):
            raise ValueError("execution_assumptions must be a mapping")
        cost_config = assumptions.get("cost_model", {})
        liquidity_config = assumptions.get("liquidity", {})
        if not isinstance(cost_config, Mapping) or not isinstance(liquidity_config, Mapping):
            raise ValueError("cost_model and liquidity assumptions must be mappings")
        try:
            cost_model = ExecutionCostModel(**cost_config)
            liquidity = LiquidityConstraints(**liquidity_config)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid paper execution assumptions") from exc
        orders = self.list_orders(account_id)
        processed = []
        for order in orders:
            if order["state"] not in {"pending", "partially_filled"}:
                continue
            if order["expires_at"] is not None and str(timestamp) >= str(order["expires_at"]):
                now = _utc_now()
                with self.connect() as conn:
                    conn.execute(
                        "UPDATE paper_orders SET state='expired', updated_at=?, reason='expired' "
                        "WHERE id=? AND state IN ('pending', 'partially_filled')",
                        (now, order["id"]),
                    )
                processed.append(self.get_order(order["id"]))
                continue
            symbol = order["symbol"]
            if symbol not in prices:
                continue
            quote = prices[symbol]
            try:
                if isinstance(quote, Mapping):
                    price = float(quote.get("price"))
                    volume = quote.get("volume")
                    if volume is not None:
                        volume = float(volume)
                else:
                    price = float(quote)
                    volume = None
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "simulated quotes must contain numeric prices and volumes"
                ) from exc
            if not math.isfinite(price) or price <= 0:
                raise ValueError("simulated prices must be finite and positive")
            if volume is not None and (not math.isfinite(volume) or volume < 0):
                raise ValueError("simulated volumes must be finite and nonnegative")
            key = f"process:{order['id']}:{timestamp}"
            with self.connect() as conn:
                existing = conn.execute(
                    "SELECT 1 FROM paper_fills WHERE order_id=? AND idempotency_key=?",
                    (order["id"], key),
                ).fetchone()
            if existing is not None:
                continue
            remaining = float(order["quantity"]) - float(order["filled_quantity"])
            order_liquidity = liquidity
            if volume is not None:
                used_volume = float(
                    self._filled_volume(account_id, symbol, timestamp)
                )
                remaining_capacity = max(
                    0.0, float(volume) * liquidity.max_participation - used_volume
                )
                if remaining_capacity <= 0:
                    continue
                participation = (
                    min(1.0, remaining_capacity / float(volume))
                    if float(volume) > 0 else 0.0
                )
                order_liquidity = replace(liquidity, max_participation=participation)
            result = simulate_order(
                side=order["side"],
                order_type=order["order_type"],
                requested_quantity=remaining,
                reference_price=price,
                limit_price=order["limit_price"],
                stop_price=order["stop_price"],
                available_volume=volume,
                liquidity=order_liquidity,
                cost_model=cost_model,
                order_timestamp=timestamp,
            )
            if result["reason"] in {"limit_not_reached", "stop_not_reached"}:
                continue
            if result["reason"] == "no_liquidity":
                continue
            if result["simulated_fill_quantity"] > 0:
                commission = result["commission_cost"]
                slip = abs(float(result["fill_price"]) - price)
                try:
                    updated = self.fill_order(
                        order["id"],
                        result["simulated_fill_quantity"],
                        price,
                        timestamp=timestamp,
                        fee=commission,
                        slippage=slip,
                        idempotency_key=key,
                    )
                except ValueError as exc:
                    if str(exc) != "insufficient cash for paper fill":
                        raise
                    self._reject_order(order["id"], "insufficient_cash", timestamp)
                    processed.append(self.get_order(order["id"]))
                    continue
                processed.append(updated)
            else:
                self._reject_order(order["id"], result["reason"] or "execution_rejected", timestamp)
                processed.append(self.get_order(order["id"]))
        return processed

    def _filled_volume(self, account_id, symbol, timestamp):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(quantity), 0) FROM paper_fills "
                "WHERE account_id=? AND symbol=? AND timestamp=?",
                (account_id, symbol, timestamp),
            ).fetchone()
        return float(row[0])

    def _reject_order(self, order_id, reason, timestamp):
        now = _utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                "UPDATE paper_orders SET state='rejected', updated_at=?, reason=? "
                "WHERE id=? AND state IN ('pending', 'partially_filled')",
                (now, reason, order_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("order state changed before rejection")

    def _fill_order_unlocked(
        self,
        order_id,
        quantity,
        fill_price,
        timestamp=None,
        fee=0.0,
        slippage=0.0,
        idempotency_key=None,
    ):
        quantity = float(quantity)
        fill_price = float(fill_price)
        fee = float(fee)
        slippage = float(slippage)
        if not math.isfinite(quantity) or quantity <= 0:
            raise ValueError("fill quantity must be finite and positive")
        if not math.isfinite(fill_price) or fill_price <= 0:
            raise ValueError("fill price must be finite and positive")
        if not math.isfinite(fee) or fee < 0 or not math.isfinite(slippage) or slippage < 0:
            raise ValueError("fee and slippage must be finite and nonnegative")
        timestamp = timestamp or _utc_now()
        now = _utc_now()
        if idempotency_key is None:
            idempotency_key = f"{order_id}:{timestamp}:{quantity}:{fill_price}"

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            order_row = conn.execute(
                "SELECT * FROM paper_orders WHERE id=?", (order_id,)
            ).fetchone()
            if order_row is None:
                raise ValueError(f"unknown paper order: {order_id}")
            order = dict(order_row)
            if order["state"] not in {"pending", "partially_filled"}:
                raise ValueError(f"cannot fill order in state {order['state']}")
            remaining = float(order["quantity"]) - float(order["filled_quantity"])
            if quantity > remaining + 1e-12:
                raise ValueError("fill quantity exceeds remaining order quantity")

            account_row = conn.execute(
                "SELECT * FROM paper_accounts WHERE id=?", (order["account_id"],)
            ).fetchone()
            if account_row is None:
                raise ValueError(f"unknown paper account: {order['account_id']}")
            account = dict(account_row)
            position_row = conn.execute(
                "SELECT * FROM paper_positions WHERE account_id=? AND symbol=?",
                (order["account_id"], order["symbol"]),
            ).fetchone()
            position = dict(position_row) if position_row else {
                "quantity": 0.0,
                "average_entry": 0.0,
                "entry_fees": 0.0,
                "realised_pnl": 0.0,
            }
            symbol = order["symbol"]
            old_quantity = float(position["quantity"])
            old_average = float(position["average_entry"])
            old_entry_fees = float(position.get("entry_fees", 0.0))
            real_pnl = float(position["realised_pnl"])

            effective_price = fill_price + slippage if order["side"] == "buy" else fill_price - slippage
            if effective_price <= 0 or not math.isfinite(effective_price):
                raise ValueError("slippage produces an invalid fill price")
            if order["side"] == "buy":
                notional = quantity * effective_price
                if notional + fee > float(account["cash"]) + 1e-12:
                    raise ValueError("insufficient cash for paper fill")
                if old_quantity < 0:
                    covered = min(quantity, -old_quantity)
                    allocated_entry_fees = old_entry_fees * covered / -old_quantity
                    closing_fee = fee * covered / quantity
                    real_pnl += (
                        (old_average - effective_price) * covered
                        - allocated_entry_fees - closing_fee
                    )
                    new_quantity = old_quantity + quantity
                    if new_quantity > 0:
                        new_average = effective_price
                        new_entry_fees = fee - closing_fee
                    elif new_quantity < 0:
                        new_average = old_average
                        new_entry_fees = old_entry_fees - allocated_entry_fees
                    else:
                        new_average = 0.0
                        new_entry_fees = 0.0
                else:
                    new_quantity = old_quantity + quantity
                    new_average = (
                        (old_quantity * old_average + quantity * effective_price) / new_quantity
                        if new_quantity > 0 else 0.0
                    )
                    new_entry_fees = old_entry_fees + fee
                new_cash = float(account["cash"]) - notional - fee
            else:
                if account["long_only"] and quantity > old_quantity + 1e-12:
                    raise ValueError("long-only paper account cannot sell an uncovered position")
                if old_quantity > 0:
                    sold = min(quantity, old_quantity)
                    allocated_entry_fees = old_entry_fees * sold / old_quantity
                    closing_fee = fee * sold / quantity
                    real_pnl += (
                        (effective_price - old_average) * sold
                        - allocated_entry_fees - closing_fee
                    )
                    new_quantity = old_quantity - quantity
                    if new_quantity < 0:
                        new_average = effective_price
                        new_entry_fees = fee - closing_fee
                    elif new_quantity > 0:
                        new_average = old_average
                        new_entry_fees = old_entry_fees - allocated_entry_fees
                    else:
                        new_average = 0.0
                        new_entry_fees = 0.0
                elif old_quantity == 0:
                    if account["long_only"]:
                        raise ValueError("long-only paper account cannot open a short position")
                    new_quantity = -quantity
                    new_average = effective_price
                    new_entry_fees = fee
                else:
                    new_quantity = old_quantity - quantity
                    new_average = (
                        (abs(old_quantity) * old_average + quantity * effective_price) / abs(new_quantity)
                    )
                    new_entry_fees = old_entry_fees + fee
                new_cash = float(account["cash"]) + quantity * effective_price - fee

            filled_total = float(order["filled_quantity"]) + quantity
            state = "filled" if filled_total >= float(order["quantity"]) - 1e-12 else "partially_filled"
            try:
                conn.execute(
                    """
                    INSERT INTO paper_fills
                    (order_id, account_id, symbol, side, quantity, fill_price, fee, slippage, timestamp, idempotency_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id, order["account_id"], symbol, order["side"], quantity,
                        effective_price, fee, slippage, timestamp, idempotency_key,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("duplicate paper fill idempotency key") from exc
            conn.execute(
                "UPDATE paper_accounts SET cash=? WHERE id=?",
                (new_cash, order["account_id"]),
            )
            conn.execute(
                """
                INSERT INTO paper_positions
                (account_id, symbol, quantity, average_entry, entry_fees, realised_pnl,
                 unrealised_pnl, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(account_id, symbol) DO UPDATE SET
                    quantity=excluded.quantity,
                    average_entry=excluded.average_entry,
                    entry_fees=excluded.entry_fees,
                    realised_pnl=excluded.realised_pnl,
                    unrealised_pnl=excluded.unrealised_pnl,
                    updated_at=excluded.updated_at
                """,
                (
                    order["account_id"],
                    symbol,
                    new_quantity,
                    new_average,
                    new_entry_fees,
                    real_pnl,
                    now,
                ),
            )
            conn.execute(
                "UPDATE paper_orders SET filled_quantity=?, state=?, updated_at=? "
                "WHERE id=? AND state IN ('pending', 'partially_filled')",
                (filled_total, state, now, order_id),
            )
            conn.execute(
                "INSERT INTO paper_transactions "
                "(account_id, symbol, kind, amount, timestamp, metadata) "
                "VALUES (?, ?, 'fill', ?, ?, ?)",
                (
                    order["account_id"],
                    symbol,
                    quantity * effective_price,
                    timestamp,
                    _json({"side": order["side"], "fee": fee, "slippage": slippage}),
                ),
            )
        self.snapshot(order["account_id"], timestamp, {symbol: effective_price})
        return self.get_order(order_id)

    def fill_order(
        self,
        order_id,
        quantity,
        fill_price,
        timestamp=None,
        fee=0.0,
        slippage=0.0,
        idempotency_key=None,
    ):
        with PaperTradingStore._fill_lock:
            return self._fill_order_unlocked(
                order_id,
                quantity,
                fill_price,
                timestamp,
                fee,
                slippage,
                idempotency_key,
            )

    def get_positions(self, account_id, symbol=None):
        with self.connect() as conn:
            if symbol is None:
                rows = conn.execute(
                    "SELECT * FROM paper_positions WHERE account_id=? AND quantity<>0",
                    (account_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM paper_positions WHERE account_id=? AND symbol=?",
                    (account_id, symbol),
                ).fetchall()
        return [dict(row) for row in rows]

    def list_fills(self, account_id):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_fills WHERE account_id=? ORDER BY id",
                (account_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_transactions(self, account_id):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_transactions WHERE account_id=? ORDER BY id",
                (account_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def snapshot(self, account_id, timestamp=None, prices=None):
        timestamp = timestamp or _utc_now()
        account = self.get_account(account_id)
        with self.connect() as conn:
            position_rows = conn.execute(
                "SELECT * FROM paper_positions WHERE account_id=?",
                (account_id,),
            ).fetchall()
        all_positions = [dict(row) for row in position_rows]
        positions = [position for position in all_positions if float(position["quantity"]) != 0]
        position_value = 0.0
        unrealised = 0.0
        realised = sum(float(position["realised_pnl"]) for position in all_positions)
        prices = prices or {}
        for position in positions:
            symbol = position["symbol"]
            quantity = float(position["quantity"])
            if symbol in prices:
                mark = float(prices[symbol])
            else:
                mark = float(position["average_entry"])
            position_value += quantity * mark
            unrealised += (
                quantity * (mark - float(position["average_entry"]))
                - float(position.get("entry_fees", 0.0))
            )
        equity = float(account["cash"]) + position_value
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO paper_equity_history
                (account_id, timestamp, cash, position_value, equity, realised_pnl, unrealised_pnl)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    timestamp,
                    float(account["cash"]),
                    position_value,
                    equity,
                    realised,
                    unrealised,
                ),
            )
            conn.execute(
                "INSERT INTO paper_snapshots (account_id, timestamp, state) VALUES (?, ?, ?)",
                (
                    account_id,
                    timestamp,
                    _json({
                        "cash": float(account["cash"]),
                        "positions": positions,
                        "equity": equity,
                        "realised_pnl": realised,
                        "unrealised_pnl": unrealised,
                    }),
                ),
            )
        return {
            "timestamp": timestamp,
            "cash": float(account["cash"]),
            "position_value": position_value,
            "equity": equity,
            "realised_pnl": realised,
            "unrealised_pnl": unrealised,
        }

    def equity_history(self, account_id):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_equity_history WHERE account_id=? ORDER BY timestamp",
                (account_id,),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows]).set_index(
            "timestamp"
        ) if rows else pd.DataFrame(columns=[
            "timestamp", "cash", "position_value", "equity", "realised_pnl", "unrealised_pnl"
        ])
