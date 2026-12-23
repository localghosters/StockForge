import sqlite3

import pytest

from papertrading.store import PaperTradingStore


def test_paper_account_buy_sell_accounting_and_persistence(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account(
        "research",
        1000,
        strategy_config={"strategy": "test"},
        execution_assumptions={"fill": "next_open"},
    )

    buy = store.submit_order(account_id, "AAA", "buy", 10)
    store.fill_order(buy, 10, 100, timestamp="2024-01-02T12:00:00Z",
                     fee=0, idempotency_key="buy-1")

    sell = store.submit_order(account_id, "AAA", "sell", 4)
    store.fill_order(sell, 4, 110, timestamp="2024-01-03T12:00:00Z",
                     fee=1, idempotency_key="sell-1")

    account = store.get_account(account_id)
    position = store.get_positions(account_id)[0]
    assert account["cash"] == pytest.approx(439)
    assert position["quantity"] == pytest.approx(6)
    assert position["average_entry"] == pytest.approx(100)
    assert position["realised_pnl"] == pytest.approx(39)

    snapshot = store.snapshot(account_id, "2024-01-04T12:00:00Z", {"AAA": 120})
    assert snapshot["position_value"] == pytest.approx(720)
    assert snapshot["unrealised_pnl"] == pytest.approx(120)
    assert snapshot["equity"] == pytest.approx(1159)

    reloaded = PaperTradingStore(tmp_path / "paper.db")
    assert reloaded.get_account(account_id)["cash"] == pytest.approx(439)
    assert reloaded.get_positions(account_id)[0]["quantity"] == pytest.approx(6)
    assert len(reloaded.list_fills(account_id)) == 2


def test_paper_order_lifecycle_limit_stop_cancel_and_duplicate_fill(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account("lifecycle", 10000)

    limit = store.submit_order(
        account_id, "AAA", "buy", 5,
        order_type="limit", limit_price=99,
    )
    processed = store.process_pending_orders(account_id, {"AAA": 100}, "2024-01-02")
    assert processed == []
    assert store.get_order(limit)["state"] == "pending"

    processed = store.process_pending_orders(account_id, {"AAA": 98}, "2024-01-03")
    assert len(processed) == 1
    assert store.get_order(limit)["state"] == "filled"

    stop = store.submit_order(
        account_id, "BBB", "buy", 2,
        order_type="stop", stop_price=50,
    )
    processed = store.process_pending_orders(account_id, {"BBB": 51}, "2024-01-04")
    assert len(processed) == 1
    assert store.get_order(stop)["state"] == "filled"

    cancelled = store.submit_order(account_id, "CCC", "buy", 1)
    store.cancel_order(cancelled)
    with pytest.raises(ValueError, match="cannot cancel"):
        store.cancel_order(cancelled)


def test_pending_orders_use_persisted_execution_cost_and_liquidity_assumptions(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account(
        "execution",
        1000,
        execution_assumptions={
            "cost_model": {
                "commission_fixed": 2,
                "commission_percent": 0.01,
                "spread_bps": 20,
                "slippage_bps": 10,
            },
            "liquidity": {"max_participation": 0.5, "require_volume": True},
        },
    )
    order_id = store.submit_order(account_id, "AAA", "buy", 10)

    first = store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10.0, "volume": 10}},
        timestamp="2024-01-02T10:00:00Z",
    )
    order = store.get_order(order_id)
    position = store.get_positions(account_id, "AAA")[0]
    fill = store.list_fills(account_id)[0]
    assert order["state"] == "partially_filled"
    assert order["filled_quantity"] == pytest.approx(5)
    assert position["average_entry"] == pytest.approx(10.02)
    assert fill["fill_price"] == pytest.approx(10.02)
    assert fill["fee"] == pytest.approx(2.501)
    expected_cash = 1000 - 5 * 10.02 - 2.501
    assert store.get_account(account_id)["cash"] == pytest.approx(expected_cash)

    # Reprocessing the same market bar cannot consume the same volume twice.
    store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10.0, "volume": 10}},
        timestamp="2024-01-02T10:00:00Z",
    )
    assert store.get_order(order_id)["filled_quantity"] == pytest.approx(5)
    assert len(store.list_fills(account_id)) == 1

    store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10.0, "volume": 10}},
        timestamp="2024-01-03T10:00:00Z",
    )
    assert store.get_order(order_id)["state"] == "filled"
    assert store.get_order(order_id)["filled_quantity"] == pytest.approx(10)


def test_pending_order_insufficient_cash_and_missing_volume_reject(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account(
        "reject",
        100,
        execution_assumptions={
            "cost_model": {},
            "liquidity": {"max_participation": 0.5},
        },
    )
    expensive = store.submit_order(account_id, "AAA", "buy", 20)
    store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10, "volume": 100}},
        "2024-01-02",
    )
    assert store.get_order(expensive)["state"] == "rejected"
    assert store.get_order(expensive)["reason"] == "insufficient_cash"

    no_volume = store.submit_order(account_id, "BBB", "buy", 1)
    store.process_pending_orders(account_id, {"BBB": {"price": 10}}, "2024-01-03")
    assert store.get_order(no_volume)["state"] == "rejected"
    assert store.get_order(no_volume)["reason"] == "volume_unavailable"


def test_paper_orders_share_configured_symbol_liquidity_per_timestamp(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account(
        "shared-liquidity",
        10_000,
        execution_assumptions={
            "liquidity": {"max_participation": 0.5, "require_volume": True},
        },
    )
    first = store.submit_order(account_id, "AAA", "buy", 7)
    second = store.submit_order(account_id, "AAA", "buy", 7)
    store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10, "volume": 10}},
        "2024-01-02T10:00:00Z",
    )
    assert store.get_order(first)["filled_quantity"] == pytest.approx(5)
    assert store.get_order(second)["filled_quantity"] == pytest.approx(0)
    assert store.get_order(second)["state"] == "pending"

    store.process_pending_orders(
        account_id,
        {"AAA": {"price": 10, "volume": 10}},
        "2024-01-03T10:00:00Z",
    )
    fills = store.list_fills(account_id)
    latest_volume = sum(
        fill["quantity"] for fill in fills if fill["timestamp"] == "2024-01-03T10:00:00Z"
    )
    assert latest_volume == pytest.approx(5)
    assert store.get_order(first)["state"] == "filled"
    assert store.get_order(second)["filled_quantity"] == pytest.approx(3)


def test_paper_order_rejects_uncovered_sell_and_duplicate_fill(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account("validation", 1000)
    sell = store.submit_order(account_id, "AAA", "sell", 1)
    with pytest.raises(ValueError, match="uncovered"):
        store.fill_order(sell, 1, 100, idempotency_key="sell-1")

    buy = store.submit_order(account_id, "AAA", "buy", 2)
    store.fill_order(buy, 1, 100, idempotency_key="buy-part")
    assert store.get_order(buy)["state"] == "partially_filled"
    with pytest.raises(ValueError, match="duplicate"):
        store.fill_order(buy, 1, 100, idempotency_key="buy-part")
    with pytest.raises(ValueError, match="exceeds remaining"):
        store.fill_order(buy, 2, 100, idempotency_key="buy-too-much")
    store.fill_order(buy, 1, 101, idempotency_key="buy-rest")
    assert store.get_order(buy)["state"] == "filled"

    with pytest.raises(ValueError, match="cannot fill"):
        store.fill_order(buy, 1, 101, idempotency_key="filled-again")


def test_paper_short_account_can_open_and_cover_hand_calculation(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account("shorts", 1000, long_only=False)

    short = store.submit_order(account_id, "AAA", "sell", 10)
    store.fill_order(short, 10, 100, timestamp="2024-01-02", idempotency_key="short-open")
    cover = store.submit_order(account_id, "AAA", "buy", 5)
    store.fill_order(cover, 5, 90, timestamp="2024-01-03", idempotency_key="short-cover")

    position = store.get_positions(account_id)[0]
    account = store.get_account(account_id)
    assert position["quantity"] == pytest.approx(-5)
    assert position["average_entry"] == pytest.approx(100)
    assert position["realised_pnl"] == pytest.approx(50)
    assert account["cash"] == pytest.approx(1550)

    snapshot = store.snapshot(account_id, "2024-01-04", {"AAA": 110})
    assert snapshot["unrealised_pnl"] == pytest.approx(-50)
    assert snapshot["realised_pnl"] == pytest.approx(50)
    assert snapshot["equity"] == pytest.approx(1000)


def test_paper_realised_pnl_includes_entry_and_exit_fees(tmp_path):
    store = PaperTradingStore(tmp_path / "paper.db")
    account_id = store.create_account("fees", 2000)
    buy = store.submit_order(account_id, "AAA", "buy", 10)
    store.fill_order(buy, 10, 100, fee=2, idempotency_key="fee-buy")
    open_snapshot = store.snapshot(account_id, "2024-01-02", {"AAA": 100})
    assert open_snapshot["unrealised_pnl"] == pytest.approx(-2)

    sell = store.submit_order(account_id, "AAA", "sell", 10)
    store.fill_order(sell, 10, 110, fee=3, idempotency_key="fee-sell")
    closed = store.snapshot(account_id, "2024-01-03", {"AAA": 110})
    position = store.get_positions(account_id, symbol="AAA")[0]
    assert position["quantity"] == 0
    assert position["entry_fees"] == 0
    assert position["realised_pnl"] == pytest.approx(95)
    assert closed["realised_pnl"] == pytest.approx(95)
    assert closed["unrealised_pnl"] == pytest.approx(0)
    assert closed["equity"] == pytest.approx(2095)


def test_paper_store_migrates_existing_position_schema(tmp_path):
    database = tmp_path / "legacy-paper.db"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE paper_schema (version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO paper_schema VALUES (1)")
        conn.execute(
            "CREATE TABLE paper_positions ("
            "account_id INTEGER NOT NULL, symbol TEXT NOT NULL, quantity REAL NOT NULL, "
            "average_entry REAL NOT NULL, realised_pnl REAL NOT NULL, "
            "unrealised_pnl REAL NOT NULL, updated_at TEXT NOT NULL, "
            "PRIMARY KEY (account_id, symbol))"
        )

    PaperTradingStore(database)
    with sqlite3.connect(database) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(paper_positions)")}
        version = conn.execute("SELECT version FROM paper_schema").fetchone()[0]
    assert "entry_fees" in columns
    assert version == 2


def test_paper_cli_create_and_help(tmp_path, capsys):
    from papertrading.cli import main

    assert main(["--database", str(tmp_path / "paper.db"),
                 "create", "cli-account", "--cash", "2500"]) == 0
    output = capsys.readouterr().out
    assert '"name": "cli-account"' in output

    from stockforge import main as stockforge_main
    assert stockforge_main(["paper", "--help"]) == 0
