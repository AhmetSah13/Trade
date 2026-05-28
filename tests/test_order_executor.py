"""
OrderExecutor birim testleri.
Gerçek broker çağrısı yapılmaz; simulated adapter kullanılır.
"""

import json
from datetime import date
from pathlib import Path

import pytest

from src.broker_adapter import BrokerAdapter, BrokerMode, reset_default_adapter
from src.order_executor import OrderExecutor


@pytest.fixture(autouse=True)
def reset_adapter():
    reset_default_adapter()
    yield
    reset_default_adapter()


@pytest.fixture
def tmp_dirs(tmp_path):
    plans_dir = tmp_path / "order_plans"
    fill_logs_dir = tmp_path / "fill_logs"
    plans_dir.mkdir()
    fill_logs_dir.mkdir()
    return plans_dir, fill_logs_dir


def _make_plan(plans_dir: Path, plan_date: date, tickers: list) -> Path:
    """Test için minimal order_plan JSON yazar."""
    orders = [
        {
            "idempotency_key": f"{t}_buy_{plan_date}",
            "ticker": t,
            "side": "buy",
            "target_notional": 1000.0,
            "quantity": None,
            "order_type": "market",
            "valid_for_date": plan_date.strftime("%Y-%m-%d"),
            "risk_tags": [],
            "signal_score": 5.0,
        }
        for t in tickers
    ]
    path = plans_dir / f"order_plan_{plan_date.strftime('%Y%m%d')}.json"
    path.write_text(json.dumps({"generated_at": str(plan_date), "orders": orders}), encoding="utf-8")
    return path


def test_dry_run_does_not_submit(tmp_dirs, monkeypatch):
    """dry_run=True iken emir gönderilmemeli."""
    plans_dir, fill_logs_dir = tmp_dirs
    plan_date = date(2024, 1, 15)
    _make_plan(plans_dir, plan_date, ["AAPL", "MSFT"])

    monkeypatch.setattr("src.order_executor.ORDER_PLANS_DIR", plans_dir)

    adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    executor = OrderExecutor(adapter=adapter, fill_logs_dir=fill_logs_dir, dry_run=True)
    records = executor.execute_plan(
        plan_date=plan_date,
        portfolio_value=10_000,
        price_map={"AAPL": 180.0, "MSFT": 370.0},
    )

    assert all(r.status == "dry_run" for r in records)
    assert len(adapter.get_order_log()) == 0


def test_kill_switch_blocks_all(tmp_dirs, monkeypatch):
    """Kill switch aktifken tüm emirler blocked olmalı."""
    plans_dir, fill_logs_dir = tmp_dirs
    plan_date = date(2024, 1, 15)
    _make_plan(plans_dir, plan_date, ["AAPL"])

    monkeypatch.setattr("src.order_executor.ORDER_PLANS_DIR", plans_dir)
    monkeypatch.setenv("TRADING_KILL_SWITCH", "true")

    adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    executor = OrderExecutor(adapter=adapter, fill_logs_dir=fill_logs_dir)
    records = executor.execute_plan(
        plan_date=plan_date,
        portfolio_value=10_000,
        price_map={"AAPL": 180.0},
    )

    assert all(r.status == "blocked" for r in records)
    assert all(r.block_reason == "kill_switch" for r in records)


def test_no_price_blocks_order(tmp_dirs, monkeypatch):
    """Fiyat haritasında olmayan ticker blocked olmalı."""
    plans_dir, fill_logs_dir = tmp_dirs
    plan_date = date(2024, 1, 15)
    _make_plan(plans_dir, plan_date, ["UNKNOWN"])

    monkeypatch.setattr("src.order_executor.ORDER_PLANS_DIR", plans_dir)

    adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    executor = OrderExecutor(adapter=adapter, fill_logs_dir=fill_logs_dir)
    records = executor.execute_plan(
        plan_date=plan_date,
        portfolio_value=10_000,
        price_map={},
    )

    assert records[0].status == "blocked"
    assert records[0].block_reason == "no_price"


def test_simulated_fill(tmp_dirs, monkeypatch):
    """Simulated adapter ile normal emir filled dönmeli."""
    plans_dir, fill_logs_dir = tmp_dirs
    plan_date = date(2024, 1, 15)
    _make_plan(plans_dir, plan_date, ["AAPL"])

    monkeypatch.setattr("src.order_executor.ORDER_PLANS_DIR", plans_dir)

    adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    executor = OrderExecutor(adapter=adapter, fill_logs_dir=fill_logs_dir)
    records = executor.execute_plan(
        plan_date=plan_date,
        portfolio_value=10_000,
        price_map={"AAPL": 180.0},
    )

    assert records[0].status == "filled"
    assert records[0].filled_quantity > 0


def test_fill_log_saved(tmp_dirs, monkeypatch):
    """Fill log JSON dosyası oluşturulmuş olmalı."""
    plans_dir, fill_logs_dir = tmp_dirs
    plan_date = date(2024, 1, 15)
    _make_plan(plans_dir, plan_date, ["AAPL"])

    monkeypatch.setattr("src.order_executor.ORDER_PLANS_DIR", plans_dir)

    adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    executor = OrderExecutor(adapter=adapter, fill_logs_dir=fill_logs_dir)
    executor.execute_plan(
        plan_date=plan_date,
        portfolio_value=10_000,
        price_map={"AAPL": 180.0},
    )

    log_file = fill_logs_dir / f"fill_log_{plan_date.strftime('%Y%m%d')}.json"
    assert log_file.exists()
    data = json.loads(log_file.read_text(encoding="utf-8"))
    assert "records" in data

