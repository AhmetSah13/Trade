# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

from src.shadow_tracker import ShadowTracker


def test_shadow_tracker_log_trade() -> None:
    tracker = ShadowTracker()
    tracker.log_trade("AAPL", "2026-03-24", expected_return=0.02)
    assert len(tracker.trades) == 1
    t = tracker.trades[0]
    assert t["ticker"] == "AAPL"
    assert t["status"] == "open"
    assert t["expected_return"] == 0.02


def test_shadow_tracker_close_trade_updates_open_trade() -> None:
    tracker = ShadowTracker()
    tracker.log_trade("MSFT", "2026-03-24")
    tracker.close_trade("MSFT", "2026-03-30", 0.015)
    t = tracker.trades[0]
    assert t["status"] == "closed"
    assert t["exit_date"] == "2026-03-30"
    assert t["realized_return"] == 0.015


def test_shadow_tracker_compute_metrics() -> None:
    trades = [
        {"ticker": "A", "status": "closed", "realized_return": 0.02},
        {"ticker": "B", "status": "closed", "realized_return": -0.01},
        {"ticker": "C", "status": "open", "realized_return": None},
    ]
    m = ShadowTracker.compute_metrics_from_trades(trades)
    assert m["total_trades"] == 3
    assert m["closed_trades"] == 2
    assert m["open_trades"] == 1
    assert abs(m["win_rate"] - 0.5) < 1e-12
    assert abs(m["avg_return"] - 0.005) < 1e-12


def test_shadow_tracker_expected_vs_realized_and_spread() -> None:
    tracker = ShadowTracker()
    tracker.trades = [
        {"ticker": "A", "status": "closed", "realized_return": 0.03, "expected_return": 0.02},
        {"ticker": "B", "status": "closed", "realized_return": 0.01, "expected_return": 0.01},
    ]
    m = tracker.compute_metrics()
    assert m["count"] == 2
    assert abs(m["avg_realized"] - 0.02) < 1e-12
    assert abs(m["avg_expected"] - 0.015) < 1e-12
    assert abs(m["alpha_spread"] - 0.005) < 1e-12


def test_shadow_tracker_missing_expected_handled() -> None:
    tracker = ShadowTracker()
    tracker.trades = [
        {"ticker": "A", "status": "closed", "realized_return": 0.03, "expected_return": None},
        {"ticker": "B", "status": "closed", "realized_return": 0.01},
    ]
    m = tracker.compute_metrics()
    assert m["count"] == 2
    assert abs(m["avg_realized"] - 0.02) < 1e-12
    assert m["avg_expected"] is None
    assert m["alpha_spread"] is None


def test_shadow_tracker_save_report_creates_json(tmp_path: Path) -> None:
    tracker = ShadowTracker()
    tracker.log_trade("NVDA", "2026-03-24")
    out = tmp_path / "reports" / "shadow_performance.json"
    tracker.save_report(out)
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["total_trades"] == 1
    assert "trades" in payload


def test_shadow_tracker_strategy_breakdown_separates_groups_and_metrics() -> None:
    tracker = ShadowTracker()
    tracker.trades = [
        {
            "ticker": "A",
            "status": "closed",
            "strategy_type": "pead",
            "realized_return": 0.04,
            "expected_return": 0.033,
        },
        {
            "ticker": "B",
            "status": "closed",
            "strategy_type": "pead",
            "realized_return": -0.01,
            "expected_return": 0.033,
        },
        {
            "ticker": "C",
            "status": "closed",
            "strategy_type": "breakout",
            "realized_return": 0.02,
            "expected_return": 0.015,
        },
        {
            "ticker": "D",
            "status": "open",
            "strategy_type": "breakout",
            "realized_return": None,
            "expected_return": 0.015,
        },
    ]
    out = tracker.compute_strategy_breakdown()
    assert set(out.keys()) == {"pead", "breakout"}
    pead = out["pead"]
    breakout = out["breakout"]

    assert pead["count"] == 2
    assert abs(pead["win_rate"] - 0.5) < 1e-12
    assert abs(pead["avg_realized"] - 0.015) < 1e-12
    assert abs(pead["avg_expected"] - 0.033) < 1e-12
    assert abs(pead["alpha_spread"] - (0.015 - 0.033)) < 1e-12

    assert breakout["count"] == 1
    assert abs(breakout["win_rate"] - 1.0) < 1e-12
    assert abs(breakout["avg_realized"] - 0.02) < 1e-12
    assert abs(breakout["avg_expected"] - 0.015) < 1e-12
    assert abs(breakout["alpha_spread"] - 0.005) < 1e-12
