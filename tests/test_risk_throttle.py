# -*- coding: utf-8 -*-
"""
Risk throttle ve portfolio equity state testleri.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from src.portfolio_engine import PortfolioEngine
from src.portfolio_equity_state import (
    PortfolioEquityState,
    load_portfolio_equity_state,
    merge_portfolio_state_config,
    save_portfolio_equity_state,
)
from src.risk_engine import merge_risk_engine_config
from src.risk_throttle import compute_risk_throttle, merge_risk_throttle_config


def test_compute_risk_throttle_insufficient_history() -> None:
    r = compute_risk_throttle(
        equity_curve=None,
        recent_returns=None,
        config=merge_risk_throttle_config({"enabled": True}),
    )
    assert r["throttle_reason"] == "insufficient_history"
    assert float(r["throttle_multiplier"]) == 1.0


def test_compute_risk_throttle_drawdown_breach() -> None:
    ec = [100.0, 100.0, 100.0, 91.0]
    r = compute_risk_throttle(
        equity_curve=ec,
        recent_returns=[0.001],
        config=merge_risk_throttle_config(
            {"enabled": True, "max_drawdown_limit": 0.08, "drawdown_reduction_floor": 0.35}
        ),
    )
    assert r["throttle_reason"] == "drawdown_limit_breached"
    assert abs(float(r["throttle_multiplier"]) - 0.35) < 1e-9


def test_compute_risk_throttle_recent_returns_weak() -> None:
    ec = [100.0, 101.0]
    rr = [-0.01] * 5
    r = compute_risk_throttle(
        equity_curve=ec,
        recent_returns=rr,
        config=merge_risk_throttle_config({"enabled": True, "max_drawdown_limit": 0.99}),
    )
    assert r["throttle_reason"] == "recent_returns_weak"
    assert float(r["throttle_multiplier"]) >= 0.65


def test_allocate_capital_applies_throttle() -> None:
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 50.0,
                "rs_score": 0.2,
                "trend_strength": 0.8,
                "tier_reason": "a",
            },
        ]
    )
    tr = compute_risk_throttle(
        equity_curve=[100.0, 100.5],
        recent_returns=[0.0],
        config=merge_risk_throttle_config({"enabled": True, "max_drawdown_limit": 0.99}),
    )
    eng = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 1000.0,
            "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 5}),
            "risk_throttle": merge_risk_throttle_config({"enabled": True}),
            "throttle_result": tr,
        }
    )
    sel = eng.select_positions(df)
    out = eng.allocate_capital(sel)
    w = float(out["weight"].iloc[0])
    assert abs(w - 1.0) < 1e-9
    raw = float(out["raw_allocated_capital"].iloc[0])
    assert abs(raw - 1000.0 * w) < 1e-6
    alloc = float(out["allocated_capital"].iloc[0])
    m = float(tr["throttle_multiplier"])
    assert abs(alloc - raw * m) < 1e-6


def test_disabled_throttle_keeps_old_behavior() -> None:
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    eng = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 2}),
            "risk_throttle": merge_risk_throttle_config({"enabled": False}),
        }
    )
    sel = eng.select_positions(df)
    out = eng.allocate_capital(sel)
    assert abs(float(out.loc[out["ticker"] == "A", "allocated_capital"].iloc[0]) - 25.0) < 1e-6
    assert abs(float(out["throttle_multiplier"].iloc[0]) - 1.0) < 1e-9


def test_portfolio_equity_state_save_load() -> None:
    st = PortfolioEquityState(max_points=100)
    st.add_equity_point(100.0)
    st.add_trade_return(0.01)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.json"
        save_portfolio_equity_state(st, p)
        st2 = load_portfolio_equity_state(p)
        assert len(st2.equity_curve) == 1
        assert abs(st2.equity_curve[0] - 100.0) < 1e-9
        assert len(st2.trade_returns) == 1


def test_probation_not_affected_by_default() -> None:
    from src.daily_signal_generator import probation_throttle_multiplier

    p = {
        "risk_throttle": merge_risk_throttle_config({"enabled": True, "apply_to_tier2_probation": False}),
        "portfolio_state": merge_portfolio_state_config({"enabled": True}),
        "risk_throttle_snapshot": {"throttle_multiplier": 0.5},
    }
    assert probation_throttle_multiplier(p) == 1.0


def test_probation_affected_when_flag_true() -> None:
    from src.daily_signal_generator import probation_throttle_multiplier

    p = {
        "risk_throttle": merge_risk_throttle_config({"enabled": True, "apply_to_tier2_probation": True}),
        "portfolio_state": merge_portfolio_state_config({"enabled": True}),
        "risk_throttle_snapshot": {"throttle_multiplier": 0.5},
    }
    assert probation_throttle_multiplier(p) == 0.5
