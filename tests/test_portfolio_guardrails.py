# -*- coding: utf-8 -*-
"""
Phase 3.6: Portfolio Guardrails birim testleri.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.portfolio_guardrails import (
    DECISION_ALLOW,
    DECISION_BLOCK,
    REASON_MAX_GROSS_EXPOSURE_EXCEEDED,
    REASON_MAX_POSITIONS_REACHED,
    REASON_MAX_SINGLE_POSITION_WEIGHT_EXCEEDED,
    REASON_MAX_UTILIZATION_EXCEEDED,
    REASON_OK,
    build_portfolio_state_from_open_positions,
    evaluate_candidate_trade_guardrails,
    evaluate_guardrails_for_candidates,
    load_guardrail_inputs,
    run_portfolio_guardrails,
)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_max_positions_guard_blocks_when_capacity_full() -> None:
    """max_positions dolu iken yeni aday BLOCK, sebep MAX_POSITIONS_REACHED."""
    state = {
        "open_positions_count": 5,
        "total_equity": 100_000.0,
        "cash_balance": 0.0,
        "gross_exposure": 100_000.0,
        "utilization_ratio": 1.0,
        "largest_position_weight": 0.2,
    }
    decision, reason, *_ = evaluate_candidate_trade_guardrails(
        candidate_ticker="NEW",
        candidate_signal_date=None,
        candidate_position_weight=0.2,
        candidate_entry_price_estimate=100.0,
        portfolio_state=state,
        open_positions_count=5,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )
    assert decision == DECISION_BLOCK
    assert reason == REASON_MAX_POSITIONS_REACHED


def test_max_utilization_guard_blocks_when_threshold_reached() -> None:
    """Mevcut utilization >= max_utilization_ratio ise BLOCK."""
    state = {
        "open_positions_count": 4,
        "total_equity": 100_000.0,
        "cash_balance": 20_000.0,
        "gross_exposure": 80_000.0,
        "utilization_ratio": 0.9,
        "largest_position_weight": 0.22,
    }
    decision, reason, *_ = evaluate_candidate_trade_guardrails(
        candidate_ticker="NEW",
        candidate_signal_date=None,
        candidate_position_weight=0.2,
        candidate_entry_price_estimate=100.0,
        portfolio_state=state,
        open_positions_count=4,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=0.85,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )
    assert decision == DECISION_BLOCK
    assert reason == REASON_MAX_UTILIZATION_EXCEEDED


def test_max_single_position_weight_guard_blocks_large_candidate() -> None:
    """Aday pozisyon ağırlığı max_single_position_weight aşarsa BLOCK."""
    state = {
        "open_positions_count": 1,
        "total_equity": 100_000.0,
        "cash_balance": 80_000.0,
        "gross_exposure": 20_000.0,
        "utilization_ratio": 0.2,
        "largest_position_weight": 0.2,
    }
    decision, reason, *_ = evaluate_candidate_trade_guardrails(
        candidate_ticker="NEW",
        candidate_signal_date=None,
        candidate_position_weight=0.5,
        candidate_entry_price_estimate=1.0,
        portfolio_state=state,
        open_positions_count=1,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )
    assert decision == DECISION_BLOCK
    assert reason == REASON_MAX_SINGLE_POSITION_WEIGHT_EXCEEDED


def test_max_gross_exposure_guard_blocks_when_projected_exposure_too_high() -> None:
    """Projeksiyon sonrası gross_exposure / equity > max_gross_exposure_ratio ise BLOCK."""
    state = {
        "open_positions_count": 0,
        "total_equity": 50_000.0,
        "cash_balance": 50_000.0,
        "gross_exposure": 0.0,
        "utilization_ratio": 0.0,
        "largest_position_weight": 0.0,
    }
    decision, reason, *_ = evaluate_candidate_trade_guardrails(
        candidate_ticker="NEW",
        candidate_signal_date=None,
        candidate_position_weight=0.2,
        candidate_entry_price_estimate=1.0,
        portfolio_state=state,
        open_positions_count=0,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=0.15,
    )
    assert decision == DECISION_BLOCK
    assert reason == REASON_MAX_GROSS_EXPOSURE_EXCEEDED


def test_candidate_allowed_when_all_guardrails_pass() -> None:
    """Tüm kurallar geçerse ALLOW / OK."""
    state = {
        "open_positions_count": 2,
        "total_equity": 100_000.0,
        "cash_balance": 60_000.0,
        "gross_exposure": 40_000.0,
        "utilization_ratio": 0.4,
        "largest_position_weight": 0.22,
    }
    decision, reason, proj_alloc, proj_weight, proj_gross, proj_util = evaluate_candidate_trade_guardrails(
        candidate_ticker="NEW",
        candidate_signal_date=None,
        candidate_position_weight=0.2,
        candidate_entry_price_estimate=100.0,
        portfolio_state=state,
        open_positions_count=2,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )
    assert decision == DECISION_ALLOW
    assert reason == REASON_OK
    assert proj_alloc > 0
    assert proj_weight <= 0.25
    assert proj_util == 0.6


def test_guardrail_priority_order_is_deterministic() -> None:
    """Önce max_positions tetiklenir; diğerleri sonra. Öncelik sırası sabit."""
    state_full = {
        "open_positions_count": 5,
        "total_equity": 100_000.0,
        "cash_balance": 0.0,
        "gross_exposure": 100_000.0,
        "utilization_ratio": 1.0,
        "largest_position_weight": 0.3,
    }
    decision, reason, *_ = evaluate_candidate_trade_guardrails(
        candidate_ticker="X",
        candidate_signal_date=None,
        candidate_position_weight=0.3,
        candidate_entry_price_estimate=1.0,
        portfolio_state=state_full,
        open_positions_count=5,
        sizing_mode="equal_weight",
        max_positions=5,
        fixed_notional=None,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )
    assert reason == REASON_MAX_POSITIONS_REACHED
    assert decision == DECISION_BLOCK


def test_build_portfolio_state_from_open_positions_empty() -> None:
    """Açık pozisyon yoksa utilization 0, equity = initial_capital."""
    state = build_portfolio_state_from_open_positions(
        pd.DataFrame(columns=["ticker", "entry_price"]),
        initial_capital=100_000.0,
        max_positions=5,
    )
    assert state["open_positions_count"] == 0
    assert state["total_equity"] == 100_000.0
    assert state["utilization_ratio"] == 0.0
    assert state["gross_exposure"] == 0.0


def test_evaluate_guardrails_for_candidates_returns_dataframe() -> None:
    """evaluate_guardrails_for_candidates beklenen kolonlarla DataFrame döndürür."""
    candidates = pd.DataFrame([
        {"ticker": "A", "signal_date": "2026-03-15", "position_weight_assumed": 0.2},
    ])
    state = {
        "open_positions_count": 0,
        "total_equity": 100_000.0,
        "cash_balance": 100_000.0,
        "gross_exposure": 0.0,
        "utilization_ratio": 0.0,
        "largest_position_weight": 0.0,
    }
    open_df = pd.DataFrame(columns=["ticker"])
    out = evaluate_guardrails_for_candidates(
        candidates, state, open_df,
        max_positions=5, max_utilization_ratio=1.0,
        max_single_position_weight=0.25, max_gross_exposure_ratio=1.0,
    )
    assert len(out) == 1
    assert out["ticker"].iloc[0] == "A"
    assert "guardrail_decision" in out.columns
    assert "guardrail_reason" in out.columns
    assert "projected_allocation" in out.columns
    assert "projected_utilization_ratio" in out.columns


def test_run_portfolio_guardrails_writes_csv(tmp_path: Path) -> None:
    """run_portfolio_guardrails portfolio_guardrail_checks.csv yazar."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(state_dir / "open_positions.csv", pd.DataFrame(columns=["ticker", "entry_price"]))
    _write_csv(state_dir / "latest_risk_checks.csv", pd.DataFrame([
        {"ticker": "AAPL", "decision": "APPROVE", "reason": "OK", "position_weight_assumed": 0.2},
    ]))
    _write_csv(state_dir / "latest_signals.csv", pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-15", "ranking_score": 10.0},
    ]))
    _write_csv(state_dir / "trade_history.csv", pd.DataFrame(columns=["ticker"]))

    out = run_portfolio_guardrails(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
    )

    assert (state_dir / "portfolio_guardrail_checks.csv").exists()
    df = pd.read_csv(state_dir / "portfolio_guardrail_checks.csv")
    assert "guardrail_decision" in df.columns
    assert "guardrail_reason" in df.columns
    assert len(out) == 1
    assert out["ticker"].iloc[0] == "AAPL"


def test_load_guardrail_inputs_empty_dir(tmp_path: Path) -> None:
    """load_guardrail_inputs boş dizinde boş DataFrame'ler ve state_row None döner."""
    open_df, risk_df, state_row, snap_df, sig_df, _ = load_guardrail_inputs(tmp_path)
    assert open_df.empty
    assert risk_df.empty
    assert state_row is None
    assert sig_df.empty
