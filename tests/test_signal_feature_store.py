# -*- coding: utf-8 -*-
"""
Signal Feature Store testleri.

Kapsar: signal_id deterministik, snapshot sadece sinyalden, risk/guardrail/execution merge,
lifecycle kuralları, eksik dosya/DataFrame, yazma overwrite/append, trade linkage.
Sentetik DataFrame kullanılır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.signal_feature_store import (
    LIFECYCLE_EXECUTED,
    LIFECYCLE_EXECUTION_FAILED,
    LIFECYCLE_GUARDRAIL_BLOCKED,
    LIFECYCLE_GUARDRAIL_PASSED,
    LIFECYCLE_RISK_REJECTED,
    LIFECYCLE_SIGNAL_ONLY,
    build_signal_feature_snapshot,
    build_and_write_signal_feature_snapshot,
    generate_signal_id,
    link_snapshot_to_trade_outcomes,
    load_signal_feature_snapshot,
    merge_signal_lifecycle_status,
    write_signal_feature_snapshot,
    LATEST_SIGNAL_FEATURES_CSV,
    SIGNAL_FEATURE_SNAPSHOTS_CSV,
    SNAPSHOT_COLUMNS,
)


def _sig_df(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_signal_id_deterministic() -> None:
    """Aynı girdi her zaman aynı signal_id üretir."""
    a = generate_signal_id("AAPL", "2026-03-01", "default", 0.9)
    b = generate_signal_id("AAPL", "2026-03-01", "default", 0.9)
    assert a == b
    c = generate_signal_id("AAPL", "2026-03-01", "s2", 0.9)
    assert a != c
    d = generate_signal_id("MSFT", "2026-03-01", "default", 0.9)
    assert a != d


def test_build_snapshot_signals_only() -> None:
    """Sadece sinyal DataFrame ile snapshot oluşturulur; lifecycle SIGNAL_ONLY."""
    sig = _sig_df([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "ranking_score": 0.9},
    ])
    out = build_signal_feature_snapshot(sig)
    assert not out.empty
    assert "signal_id" in out.columns
    assert "lifecycle_stage_final" in out.columns
    assert out["lifecycle_stage_final"].iloc[0] == LIFECYCLE_SIGNAL_ONLY
    assert out["risk_decision"].iloc[0] is None or pd.isna(out["risk_decision"].iloc[0])


def test_risk_merge_produces_decision_reason() -> None:
    """Risk DataFrame birleşince risk_decision ve risk_reason dolar."""
    sig = _sig_df([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "ranking_score": 0.9, "strategy_name": "s1"},
    ])
    risk = pd.DataFrame([
        {"ticker": "AAPL", "decision": "REJECT", "reason": "MAX_POSITIONS_REACHED", "strategy_name": "s1"},
    ])
    out = build_signal_feature_snapshot(sig, risk_df=risk)
    assert out["risk_decision"].iloc[0] == "REJECT"
    assert out["risk_reason"].iloc[0] == "MAX_POSITIONS_REACHED"
    assert out["lifecycle_stage_final"].iloc[0] == LIFECYCLE_RISK_REJECTED


def test_guardrail_merge_produces_decision_reason() -> None:
    """Guardrail birleşince guardrail_decision ve guardrail_reason dolar."""
    sig = _sig_df([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "ranking_score": 0.9},
    ])
    risk = pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "strategy_name": "default"}])
    guard = pd.DataFrame([
        {
            "ticker": "AAPL",
            "signal_date": "2026-03-01",
            "guardrail_decision": "BLOCK",
            "guardrail_reason": "MAX_UTILIZATION_EXCEEDED",
        },
    ])
    out = build_signal_feature_snapshot(sig, risk_df=risk, guardrail_df=guard)
    assert out["guardrail_decision"].iloc[0] == "BLOCK"
    assert out["lifecycle_stage_final"].iloc[0] == LIFECYCLE_GUARDRAIL_BLOCKED


def test_execution_merge_produces_status_and_lifecycle() -> None:
    """Execution birleşince execution_status ve lifecycle EXECUTED/EXECUTION_FAILED güncellenir."""
    sig = _sig_df([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "ranking_score": 0.9, "strategy_name": "default"},
    ])
    risk = pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE", "reason": "NONE", "strategy_name": "default"}])
    guard = pd.DataFrame([
        {"ticker": "AAPL", "signal_date": "2026-03-01", "guardrail_decision": "ALLOW", "guardrail_reason": ""},
    ])
    exec_filled = pd.DataFrame([
        {
            "ticker": "AAPL",
            "signal_date": "2026-03-01",
            "strategy_name": "default",
            "execution_status": "FILLED",
            "execution_price_source": "asof_close",
        },
    ])
    out = build_signal_feature_snapshot(sig, risk_df=risk, guardrail_df=guard, exec_df=exec_filled)
    assert out["execution_status"].iloc[0] == "FILLED"
    assert out["lifecycle_stage_final"].iloc[0] == LIFECYCLE_EXECUTED

    exec_fail = pd.DataFrame([
        {
            "ticker": "AAPL",
            "signal_date": "2026-03-01",
            "strategy_name": "default",
            "execution_status": "FAILED_LIQUIDITY",
            "execution_price_source": "",
        },
    ])
    out2 = build_signal_feature_snapshot(sig, risk_df=risk, guardrail_df=guard, exec_df=exec_fail)
    assert out2["lifecycle_stage_final"].iloc[0] == LIFECYCLE_EXECUTION_FAILED


def test_lifecycle_stage_final_rules() -> None:
    """Lifecycle kuralları: risk reject → RISK_REJECTED; guardrail block → GUARDRAIL_BLOCKED; no exec → GUARDRAIL_PASSED."""
    sig = _sig_df([{"ticker": "X", "signal_date": "2026-03-01", "ranking_score": 0.5}])
    out_only = build_signal_feature_snapshot(sig)
    assert out_only["lifecycle_stage_final"].iloc[0] == LIFECYCLE_SIGNAL_ONLY

    risk_rej = pd.DataFrame([{"ticker": "X", "decision": "REJECT", "reason": "ALREADY_OPEN", "strategy_name": "default"}])
    out_rej = build_signal_feature_snapshot(sig, risk_df=risk_rej)
    assert out_rej["lifecycle_stage_final"].iloc[0] == LIFECYCLE_RISK_REJECTED

    risk_ok = pd.DataFrame([{"ticker": "X", "decision": "APPROVE", "reason": "NONE", "strategy_name": "default"}])
    guard_allow = pd.DataFrame([{"ticker": "X", "signal_date": "2026-03-01", "guardrail_decision": "ALLOW", "guardrail_reason": ""}])
    out_pass = build_signal_feature_snapshot(sig, risk_df=risk_ok, guardrail_df=guard_allow)
    assert out_pass["lifecycle_stage_final"].iloc[0] == LIFECYCLE_GUARDRAIL_PASSED


def test_missing_dataframes_handled_gracefully() -> None:
    """Eksik risk/guardrail/exec DataFrame'ler hata vermez; ilgili kolonlar null kalır."""
    sig = _sig_df([{"ticker": "A", "signal_date": "2026-03-01", "ranking_score": 0.1}])
    out = build_signal_feature_snapshot(sig, risk_df=None, guardrail_df=None, exec_df=None)
    assert not out.empty
    assert out["lifecycle_stage_final"].iloc[0] == LIFECYCLE_SIGNAL_ONLY


def test_empty_signals_returns_empty_snapshot() -> None:
    """Boş sinyal listesi boş snapshot döner."""
    out = build_signal_feature_snapshot(pd.DataFrame())
    assert out.empty
    assert list(out.columns)[:3] == SNAPSHOT_COLUMNS[:3]


def test_write_overwrite_and_append(tmp_path: Path) -> None:
    """write_signal_feature_snapshot latest'i overwrite, history'ye append eder."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    snap = pd.DataFrame([
        {
            "signal_id": "a1",
            "ticker": "AAPL",
            "signal_date": "2026-03-01",
            "strategy_name": "default",
            "ranking_score": 0.9,
            "lifecycle_stage_final": LIFECYCLE_SIGNAL_ONLY,
            "snapshot_timestamp_utc": "2026-03-16T12:00:00Z",
        },
    ])
    for c in SNAPSHOT_COLUMNS:
        if c not in snap.columns:
            snap[c] = None
    write_signal_feature_snapshot(snap, state_dir, overwrite_latest=True, append_history=True)
    assert (state_dir / LATEST_SIGNAL_FEATURES_CSV).exists()
    assert (state_dir / SIGNAL_FEATURE_SNAPSHOTS_CSV).exists()
    write_signal_feature_snapshot(snap, state_dir, overwrite_latest=True, append_history=True)
    hist = pd.read_csv(state_dir / SIGNAL_FEATURE_SNAPSHOTS_CSV)
    assert len(hist) >= 2


def test_load_signal_feature_snapshot(tmp_path: Path) -> None:
    """load_signal_feature_snapshot latest veya history yükler."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=SNAPSHOT_COLUMNS).to_csv(state_dir / LATEST_SIGNAL_FEATURES_CSV, index=False)
    latest = load_signal_feature_snapshot(state_dir, which="latest")
    assert latest.empty or "signal_id" in latest.columns
    history = load_signal_feature_snapshot(state_dir, which="history")
    assert history.empty


def test_link_snapshot_to_trade_outcomes() -> None:
    """link_snapshot_to_trade_outcomes açık pozisyon ve trade_history ile trade_open_flag, trade_closed_flag doldurur."""
    snap = pd.DataFrame([
        {"signal_id": "s1", "ticker": "AAPL", "signal_date": "2026-03-01", "strategy_name": "default", "lifecycle_stage_final": LIFECYCLE_EXECUTED},
    ])
    open_df = pd.DataFrame([{"ticker": "AAPL"}])
    trade_df = pd.DataFrame([
        {"ticker": "AAPL", "exit_reason": "target", "realized_return": 0.05, "realized_pnl": 500},
    ])
    links = link_snapshot_to_trade_outcomes(snap, open_df=open_df, trade_history_df=trade_df)
    assert not links.empty
    assert links["trade_open_flag"].iloc[0] == True  # == kullan (np.True_ is True başarısız olur)
    assert links["trade_closed_flag"].iloc[0] == True
    assert links["exit_reason"].iloc[0] == "target"


def test_build_and_write_from_state_dir(tmp_path: Path) -> None:
    """build_and_write_signal_feature_snapshot state_dir'den CSV okuyup snapshot üretir ve yazar."""
    state_dir = tmp_path / "paper_trading"
    state_dir.mkdir(parents=True, exist_ok=True)
    sig = _sig_df([{"ticker": "T", "signal_date": "2026-03-01", "ranking_score": 0.8}])
    sig.to_csv(state_dir / "latest_signals.csv", index=False)
    result = build_and_write_signal_feature_snapshot(state_dir)
    assert result is not None and not result.empty
    assert (state_dir / LATEST_SIGNAL_FEATURES_CSV).exists()
