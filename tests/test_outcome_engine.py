# -*- coding: utf-8 -*-
"""
Outcome engine testleri.

Kapsar:
1) execution yok -> outcome_status=no_execution (unified karar satırlarından)
2) execution failed -> outcome_status=failed
3) execution successful ama close yok -> outcome_status=pending
4) realized outcome var -> outcome_status=realized ve realized_return taşınıyor
5) idempotent rerun -> duplicate satır oluşmuyor
6) expand satırında adaptive alanlar taşınıyor
7) missing source files -> güvenli boş çıktı
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.outcome_engine import (
    build_signal_outcomes,
    maybe_update_existing_outcomes,
    summarize_signal_outcomes,
    write_outcome_engine_summary,
    write_signal_outcomes,
)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_missing_source_files_returns_empty_schema(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert out.empty
    # Şema stabil olmalı
    assert "signal_id" in out.columns
    assert "outcome_status" in out.columns


def test_no_execution_produces_no_execution_rows_from_unified(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    # execution_log yok
    uni = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "signal_quality_band": "core",
                "capital_multiplier": 1.0,
                "final_capital": 1000.0,
                "status": "ALLOW",
                "adaptive_expand_state": "",
                "adaptive_expand_action": "",
            }
        ]
    )
    _write_csv(reports_dir / "unified_position_decisions.csv", uni)
    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "ticker"] == "AAPL"
    assert out.loc[0, "outcome_status"] == "no_execution"
    assert out.loc[0, "execution_status"] is None or pd.isna(out.loc[0, "execution_status"])


def test_execution_failed_maps_to_failed(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "actual_execution_date": "2026-03-02",
                "execution_status": "FAILED_DATA",
                "fill_price": None,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)
    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "outcome_status"] == "failed"


def test_execution_success_but_no_close_maps_to_pending(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "actual_execution_date": "2026-03-02",
                "execution_status": "FILLED",
                "fill_price": 100.0,
                "filled_shares": 10,
                "requested_shares": 10,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)
    # close yok; links yok
    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "outcome_status"] == "pending"
    assert float(out.loc[0, "fill_ratio"]) == 1.0


def test_pending_next_bar_execution_maps_to_pending_not_failed(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "actual_execution_date": None,
                "execution_status": "PENDING_NEXT_BAR",
                "fill_price": None,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)
    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "execution_status"] == "PENDING_NEXT_BAR"
    assert out.loc[0, "outcome_status"] == "pending"


def test_realized_outcome_from_links_is_carried(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "actual_execution_date": "2026-03-02",
                "execution_status": "FILLED",
                "fill_price": 100.0,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)

    # links: ticker+signal_date üzerinden realized_return
    links = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "realized_return": 0.05,
                "forward_return_1d": 0.01,
            }
        ]
    )
    _write_csv(state_dir / "signal_outcome_links.csv", links)

    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "outcome_status"] == "realized"
    assert abs(float(out.loc[0, "realized_return"]) - 0.05) < 1e-12


def test_idempotent_rerun_does_not_duplicate_rows(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "actual_execution_date": "2026-03-02",
                "execution_status": "FILLED",
                "fill_price": 100.0,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)

    out1 = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir, source_run_id="r1")
    p = write_signal_outcomes(state_dir=state_dir, outcomes_df=out1)
    assert p.exists()
    df1 = pd.read_csv(p)
    assert len(df1) == 1

    out2 = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir, source_run_id="r2")
    write_signal_outcomes(state_dir=state_dir, outcomes_df=out2)
    df2 = pd.read_csv(p)
    assert len(df2) == 1
    # updated_at değişebilir; duplicate olmaması kritik.


def test_expand_row_carries_adaptive_fields_from_unified(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    exec_df = pd.DataFrame(
        [
            {
                "ticker": "XYZ",
                "signal_date": "2026-03-01",
                "actual_execution_date": "2026-03-02",
                "execution_status": "FILLED",
                "fill_price": 10.0,
            }
        ]
    )
    _write_csv(state_dir / "execution_log.csv", exec_df)

    uni = pd.DataFrame(
        [
            {
                "ticker": "XYZ",
                "signal_date": "2026-03-01",
                "signal_quality_band": "expand",
                "capital_multiplier": 0.2,
                "final_capital": 200.0,
                "status": "REDUCE",
                "adaptive_expand_state": "weak",
                "adaptive_expand_action": "step_down",
            }
        ]
    )
    _write_csv(reports_dir / "unified_position_decisions.csv", uni)

    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir)
    assert len(out) == 1
    assert out.loc[0, "signal_quality_band"] == "expand"
    assert out.loc[0, "adaptive_expand_state"] == "weak"
    assert out.loc[0, "adaptive_expand_action"] == "step_down"
    assert out.loc[0, "unified_status"] == "REDUCE"


def test_summarize_and_write_summary_json(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    df = pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "ticker": "A",
                "signal_date": "2026-03-01",
                "signal_quality_band": "expand",
                "execution_status": "FILLED",
                "outcome_status": "realized",
                "realized_return": 0.1,
            }
        ]
    )
    summ = summarize_signal_outcomes(df)
    assert summ["total_rows"] == 1
    assert summ["realized_count"] == 1
    assert summ["expand_count"] == 1
    path = write_outcome_engine_summary(summary=summ, reports_dir=reports_dir)
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["total_rows"] == 1


def test_no_execution_falls_back_to_latest_signals_when_unified_missing(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # execution_log yok; unified_position_decisions yok; latest_signals var
    sig = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": "2026-03-01",
                "signal_quality_band": "core",
                "strategy_name": "t",
                "ranking_score": 0.5,
            }
        ]
    )
    _write_csv(state_dir / "latest_signals.csv", sig)

    out = build_signal_outcomes(state_dir=state_dir, reports_dir=reports_dir, source_run_id="r0")
    assert len(out) == 1
    assert out.loc[0, "ticker"] == "AAPL"
    assert out.loc[0, "outcome_status"] == "no_execution"
    assert out.loc[0, "signal_id"] is not None

