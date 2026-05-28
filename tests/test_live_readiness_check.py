# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import pytest

import scripts.live_readiness_check as lrc


def _write_json(p: Path, obj: object) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _touch_with_age_hours(p: Path, age_hours: float) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("{}", encoding="utf-8")
    now = time.time()
    ts = now - float(age_hours) * 3600.0
    Path(p).touch()
    try:
        os.utime(p, (ts, ts))
    except Exception:  # noqa: BLE001
        pass


def _base_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    reports_dir = tmp_path / "reports"
    state_dir = tmp_path / "state"
    reports_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    # Kritik dosyalar: execution_log.csv, signal_outcomes.csv, monitoring_snapshot.json, outcome_engine_summary.json (total_rows>0)
    pd.DataFrame(
        [
            {"ticker": "AAA", "execution_status": "FILLED", "execution_date": "2026-03-02", "actual_execution_date": "2026-03-02"},
            {"ticker": "BBB", "execution_status": "FILLED", "execution_date": "2026-03-02", "actual_execution_date": "2026-03-02"},
        ]
    ).to_csv(state_dir / "execution_log.csv", index=False)

    pd.DataFrame(
        [
            {"signal_id": "s1", "ticker": "AAA", "signal_date": "2026-03-01", "signal_quality_band": "core", "outcome_status": "realized"},
            {"signal_id": "s2", "ticker": "BBB", "signal_date": "2026-03-01", "signal_quality_band": "expand", "outcome_status": "realized"},
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    _write_json(
        reports_dir / "outcome_engine_summary.json",
        {
            "total_rows": 2,
            "realized_count": 2,
            "pending_count": 0,
            "failed_count": 0,
            "no_execution_count": 0,
            "avg_realized_return": 0.01,
            "expand_count": 1,
            "expand_realized_count": 1,
        },
    )

    _write_json(
        reports_dir / "monitoring_snapshot.json",
        {
            "run_metadata": {"timestamp_utc": "2026-03-30T00:00:00+00:00"},
            "execution_summary": {
                "requested_position_count": 2,
                "allowed_position_count": 2,
                "outcome_total_rows": 2,
                "outcome_realized_count": 1,
            },
        },
    )

    _write_json(
        reports_dir / "unified_decision.json",
        {"final": {"status": "ALLOW", "capital_multiplier": 1.0}, "summary": {"requested_positions": 2, "allowed_positions": 2}},
    )

    pd.DataFrame(
        [
            {"signal_id": "s1", "ticker": "AAA", "signal_date": "2026-03-01", "signal_quality_band": "core", "capital_multiplier": 1.0, "final_capital": 1000.0, "status": "ALLOW"},
            {"signal_id": "s2", "ticker": "BBB", "signal_date": "2026-03-01", "signal_quality_band": "expand", "capital_multiplier": 0.2, "final_capital": 200.0, "status": "REDUCE"},
        ]
    ).to_csv(reports_dir / "unified_position_decisions.csv", index=False)

    _write_json(
        reports_dir / "adaptive_expand_state.json",
        {
            "adaptive_state": "neutral",
            "previous_base_multiplier": 0.35,
            "chosen_base_multiplier": 0.30,
        },
    )

    return reports_dir, state_dir


def test_ready_when_all_critical_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Proje kökünü test dizinine bağla (stale ve config kontrolleri deterministik olsun)
    monkeypatch.setattr(lrc, "_KOK", tmp_path)

    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "baseline.yaml").write_text("x: 1\n", encoding="utf-8")

    reports_dir, state_dir = _base_artifacts(tmp_path)

    # Stale kritik dosyalar güncel olsun
    _touch_with_age_hours(tmp_path / "outputs/paper_trading/state/trading_control_state.json", 0.1)
    _touch_with_age_hours(tmp_path / "outputs/phase_decision_report.json", 0.1)
    _touch_with_age_hours(tmp_path / "outputs/signal_quality_report.json", 0.1)

    # History dosyaları (WARN olmasın)
    _write_json(reports_dir / "unified_decision_20260301.json", {"final": {"status": "ALLOW", "capital_multiplier": 1.0}})
    (reports_dir / "adaptive_expand_history").mkdir(parents=True, exist_ok=True)
    _write_json(reports_dir / "adaptive_expand_history" / "adaptive_expand_state_20260301_000000.json", {"adaptive_state": "neutral"})

    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=5,
    )
    assert rep["overall_status"] == "READY"
    assert rep["sections"]["data_lineage"]["status"] == "PASS"
    assert rep["sections"]["monitoring_visibility"]["status"] == "PASS"


def test_not_ready_when_outcome_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)
    (state_dir / "signal_outcomes.csv").unlink()
    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=5,
    )
    assert rep["overall_status"] == "NOT_READY"
    # Kritik blocking issue olmalı
    assert any("signal_outcomes" in str(x.get("id")) for x in rep.get("blocking_issues") or [])


def test_partially_ready_when_adaptive_no_data_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)
    _write_json(
        reports_dir / "adaptive_expand_state.json",
        {
            "adaptive_state": "no_data",
            "previous_base_multiplier": 0.35,
            "chosen_base_multiplier": 0.35,
        },
    )
    # Stale kritik dosyalar güncel olsun; sadece adaptive no_data WARN üretsin
    _touch_with_age_hours(tmp_path / "outputs/paper_trading/state/trading_control_state.json", 0.1)
    _touch_with_age_hours(tmp_path / "outputs/phase_decision_report.json", 0.1)

    # History WARN olmasın
    _write_json(reports_dir / "unified_decision_20260301.json", {"final": {"status": "ALLOW", "capital_multiplier": 1.0}})

    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=0,
    )
    assert rep["overall_status"] == "PARTIALLY_READY"
    assert rep["sections"]["adaptive_expand"]["status"] == "WARN"


def test_not_ready_when_stale_critical_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)

    # Kritik stale dosyayı bayat yap
    _touch_with_age_hours(tmp_path / "outputs/paper_trading/state/trading_control_state.json", 999.0)
    _touch_with_age_hours(tmp_path / "outputs/phase_decision_report.json", 0.1)

    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=0,
    )
    assert rep["overall_status"] == "NOT_READY"
    assert rep["sections"]["stale_data_protection"]["status"] in {"FAIL", "WARN"}
    assert any(str(x.get("id") or "").startswith("stale.") for x in rep.get("blocking_issues") or [])


def test_not_ready_when_monitoring_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)
    (reports_dir / "monitoring_snapshot.json").unlink()
    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=0,
    )
    assert rep["overall_status"] == "NOT_READY"
    assert any("mon.snapshot.var_mi" == (x.get("id") or "") for x in rep.get("blocking_issues") or [])


def test_duplicate_suspicion_warn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)
    df = pd.read_csv(state_dir / "signal_outcomes.csv")
    df2 = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df2.to_csv(state_dir / "signal_outcomes.csv", index=False)
    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=0,
    )
    sec = rep["sections"]["idempotency_consistency"]
    assert sec["status"] in {"WARN", "PASS"}
    assert any(str(c.get("id") or "").startswith("idemp.signal_outcomes") and c.get("status") == "WARN" for c in sec["checks"])


def test_missing_optional_files_graceful_degrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lrc, "_KOK", tmp_path)
    reports_dir, state_dir = _base_artifacts(tmp_path)
    # order_log, latest_signals, latest_risk_checks vs yok; crash olmamalı
    rep = lrc.build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=24.0,
        history_lookback_runs=0,
    )
    assert "sections" in rep
    assert isinstance(rep["sections"], dict)

