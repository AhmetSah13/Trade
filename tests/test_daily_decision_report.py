# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.daily_decision_report import build_daily_decision_report, write_daily_decision_report
from src.daily_run_orchestrator import _attach_daily_decision_report_metadata


def _w(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_base_inputs(root: Path, *, signal_date: str = "2026-04-24") -> tuple[Path, Path, Path]:
    state_dir = root / "state"
    reports_dir = root / "reports"
    daily_run_dir = root / "daily_run"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    daily_run_dir.mkdir(parents=True, exist_ok=True)

    _w(
        daily_run_dir / "daily_run_summary.json",
        {
            "overall_status": "SUCCESS",
            "steps": [
                {"step_name": "signal_generation", "status": "SUCCESS"},
                {"step_name": "risk_checks", "status": "SUCCESS"},
                {"step_name": "unified_decision", "status": "SUCCESS"},
                {"step_name": "execution_simulation", "status": "SUCCESS"},
            ],
        },
    )
    _w(daily_run_dir / "data_integrity_report.json", {"overall_status": "READY", "freshness_health": "healthy"})
    pd.DataFrame(
        [
            {"signal_date": signal_date, "ticker": "NVDA", "ranking_score": 1.1, "strategy_name": "breakout"},
            {"signal_date": signal_date, "ticker": "AMD", "ranking_score": 1.0, "strategy_name": "breakout"},
        ]
    ).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame(
        [
            {"signal_date": signal_date, "ticker": "NVDA", "decision": "APPROVE", "reason": "NONE", "ranking_score": 1.1, "dedupe_status": "selected_as_ticker_representative"},
            {"signal_date": signal_date, "ticker": "AMD", "decision": "REJECT", "reason": "MAX_POSITIONS_REACHED", "ranking_score": 1.0, "dedupe_status": "selected_as_ticker_representative"},
        ]
    ).to_csv(state_dir / "latest_risk_checks.csv", index=False)
    pd.DataFrame([{"signal_date": signal_date, "ticker": "NVDA", "risk_decision": "APPROVE"}]).to_csv(
        reports_dir / "execution_outcome_evaluation_dataset.csv", index=False
    )
    _w(reports_dir / "execution_outcome_evaluation_summary.json", {"total_rows": 1, "rows_with_outcomes": 0, "rows_with_realized_return": 0, "coverage": {}})
    _w(reports_dir / "evaluator_bundle_health.json", {"status": "warning", "issues": [{"code": "x"}]})
    _w(reports_dir / "risk_cutoff_boundary_audit.json", {"dates_with_violation": 0, "total_violation_count": 0})
    _w(reports_dir / "unified_decision.json", {"final": {"status": "ALLOW"}})
    pd.DataFrame([{"ticker": "NVDA", "signal_date": signal_date}]).to_csv(reports_dir / "unified_position_decisions.csv", index=False)
    return state_dir, reports_dir, daily_run_dir


def test_daily_decision_report_caution_healthyish(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert report["trading_readiness"]["status"] == "CAUTION"
    assert report["metadata"]["signal_date"] == "2026-04-24"


def test_daily_decision_report_no_when_bundle_mixed(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    _w(reports_dir / "evaluator_bundle_health.json", {"status": "mixed_state_detected", "issues": [{"code": "m"}]})
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert report["trading_readiness"]["status"] == "NO"


def test_daily_decision_report_no_when_signals_empty(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    pd.DataFrame().to_csv(state_dir / "latest_signals.csv", index=False)
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert report["trading_readiness"]["status"] == "NO"


def test_daily_decision_report_approved_counts_and_top(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert report["signal_summary"]["approved_count"] == 1
    assert len(report["signal_summary"]["top_approved"]) >= 1


def test_daily_decision_report_missing_optional_files_no_crash(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    (reports_dir / "capacity_pressure_analysis.json").unlink(missing_ok=True)
    (reports_dir / "risk_reject_audit_summary.json").unlink(missing_ok=True)
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert isinstance(report, dict)
    assert any(str(x).startswith("optional:") for x in report["missing_inputs"])


def test_daily_decision_report_markdown_smoke(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    _, path_md, report = write_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    assert path_md.exists()
    text = path_md.read_text(encoding="utf-8")
    assert "Trading readiness" in text
    assert report["metadata"]["signal_date"] == "2026-04-24"


def test_daily_decision_report_separates_pending_vs_missing_outcomes(tmp_path: Path) -> None:
    state_dir, reports_dir, daily_run_dir = _write_base_inputs(tmp_path)
    pd.DataFrame(
        [
            {"signal_date": "2026-04-24", "ticker": "NVDA", "order_status": "PENDING_NEXT_BAR"},
        ]
    ).to_csv(state_dir / "order_log.csv", index=False)
    pd.DataFrame(
        [
            {"signal_date": "2026-04-24", "ticker": "NVDA", "execution_status": "PENDING_NEXT_BAR"},
        ]
    ).to_csv(state_dir / "execution_log.csv", index=False)
    pd.DataFrame(
        [
            {"signal_id": "s1", "signal_date": "2026-04-24", "ticker": "NVDA", "outcome_status": "pending"},
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)
    ex = report["execution_summary"]
    out = report["outcome_summary"]

    assert ex["pending_execution_count"] == 1
    assert ex["failed_execution_count"] == 0
    assert out["current_signal_count"] == 2
    assert out["pending_execution_count"] == 1
    assert out["outcome_pending_count"] == 1
    assert out["true_missing_outcome_count"] == 1
    assert any("PENDING_NEXT_BAR" in n for n in out["notes"])


def test_daily_summary_metadata_attach() -> None:
    summary = {}
    _attach_daily_decision_report_metadata(
        summary,
        status="SUCCESS",
        path_json="reports/daily_decision_report.json",
        path_md="reports/daily_decision_report.md",
        trading_readiness="CAUTION",
    )
    assert summary["daily_decision_report"]["status"] == "SUCCESS"
    assert summary["daily_decision_report"]["trading_readiness"] == "CAUTION"
