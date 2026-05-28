# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.risk_reject_audit import build_risk_reject_audit, write_risk_reject_audit_artifacts


def test_reject_approve_comparison_and_suspicious_selection(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            # approve group (worse)
            {"ticker": "A", "signal_date": "2026-03-01", "ranking_score": 10, "ranking_score_bucket": "<=20", "risk_decision": "APPROVE", "normalized_risk_reason": "", "has_execution": True, "realized_return": -0.01},
            {"ticker": "B", "signal_date": "2026-03-01", "ranking_score": 10, "ranking_score_bucket": "<=20", "risk_decision": "APPROVE", "normalized_risk_reason": "", "has_execution": True, "realized_return": -0.02},
            # reject group (better, should look suspicious)
            {"ticker": "C", "signal_date": "2026-03-01", "ranking_score": 70, "ranking_score_bucket": "61-80", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "has_execution": False, "realized_return": 0.03, "forward_return_5d": 0.05},
            {"ticker": "D", "signal_date": "2026-03-01", "ranking_score": 5, "ranking_score_bucket": "<=20", "risk_decision": "REJECT", "normalized_risk_reason": "x", "risk_reject_class": "true_risk_reject", "has_execution": False, "realized_return": 0.01, "forward_return_3d": 0.01},
        ]
    )
    df.to_csv(reports_dir / "execution_outcome_evaluation_dataset.csv", index=False)
    rej_df, summary = build_risk_reject_audit(reports_dir=reports_dir)
    assert len(rej_df) == 2
    assert summary["total_reject_rows"] == 2
    assert summary["avg_realized_return_reject"] is not None
    assert summary["avg_realized_return_approve"] is not None
    assert summary["reject_rows_with_positive_realized_return"] == 2
    assert len(summary["top_suspicious_rejects"]) >= 1
    assert summary["top_suspicious_rejects"][0]["ticker"] in ("C", "D")
    assert summary["portfolio_capacity_reject_rows"] == 1
    assert summary["true_risk_reject_rows"] == 1
    assert isinstance(summary["top_suspicious_portfolio_capacity_rejects"], list)
    assert isinstance(summary["top_suspicious_true_risk_rejects"], list)


def test_missing_columns_robustness(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"ticker": "A", "risk_decision": "REJECT"}]).to_csv(
        reports_dir / "execution_outcome_evaluation_dataset.csv", index=False
    )
    rej_df, summary = build_risk_reject_audit(reports_dir=reports_dir)
    assert isinstance(rej_df, pd.DataFrame)
    assert isinstance(summary, dict)
    assert "total_reject_rows" in summary


def test_empty_dataset_behavior(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "execution_outcome_evaluation_dataset.csv").write_text("", encoding="utf-8")
    out_csv, out_json = write_risk_reject_audit_artifacts(reports_dir=reports_dir)
    assert out_csv.exists()
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_reject_rows"] == 0

