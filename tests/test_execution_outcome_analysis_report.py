# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.execution_outcome_analysis_report import (
    ASSESS_FEAT_BLOCKER,
    ASSESS_HELPFUL,
    ASSESS_TOO_STRICT,
    ASSESS_RANK_USEFUL,
    assess_feature_coverage,
    build_analysis_report,
    write_execution_outcome_analysis_report,
)


def test_smoke_writes_json_and_md(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    # minimal dataset + summary
    pd.DataFrame(
        [
            {
                "ticker": "A",
                "risk_decision": "APPROVE",
                "unified_status": "REDUCE",
                "position_decision_status": "REDUCE",
                "has_execution": True,
                "realized_return": 0.01,
                "ranking_score_bucket": "81+",
            }
        ]
    ).to_csv(reports_dir / "execution_outcome_evaluation_dataset.csv", index=False)
    (reports_dir / "execution_outcome_evaluation_summary.json").write_text(
        json.dumps({"blocker_counts": {"position_reduce": 1}, "feature_coverage": {}}, ensure_ascii=False),
        encoding="utf-8",
    )
    out_json, out_md, _analysis = write_execution_outcome_analysis_report(reports_dir=reports_dir)
    assert out_json.exists()
    assert out_md.exists()


def test_risk_gate_helpful_assessment() -> None:
    # APPROVE: yüksek execution + daha iyi return; REJECT: düşük
    df = pd.DataFrame(
        [
            {"risk_decision": "APPROVE", "has_execution": True, "realized_return": 0.02},
            {"risk_decision": "APPROVE", "has_execution": True, "realized_return": 0.01},
            {"risk_decision": "REJECT", "has_execution": False, "realized_return": -0.01},
            {"risk_decision": "REJECT", "has_execution": False, "realized_return": -0.02},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    assert analysis["gate_effectiveness"]["risk_gate"]["assessment"] == ASSESS_HELPFUL


def test_risk_gate_too_strict_assessment() -> None:
    # REJECT return'leri iyi/eşit -> too_strict
    df = pd.DataFrame(
        [
            {"risk_decision": "APPROVE", "has_execution": True, "realized_return": 0.00},
            {"risk_decision": "APPROVE", "has_execution": True, "realized_return": 0.01},
            {"risk_decision": "REJECT", "has_execution": False, "realized_return": 0.02},
            {"risk_decision": "REJECT", "has_execution": False, "realized_return": 0.02},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    assert analysis["gate_effectiveness"]["risk_gate"]["assessment"] == ASSESS_TOO_STRICT


def test_position_gate_too_strict_when_reduce_good() -> None:
    df = pd.DataFrame(
        [
            {"position_decision_status": "REDUCE", "has_execution": False, "realized_return": 0.03},
            {"position_decision_status": "REDUCE", "has_execution": False, "realized_return": 0.02},
            {"position_decision_status": "ALLOW", "has_execution": True, "realized_return": 0.01},
            {"position_decision_status": "ALLOW", "has_execution": True, "realized_return": 0.00},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    assert analysis["gate_effectiveness"]["position_gate"]["assessment"] == ASSESS_TOO_STRICT


def test_ranking_score_useful_when_upper_buckets_better() -> None:
    df = pd.DataFrame(
        [
            {"ranking_score_bucket": "<=20", "has_execution": True, "realized_return": -0.01},
            {"ranking_score_bucket": "81+", "has_execution": True, "realized_return": 0.02},
            {"ranking_score_bucket": "81+", "has_execution": True, "realized_return": 0.03},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    assert analysis["ranking_score_analysis"]["assessment"] == ASSESS_RANK_USEFUL


def test_feature_coverage_blocks_edge_analysis() -> None:
    payload = {
        "feature_coverage": {
            "breakout_strength": {"coverage_ratio": 0.0, "non_null_count": 0},
            "volume_ratio": {"coverage_ratio": 0.0, "non_null_count": 0},
            "trend_strength": {"coverage_ratio": 0.0, "non_null_count": 0},
        }
    }
    a = assess_feature_coverage(payload)
    assert a["assessment"] == ASSESS_FEAT_BLOCKER


def test_missing_columns_robustness() -> None:
    df = pd.DataFrame([{"ticker": "A"}])
    analysis = build_analysis_report(dataset_df=df, summary={})
    assert isinstance(analysis, dict)
    assert "recommended_actions" in analysis


def test_risk_gate_insufficient_when_all_rejects_are_capacity() -> None:
    df = pd.DataFrame(
        [
            {"risk_decision": "APPROVE", "risk_reject_class": "not_reject", "has_execution": True, "realized_return": 0.01},
            {"risk_decision": "APPROVE", "risk_reject_class": "not_reject", "has_execution": True, "realized_return": 0.02},
            {"risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "has_execution": False, "realized_return": 0.03},
            {"risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "has_execution": False, "realized_return": 0.04},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    assert analysis["gate_effectiveness"]["risk_gate"]["assessment"] == "insufficient_data"


def test_mixed_rejects_only_true_risk_used_for_risk_gate() -> None:
    df = pd.DataFrame(
        [
            {"risk_decision": "APPROVE", "risk_reject_class": "not_reject", "has_execution": True, "realized_return": 0.02},
            {"risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "has_execution": False, "realized_return": 0.10},
            {"risk_decision": "REJECT", "risk_reject_class": "true_risk_reject", "has_execution": False, "realized_return": -0.05},
            {"risk_decision": "REJECT", "risk_reject_class": "true_risk_reject", "has_execution": False, "realized_return": -0.04},
        ]
    )
    analysis = build_analysis_report(dataset_df=df, summary={"blocker_counts": {}})
    # true_risk_reject negatif olduğundan too_strict olmamalı; mixed/helpful/insufficient olabilir ama burada en azından capacity hariç tutuluyor
    assert analysis["gate_effectiveness"]["risk_gate"]["portfolio_capacity_reject_count"] == 1
    assert analysis["gate_effectiveness"]["risk_gate"]["true_risk_reject_count"] == 2

