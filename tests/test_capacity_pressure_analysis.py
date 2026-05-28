import json
from pathlib import Path

import pandas as pd

from src.capacity_pressure_analysis import (
    ASSESS_CAP_REASONABLE,
    ASSESS_CAP_TOO_TIGHT,
    ASSESS_INSUFFICIENT,
    build_capacity_pressure_analysis,
    render_markdown_report,
    simulate_capacity_increase,
    write_reports,
)


def _base_df():
    return pd.DataFrame(
        [
            # APPROVE group
            {
                "ticker": "AAA",
                "signal_date": "2026-03-20",
                "risk_decision": "APPROVE",
                "ranking_score": 50,
                "realized_return": 0.01,
                "forward_return_5d": 0.02,
            },
            {
                "ticker": "BBB",
                "signal_date": "2026-03-20",
                "risk_decision": "APPROVE",
                "ranking_score": 40,
                "realized_return": 0.00,
                "forward_return_5d": -0.01,
            },
            # capacity rejects
            {
                "ticker": "CCC",
                "signal_date": "2026-03-20",
                "risk_decision": "REJECT",
                "risk_reject_class": "portfolio_capacity_reject",
                "normalized_risk_reason": "max_positions_reached",
                "ranking_score": 70,
                "realized_return": 0.03,
                "forward_return_5d": 0.01,
            },
            {
                "ticker": "DDD",
                "signal_date": "2026-03-20",
                "risk_decision": "REJECT",
                "risk_reject_class": "portfolio_capacity_reject",
                "normalized_risk_reason": "max_positions_reached",
                "ranking_score": 65,
                "realized_return": -0.02,
                "forward_return_5d": 0.00,
            },
        ]
    )


def test_smoke_writes_json_and_md(tmp_path: Path):
    df = _base_df()
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    out = write_reports(payload=payload, reports_dir=tmp_path)
    assert out["json"].exists()
    assert out["md"].exists()
    j = json.loads(out["json"].read_text(encoding="utf-8"))
    assert "executive_summary" in j
    md = out["md"].read_text(encoding="utf-8")
    assert "Capacity Pressure Analysis" in md


def test_comparison_assessment_capacity_too_tight_when_rejects_better():
    df = _base_df()
    # make capacity rejects clearly better on average
    df.loc[df["ticker"] == "CCC", "realized_return"] = 0.10
    df.loc[df["ticker"] == "DDD", "realized_return"] = 0.08
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    assert payload["approved_vs_capacity_rejected_comparison"]["assessment"] == ASSESS_CAP_TOO_TIGHT


def test_comparison_assessment_reasonable_when_approved_better():
    df = _base_df()
    df.loc[df["risk_decision"] == "APPROVE", "realized_return"] = 0.08
    df.loc[df["risk_reject_class"] == "portfolio_capacity_reject", "realized_return"] = -0.05
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    assert payload["approved_vs_capacity_rejected_comparison"]["assessment"] == ASSESS_CAP_REASONABLE


def test_counterfactual_plus_one_adds_candidates():
    df = _base_df()
    res = simulate_capacity_increase(df, plus_k=1)
    assert res["additional_candidates"] >= 1
    assert "additional_candidates_stats" in res


def test_missing_columns_robustness_forward_returns_missing(tmp_path: Path):
    df = _base_df().drop(columns=["forward_return_5d"])
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    md = render_markdown_report(payload)
    assert "Counterfactual" in md
    out = write_reports(payload=payload, reports_dir=tmp_path)
    assert out["json"].exists()
    assert out["md"].exists()


def test_daily_pressure_breakdown_counts():
    df = _base_df()
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    by_day = payload["daily_capacity_pressure"]["by_signal_date"]
    assert "2026-03-20" in by_day
    day = by_day["2026-03-20"]
    assert day["candidate_count"] == 4
    assert day["approve_count"] == 2
    assert day["capacity_reject_count"] == 2


def test_cutoff_analysis_can_count_above_cutoff():
    df = _base_df()
    payload = build_capacity_pressure_analysis(dataset_df=df, summary_json={}, risk_reject_audit_df=pd.DataFrame())
    cutoff = payload["cutoff_quality_analysis"]
    # Approved min ranking_score is 40; one capacity reject has 70, one 65 -> both above => count >= 1
    assert cutoff["capacity_rejected_above_approved_cutoff_count"] >= 1
    assert cutoff["assessment"] in (ASSESS_CAP_TOO_TIGHT, ASSESS_CAP_REASONABLE, ASSESS_INSUFFICIENT)

