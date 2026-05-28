# -*- coding: utf-8 -*-
"""
Edge decision engine: metrik, skor ve çıktı testleri.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from src.edge_decision_engine import (
    EDGE_DECISION_LOG_COLUMNS,
    append_edge_decision_log_csv,
    build_edge_decision_report,
    compute_consistency_score,
    compute_edge_metrics,
    compute_edge_score,
    compute_edge_score_with_details,
    compute_edge_score_with_details,
    compute_risk_score,
    compute_risk_score_with_details,
    derive_edge_quality,
    derive_overall_status,
    load_monitoring_metrics_history,
    render_edge_decision_markdown,
    write_edge_decision_artifacts,
    write_edge_decision_safe,
)


def _row(
    run_id: str,
    t1: int,
    t2: int,
    t3: int,
    sel: int,
    cap: str,
    thr: str,
    rec_th: str,
    top: str,
    **extra: str,
) -> dict:
    r = {
        "run_id": run_id,
        "signal_date": "2026-01-01",
        "tier1_count": str(t1),
        "tier2_count": str(t2),
        "tier3_count": str(t3),
        "selected_position_count": str(sel),
        "total_allocated_capital": cap,
        "throttle_multiplier": thr,
        "recommended_min_breakout_strength": rec_th,
        "online_global_threshold": rec_th,
        "top_strategy_by_weight": top,
        "probation_selected_count": "0",
        "shadow_selected_count": "0",
    }
    r.update(extra)
    return r


def test_empty_history() -> None:
    rep = build_edge_decision_report(history_rows=[], min_days_required=10)
    assert rep["overall_status"] == "paper_only"
    assert rep["edge_quality"] in ("none", "weak")
    assert "warnings" in rep


def test_low_edge_proxy() -> None:
    rows = [
        _row(f"d{i}", 1, 8, 2, 0, "0.1", "0.5", "0.5", "A")
        for i in range(12)
    ]
    rep = build_edge_decision_report(history_rows=rows, min_days_required=10)
    assert rep["edge_score"] < 0.3
    assert rep["overall_status"] in ("do_not_trade", "paper_only", "small_capital")


def test_edge_score_missing_policy_disabled_keeps_zero_lock() -> None:
    m = {
        "has_forward_metrics": False,
        "avg_selected_positions": 0.0,
        "avg_capital_usage": 0.0,
        "avg_throttle": 1.0,
        "strategy_concentration_avg": 0.0,
    }
    s0 = compute_edge_score(m)
    s1, det = compute_edge_score_with_details(m, missing_data_policy={"enabled": False})
    assert s1 == s0
    assert det.get("missing_data_policy_enabled") is False


def test_edge_score_missing_policy_neutral_breaks_deadlock() -> None:
    m = {
        "has_forward_metrics": False,
        "avg_selected_positions": 0.0,
        "avg_capital_usage": 0.0,
        "avg_throttle": 1.0,
        "strategy_concentration_avg": 0.0,
    }
    s, det = compute_edge_score_with_details(
        m,
        missing_data_policy={
            "enabled": True,
            "cap_usage_missing_mode": "neutral",
            "selected_positions_missing_mode": "neutral",
            "neutral_value": 0.5,
        },
    )
    assert s > 0.0
    assert det.get("missing_data_fallback_applied") is True
    assert "avg_capital_usage" in (det.get("missing_inputs") or [])


def test_strong_edge_proxy() -> None:
    tops = [f"S{i}" for i in range(15)]
    rows = [
        _row(f"r{i}", 6, 2, 1, 5, "0.85", "0.96", "0.52", tops[i])
        for i in range(15)
    ]
    m = compute_edge_metrics(rows)
    es = compute_edge_score(m)
    assert es >= 0.4
    rep = build_edge_decision_report(history_rows=rows, min_days_required=10)
    assert rep["overall_status"] in ("scale", "small_capital", "paper_only")


def test_consistency_calculation() -> None:
    stable = [{"tier1_count": "5"} for _ in range(10)]
    for i, r in enumerate(stable):
        r["throttle_multiplier"] = "0.95"
        r["selected_position_count"] = "4"
        r["total_allocated_capital"] = "0.8"
        r["tier2_count"] = "1"
        r["tier3_count"] = "0"
        r["top_strategy_by_weight"] = "x"
    m = compute_edge_metrics(stable)
    c = compute_consistency_score(m)
    assert c > 0.5


def test_risk_score() -> None:
    m = {
        "avg_throttle": 0.4,
        "strategy_concentration_avg": 0.7,
        "avg_drawdown_5d": -0.15,
    }
    r = compute_risk_score(m)
    assert 0.0 <= r <= 1.0
    assert r > 0.4


def test_risk_score_missing_policy_disabled_is_backward_compatible() -> None:
    m = {
        "avg_throttle": 0.4,
        "strategy_concentration_avg": 0.7,
        "avg_drawdown_5d": -0.15,
    }
    base = compute_risk_score(m)
    score, det = compute_risk_score_with_details(m, missing_data_policy={"enabled": False, "mode": "neutral"})
    assert score == base
    assert det.get("missing_data_policy_enabled") is False


def test_risk_score_missing_policy_neutral_applies_when_all_missing() -> None:
    m = {}
    score, det = compute_risk_score_with_details(
        m,
        missing_data_policy={"enabled": True, "mode": "neutral", "neutral_score": 0.5, "require_minimum_present_inputs": 1},
    )
    assert score == 0.5
    assert det.get("missing_data_fallback_applied") is True
    assert "avg_throttle" in (det.get("missing_inputs") or [])


def test_risk_score_missing_policy_partial_penalty_stricter_than_neutral() -> None:
    m = {}
    s1, _ = compute_risk_score_with_details(
        m,
        missing_data_policy={"enabled": True, "mode": "neutral", "neutral_score": 0.5, "require_minimum_present_inputs": 1},
    )
    s2, _ = compute_risk_score_with_details(
        m,
        missing_data_policy={"enabled": True, "mode": "partial_penalty", "partial_penalty_score": 0.25, "require_minimum_present_inputs": 1},
    )
    assert s2 < s1


def test_risk_score_missing_policy_preserves_hard_veto() -> None:
    m = {"hard_risk_veto": True}
    base = compute_risk_score(m)
    s, det = compute_risk_score_with_details(
        m,
        missing_data_policy={"enabled": True, "mode": "neutral", "neutral_score": 0.5, "require_minimum_present_inputs": 1, "preserve_hard_veto": True},
    )
    assert s == base
    assert det.get("hard_veto_preserved") is True


def test_status_derivation() -> None:
    assert derive_overall_status(0.05, 0.9, 0.2, 15, min_days_required=10) == "do_not_trade"
    assert derive_overall_status(0.5, 0.5, 0.4, 5, min_days_required=10) == "paper_only"
    assert (
        derive_overall_status(0.5, 0.5, 0.35, 15, min_days_required=10) == "scale"
    )


def test_edge_score_missing_policy_breaks_zero_lock() -> None:
    m = {
        "has_forward_metrics": False,
        "avg_selected_positions": 0.0,
        "avg_capital_usage": 0.0,
        "avg_throttle": 1.0,
        "strategy_concentration_avg": 0.0,
    }
    base = compute_edge_score(m)
    assert base == 0.0
    s, det = compute_edge_score_with_details(
        m,
        missing_data_policy={
            "enabled": True,
            "cap_usage_missing_mode": "neutral",
            "selected_positions_missing_mode": "neutral",
            "neutral_value": 0.5,
        },
    )
    assert s > 0.0
    assert det.get("missing_data_fallback_applied") is True


def test_edge_decision_log_csv_append(tmp_path: Path) -> None:
    rep = build_edge_decision_report(
        history_rows=[_row("a", 3, 1, 0, 2, "0.5", "0.9", "0.5", "Z") for _ in range(11)],
        min_days_required=10,
    )
    p = tmp_path / "edge_decision_log.csv"
    write_edge_decision_artifacts(rep, run_id="rid1", reports_dir=tmp_path)
    append_edge_decision_log_csv(rep, run_id="rid2", path=p)
    with p.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == list(EDGE_DECISION_LOG_COLUMNS)
        rows = list(r)
    assert len(rows) == 2


def test_markdown_output() -> None:
    rep = build_edge_decision_report(history_rows=[], min_days_required=10)
    md = render_edge_decision_markdown(rep)
    assert "# Edge karar raporu" in md
    assert "## Durum" in md
    assert "## Trend analizi" in md


def test_safe_writer_does_not_break_pipeline() -> None:
    with patch(
        "src.edge_decision_engine.build_edge_decision_report",
        side_effect=RuntimeError("x"),
    ):
        write_edge_decision_safe()


def test_derive_edge_quality_and_forward_metrics() -> None:
    assert derive_edge_quality(0.05) == "none"
    assert derive_edge_quality(0.2) == "weak"
    assert derive_edge_quality(0.45) == "moderate"
    assert derive_edge_quality(0.65) == "strong"

    rows = []
    for i in range(5):
        rows.append(
            {
                "run_id": f"f{i}",
                "tier1_count": "3",
                "tier2_count": "1",
                "tier3_count": "0",
                "selected_position_count": "2",
                "total_allocated_capital": "0.5",
                "throttle_multiplier": "0.9",
                "recommended_min_breakout_strength": "0.5",
                "online_global_threshold": "0.5",
                "top_strategy_by_weight": "a",
                "avg_ret_5d": "0.02",
                "win_rate_5d": "0.55",
                "avg_drawdown_5d": "-0.05",
            }
        )
    m = compute_edge_metrics(rows)
    assert m.get("has_forward_metrics") is True
    assert compute_edge_score(m) >= 0.0


def test_load_monitoring_metrics_history(tmp_path: Path) -> None:
    p = tmp_path / "monitoring_key_metrics.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run_id",
                "signal_date",
                "tier1_count",
                "tier2_count",
                "tier3_count",
                "selected_position_count",
                "total_allocated_capital",
                "throttle_multiplier",
                "recommended_min_breakout_strength",
                "online_global_threshold",
                "top_strategy_by_weight",
                "probation_selected_count",
                "shadow_selected_count",
            ]
        )
        for i in range(3):
            w.writerow(
                [
                    f"x{i}",
                    "2026-01-01",
                    "1",
                    "0",
                    "0",
                    "1",
                    "0.5",
                    "0.9",
                    "0.5",
                    "0.5",
                    "a",
                    "0",
                    "0",
                ]
            )
    h = load_monitoring_metrics_history(p, max_rows=30)
    assert len(h) == 3
