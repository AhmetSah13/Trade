# -*- coding: utf-8 -*-
"""
Monitoring insights: durum, içgörü ve çıktı testleri.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from src.monitoring_insights import (
    INSIGHTS_LOG_COLUMNS,
    build_monitoring_insights,
    derive_action_items,
    derive_detected_patterns,
    derive_monitoring_status,
    generate_monitoring_headline,
    load_monitoring_history_csv,
    render_monitoring_insights_markdown,
    write_monitoring_insights_artifacts,
    write_monitoring_insights_safe,
)
from src.monitoring_snapshot import build_monitoring_snapshot


def test_build_monitoring_insights_empty_snapshot() -> None:
    snap: dict = {
        "run_metadata": {},
        "signal_counts": {},
        "tier_summary": {},
        "execution_summary": {},
        "risk_summary": {},
        "adaptive_summary": {},
        "strategy_summary": {},
        "probation_summary": {},
        "shadow_summary": {},
    }
    ins = build_monitoring_insights(snapshot=snap)
    assert ins["status"] in ("healthy", "watch", "warning", "critical")
    assert isinstance(ins["headline"], str) and ins["headline"]
    for k in (
        "summary_bullets",
        "risk_insights",
        "adaptive_insights",
        "strategy_insights",
        "tier_insights",
        "trend_insights",
        "action_items",
        "detected_patterns",
    ):
        assert k in ins
        assert isinstance(ins[k], list)


def test_status_derivation() -> None:
    base = {
        "signal_counts": {"total_signal_rows": 10},
        "tier_summary": {"tier1_count": 5, "tier2_count": 2, "tier3_count": 1},
        "execution_summary": {"selected_position_count": 3},
        "risk_summary": {"throttle_multiplier": 1.0},
        "adaptive_summary": {},
        "strategy_summary": {},
        "probation_summary": {},
        "shadow_summary": {},
    }
    assert derive_monitoring_status(base) == "healthy"

    crit = {
        **base,
        "risk_summary": {**base["risk_summary"], "throttle_multiplier": 0.35},
    }
    assert derive_monitoring_status(crit) == "critical"

    halt = {
        **base,
        "execution_summary": {"selected_position_count": 0},
        "tier_summary": {"tier1_count": 4, "tier2_count": 0, "tier3_count": 0},
        "risk_summary": {
            "throttle_multiplier": 1.0,
            "halt_mode_active": True,
            "risk_engine_enabled": True,
        },
    }
    assert derive_monitoring_status(halt) == "critical"

    warn = {
        **base,
        "risk_summary": {**base["risk_summary"], "throttle_multiplier": 0.65},
        "adaptive_summary": {"adaptive_enabled": True, "adaptive_confidence": 0.1},
    }
    assert derive_monitoring_status(warn) == "warning"

    watch = {
        **base,
        "tier_summary": {"tier1_count": 3, "tier2_count": 10, "tier3_count": 0},
        "risk_summary": {**base["risk_summary"], "recent_avg_return": -0.02},
    }
    assert derive_monitoring_status(watch) == "watch"


def test_headline_generation() -> None:
    snap = build_monitoring_snapshot()
    st = derive_monitoring_status(snap)
    h = generate_monitoring_headline(snap, st)
    assert len(h) > 10
    h2 = generate_monitoring_headline(
        {
            "signal_counts": {},
            "tier_summary": {"tier1_count": 0, "tier2_count": 0, "tier3_count": 0},
            "execution_summary": {},
            "risk_summary": {"throttle_multiplier": 0.5},
            "adaptive_summary": {},
            "strategy_summary": {},
            "probation_summary": {},
            "shadow_summary": {},
        },
        "warning",
    )
    assert "temkinli" in h2.lower() or "throttle" in h2.lower()


def test_detected_patterns() -> None:
    snap = {
        "signal_counts": {"total_signal_rows": 20},
        "tier_summary": {"tier1_count": 2, "tier2_count": 12, "tier3_count": 0},
        "execution_summary": {"selected_position_count": 1},
        "risk_summary": {
            "throttle_multiplier": 0.9,
            "post_risk_weight_cap_enabled": True,
            "post_risk_weight_cap_feasible": False,
        },
        "adaptive_summary": {"adaptive_enabled": True, "adaptive_confidence": 0.1},
        "strategy_summary": {
            "strategy_risk_budget_weights": {"a": 0.9},
            "strategy_weights": {},
        },
        "probation_summary": {"probation_enabled": True, "probation_selected_count": 1},
        "shadow_summary": {
            "shadow_enabled": True,
            "shadow_selected_count": 2,
            "shadow_portfolio_ret_5d": 0.02,
        },
    }
    pats = derive_detected_patterns(snap)
    assert "low_tier1_high_tier2" in pats
    assert "adaptive_low_confidence" in pats
    assert "strategy_concentration" in pats
    assert "risk_cap_not_feasible" in pats
    assert "probation_active" in pats


def test_action_items_generation() -> None:
    snap = {
        "signal_counts": {},
        "tier_summary": {"tier1_count": 4, "tier2_count": 12, "tier3_count": 0},
        "execution_summary": {"selected_position_count": 0},
        "risk_summary": {"throttle_multiplier": 0.5},
        "adaptive_summary": {"adaptive_enabled": True, "adaptive_confidence": 0.2},
        "strategy_summary": {"strategy_risk_budget_enabled": True, "strategy_risk_budget_weights": {"x": 0.85}},
        "probation_summary": {},
        "shadow_summary": {},
    }
    acts = derive_action_items(snap)
    assert any("Tier 2" in a or "gate" in a.lower() for a in acts)
    assert any("Adaptive" in a or "eşik" in a for a in acts)
    assert any("Risk onay" in a or "karşılaştır" in a for a in acts)


def test_trend_insights_from_history() -> None:
    snap = build_monitoring_snapshot(
        params={"effective_date": "2026-03-10"},
        output_paths={"auxiliary": {"signal_date": "2026-03-10"}},
    )
    snap["run_metadata"]["run_id"] = "run_current"
    hist = [
        {"run_id": "a", "tier1_count": "10", "selected_position_count": "5", "throttle_multiplier": "1"},
        {"run_id": "b", "tier1_count": "9", "selected_position_count": "5", "throttle_multiplier": "1"},
        {"run_id": "c", "tier1_count": "8", "selected_position_count": "5", "throttle_multiplier": "1"},
    ]
    from src.monitoring_insights import derive_trend_insights

    tr = derive_trend_insights(snap, hist + [{"run_id": "run_current", "tier1_count": "2"}])
    assert isinstance(tr, list)


def test_monitoring_insights_markdown_output() -> None:
    ins = build_monitoring_insights(snapshot=build_monitoring_snapshot())
    md = render_monitoring_insights_markdown(ins)
    assert "# İzleme içgörüleri" in md
    assert "## Durum" in md
    assert "## Trend içgörüleri" in md


def test_monitoring_insights_csv_append(tmp_path: Path) -> None:
    snap = build_monitoring_snapshot()
    snap["run_metadata"]["run_id"] = "rid_csv"
    ins = build_monitoring_insights(snapshot=snap)
    p = tmp_path / "log.csv"
    write_monitoring_insights_artifacts(ins, snap, reports_dir=tmp_path)
    alt = build_monitoring_insights(snapshot=snap)
    alt["status"] = "watch"
    from src.monitoring_insights import append_monitoring_insights_log_csv

    append_monitoring_insights_log_csv(alt, snap, p)
    with p.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == list(INSIGHTS_LOG_COLUMNS)
        rows = list(r)
    assert len(rows) == 1

    full = tmp_path / "monitoring_insights_log.csv"
    rows2 = list(csv.DictReader(full.open(encoding="utf-8")))
    assert len(rows2) >= 1


def test_safe_writer_does_not_break_pipeline() -> None:
    with patch("src.monitoring_insights.build_monitoring_insights", side_effect=RuntimeError("x")):
        write_monitoring_insights_safe(snapshot={"run_metadata": {"run_id": "hata_testi"}})


def test_load_monitoring_history_csv_missing(tmp_path: Path) -> None:
    assert load_monitoring_history_csv(tmp_path / "yok.csv") == []
