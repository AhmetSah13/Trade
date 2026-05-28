# -*- coding: utf-8 -*-
"""
Monitoring snapshot: şema, türetme ve çıktı üretimi testleri.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from src.monitoring_snapshot import (
    KEY_METRICS_CSV_COLUMNS,
    append_monitoring_key_metrics_csv,
    build_monitoring_snapshot,
    derive_monitoring_warnings,
    render_monitoring_markdown,
    try_write_pipeline_monitoring_snapshot,
    write_monitoring_artifacts,
    write_monitoring_artifacts_safe,
)

BEKLENEN_UST_ANAHARLAR = (
    "run_metadata",
    "signal_counts",
    "tier_summary",
    "execution_summary",
    "risk_summary",
    "adaptive_summary",
    "strategy_summary",
    "probation_summary",
    "shadow_summary",
    "output_files",
    "warnings",
)


def test_build_monitoring_snapshot_empty_inputs() -> None:
    snap = build_monitoring_snapshot()
    for k in BEKLENEN_UST_ANAHARLAR:
        assert k in snap
    assert isinstance(snap["run_metadata"], dict)
    assert snap["signal_counts"]["total_signal_rows"] == 0
    assert snap["tier_summary"]["tier1_count"] == 0
    assert isinstance(snap["warnings"], list)


def test_build_monitoring_snapshot_counts() -> None:
    satirlar = [
        {"tier": 1, "ticker": "AAA"},
        {"tier": 1, "ticker": "BBB"},
        {"tier": 2, "ticker": "CCC"},
    ]
    df = pd.DataFrame(
        {
            "tier": [1, 1, 2],
            "allocated_capital": [0.2, 0.3, 0.0],
            "raw_allocated_capital": [0.2, 0.3, 0.0],
            "weight": [0.2, 0.3, 0.0],
            "risk_adjusted_weight": [0.18, 0.28, 0.0],
            "execution_bucket": ["tier1", "tier1", "tier2_probation"],
        }
    )
    snap = build_monitoring_snapshot(
        signal_rows=satirlar,
        final_df=df,
        params={"initial_capital": 1.0},
        output_paths={"output_csv": Path("/tmp/x.csv")},
    )
    assert snap["signal_counts"]["total_signal_rows"] == 3
    assert snap["signal_counts"]["total_final_rows"] == 3
    assert snap["tier_summary"]["tier1_count"] == 2
    assert snap["tier_summary"]["tier2_count"] == 1
    assert snap["tier_summary"]["tier3_count"] == 0
    ex = snap["execution_summary"]
    assert ex["selected_position_count"] == 2
    assert ex["tier1_execution_count"] == 2
    assert pytest.approx(ex["total_allocated_capital"] or 0) == 0.5
    assert ex["execution_bucket_counts"].get("tier1") == 2


def test_build_monitoring_snapshot_risk_fields() -> None:
    params = {
        "risk_engine": {"enabled": True, "use_post_risk_weight_cap": True},
        "risk_engine_snapshot": {
            "enabled": True,
            "rejections": {"sector": 2, "correlation": 1, "pattern": 3},
            "post_risk_weight_cap": {"enabled": True, "applied": False, "feasible": True},
        },
        "risk_throttle_snapshot": {
            "enabled": True,
            "throttle_multiplier": 0.35,
            "throttle_reason": "drawdown_limit_breached",
            "current_drawdown": 0.12,
            "recent_avg_return": -0.01,
        },
        "risk_sizing": {"enabled": True},
        "risk_sizing_snapshot": {"enabled": True, "applied": True},
    }
    snap = build_monitoring_snapshot(params=params)
    r = snap["risk_summary"]
    assert r["risk_rejections_sector"] == 2
    assert r["risk_rejections_correlation"] == 1
    assert r["risk_rejections_pattern"] == 3
    assert r["throttle_multiplier"] == pytest.approx(0.35)
    assert r["throttle_reason"] == "drawdown_limit_breached"
    assert r["risk_sizing_applied"] is True


def test_build_monitoring_snapshot_strategy_fields() -> None:
    params = {
        "meta_strategy": {"enabled": True},
        "strategies": [
            {"name": "mom", "enabled": True},
            {"name": "mr", "enabled": True},
        ],
        "strategy_weights": {"mom": 0.55, "mr": 0.45},
        "strategy_performance": {
            "mom": {
                "avg_ret_5d": 0.015,
                "win_rate_5d": 0.6,
                "avg_drawdown": -0.04,
                "signal_count": 12,
            },
            "mr": {
                "avg_ret_5d": 0.005,
                "win_rate_5d": 0.5,
                "avg_drawdown": -0.02,
                "signal_count": 8,
            },
        },
        "strategy_risk_budget": {"enabled": True},
        "strategy_risk_budget_snapshot": {"weights": {"mom": 0.5, "mr": 0.5}},
        "adaptive_thresholds": {"enabled": True},
        "adaptive_thresholds_snapshot": {
            "baseline_min_breakout_strength": 0.5,
            "recommended_min_breakout_strength": 0.52,
            "confidence": 0.5,
            "sample_size": 40,
        },
    }
    snap = build_monitoring_snapshot(params=params)
    s = snap["strategy_summary"]
    assert s["meta_strategy_enabled"] is True
    assert s["strategy_count"] == 2
    assert set(s["enabled_strategy_names"]) == {"mom", "mr"}
    assert s["top_strategy_by_weight"] == "mom"
    assert s["top_strategy_by_performance"] == "mom"
    perf = s["strategy_performance_summary"]
    assert perf["mom"]["signal_count"] == 12
    assert perf["mom"]["avg_ret_5d"] == pytest.approx(0.015)


def test_derive_monitoring_warnings() -> None:
    u1 = derive_monitoring_warnings(
        {
            "signal_counts": {"total_signal_rows": 5},
            "tier_summary": {"tier1_count": 0, "tier2_count": 0},
            "risk_summary": {"throttle_multiplier": 1.0},
            "adaptive_summary": {},
            "strategy_summary": {},
        }
    )
    assert any("Tier 1" in x for x in u1)

    u2 = derive_monitoring_warnings(
        {
            "signal_counts": {},
            "tier_summary": {"tier1_count": 1, "tier2_count": 10},
            "risk_summary": {"throttle_multiplier": 0.4},
            "adaptive_summary": {},
            "strategy_summary": {},
        }
    )
    assert any("throttle" in x.lower() or "Throttle" in x for x in u2) or any(
        "düşürüyor" in x for x in u2
    )
    assert any("Tier 2" in x for x in u2)

    u3 = derive_monitoring_warnings(
        {
            "signal_counts": {},
            "tier_summary": {},
            "risk_summary": {},
            "adaptive_summary": {"adaptive_enabled": True, "adaptive_confidence": 0.1},
            "strategy_summary": {},
        }
    )
    assert any("güven" in x.lower() for x in u3)

    u4 = derive_monitoring_warnings(
        {
            "signal_counts": {},
            "tier_summary": {},
            "risk_summary": {},
            "adaptive_summary": {},
            "strategy_summary": {
                "strategy_risk_budget_enabled": True,
                "strategy_risk_budget_weights": {"a": 0.95},
            },
        }
    )
    assert any("konsantrasyon" in x.lower() for x in u4)

    u5 = derive_monitoring_warnings(
        {
            "signal_counts": {},
            "tier_summary": {},
            "risk_summary": {
                "post_risk_weight_cap_enabled": True,
                "post_risk_weight_cap_feasible": False,
            },
            "adaptive_summary": {},
            "strategy_summary": {},
        }
    )
    assert any("tavan" in x or "ağırlık" in x for x in u5)

    u6 = derive_monitoring_warnings(
        {
            "signal_counts": {},
            "tier_summary": {},
            "risk_summary": {"risk_sizing_enabled": True, "risk_sizing_applied": False},
            "adaptive_summary": {},
            "strategy_summary": {},
        }
    )
    assert any("boyutlandırma" in x.lower() for x in u6)


def test_monitoring_markdown_generation() -> None:
    snap = build_monitoring_snapshot()
    md = render_monitoring_markdown(snap)
    assert "# İzleme özeti" in md
    assert "## Çalıştırma üst verileri" in md
    assert "## Sinyal ve tier özeti" in md
    assert "## Uyarılar" in md


def test_monitoring_key_metrics_csv_append(tmp_path: Path) -> None:
    csv_yol = tmp_path / "monitoring_key_metrics.csv"
    s1 = build_monitoring_snapshot(
        params={"effective_date": "2026-01-15"},
        output_paths={"auxiliary": {"signal_date": "2026-01-15"}},
    )
    s1["run_metadata"]["run_id"] = "run_a"
    s1["tier_summary"]["tier1_count"] = 1
    append_monitoring_key_metrics_csv(s1, csv_yol)
    s2 = build_monitoring_snapshot(
        params={"effective_date": "2026-01-16"},
        output_paths={"auxiliary": {"signal_date": "2026-01-16"}},
    )
    s2["run_metadata"]["run_id"] = "run_b"
    s2["tier_summary"]["tier1_count"] = 2
    append_monitoring_key_metrics_csv(s2, csv_yol)

    with csv_yol.open(encoding="utf-8") as f:
        okuyucu = csv.DictReader(f)
        assert okuyucu.fieldnames == list(KEY_METRICS_CSV_COLUMNS)
        satirlar = list(okuyucu)
    assert len(satirlar) == 2
    assert satirlar[0]["run_id"] == "run_a"
    assert satirlar[1]["run_id"] == "run_b"


def test_write_monitoring_artifacts_safe_no_raise() -> None:
    write_monitoring_artifacts_safe(signal_rows=None, final_df="not_a_df", params=None)


def test_write_monitoring_artifacts_roundtrip(tmp_path: Path) -> None:
    snap = build_monitoring_snapshot(params={"effective_date": "2026-03-01"})
    yazilan = write_monitoring_artifacts(snap, reports_dir=tmp_path)
    assert (tmp_path / "monitoring_snapshot.json").is_file()
    assert (tmp_path / "monitoring_snapshot.md").is_file()
    assert yazilan.get("csv") and Path(yazilan["csv"]).is_file()


def test_pipeline_snapshot_merges_outcome_summary_when_present(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # minimal latest_signals.csv (boş olmayan)
    pd.DataFrame([{"ticker": "AAA", "signal_date": "2026-03-01", "tier": 1}]).to_csv(
        state_dir / "latest_signals.csv", index=False
    )

    (reports_dir / "outcome_engine_summary.json").write_text(
        json.dumps(
            {
                "total_rows": 10,
                "realized_count": 4,
                "pending_count": 3,
                "failed_count": 2,
                "no_execution_count": 1,
                "avg_realized_return": 0.0123,
                "expand_count": 5,
                "expand_realized_count": 2,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    try_write_pipeline_monitoring_snapshot(state_dir=state_dir, summary_row={}, reports_dir=reports_dir)
    snap_path = reports_dir / "monitoring_snapshot.json"
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    es = snap.get("execution_summary") or {}
    assert es.get("outcome_total_rows") == 10
    assert es.get("outcome_realized_count") == 4
    assert es.get("outcome_pending_count") == 3
    assert es.get("outcome_failed_count") == 2
    assert es.get("outcome_no_execution_count") == 1
    assert es.get("outcome_avg_realized_return") == pytest.approx(0.0123)
    assert es.get("outcome_expand_count") == 5
    assert es.get("outcome_expand_realized_count") == 2


def test_pipeline_snapshot_outcome_fields_graceful_when_missing(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{"ticker": "AAA", "signal_date": "2026-03-01", "tier": 1}]).to_csv(
        state_dir / "latest_signals.csv", index=False
    )

    # outcome_engine_summary.json yok
    try_write_pipeline_monitoring_snapshot(state_dir=state_dir, summary_row={}, reports_dir=reports_dir)
    snap_path = reports_dir / "monitoring_snapshot.json"
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    es = snap.get("execution_summary") or {}
    # Nötr varsayılanlar yazılmış olmalı
    assert es.get("outcome_total_rows") == 0
    assert es.get("outcome_realized_count") == 0
    assert es.get("outcome_pending_count") == 0
    assert es.get("outcome_failed_count") == 0
    assert es.get("outcome_no_execution_count") == 0
    assert es.get("outcome_avg_realized_return") is None
    assert es.get("outcome_expand_count") == 0
    assert es.get("outcome_expand_realized_count") == 0
