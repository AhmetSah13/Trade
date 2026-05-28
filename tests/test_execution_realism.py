# -*- coding: utf-8 -*-
"""
execution_realism modülü birim testleri.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.execution_realism import (
    EXECUTION_REALISM_LOG_COLUMNS,
    append_execution_realism_log_csv,
    apply_execution_realism_to_positions,
    compute_fill_ratio,
    compute_slippage_bps,
    derive_execution_status,
    merge_execution_realism_config,
    summarize_execution_realism,
    simulate_execution_realism,
    write_execution_realism_log_safe,
)
from src.monitoring_snapshot import build_monitoring_snapshot


def test_execution_realism_disabled_passthrough() -> None:
    cfg = merge_execution_realism_config({"enabled": False})
    pos = [
        {
            "ticker": "X",
            "tier": 1,
            "allocated_capital": 0.2,
            "volume_ratio": 1.5,
            "breakout_strength": 0.5,
        }
    ]
    out = apply_execution_realism_to_positions(pos, cfg)
    assert out[0]["execution_fill_ratio"] == 1.0
    assert out[0]["execution_status"] == "filled"
    assert out[0]["execution_total_cost_bps"] == 0.0
    assert "devre dışı" in str(out[0].get("execution_notes", ""))


def test_compute_fill_ratio_from_volume_ratio() -> None:
    cfg = merge_execution_realism_config({"enabled": True, "liquidity_cap_enabled": True})
    assert compute_fill_ratio({"volume_ratio": 2.5}, cfg) == pytest.approx(1.0)
    assert compute_fill_ratio({"volume_ratio": 1.5}, cfg) == pytest.approx(0.85)
    assert compute_fill_ratio({"volume_ratio": 1.0}, cfg) == pytest.approx(0.65)
    assert compute_fill_ratio({"volume_ratio": 0.6}, cfg) == pytest.approx(0.45)


def test_compute_fill_ratio_vol_tradeable_penalty() -> None:
    cfg = merge_execution_realism_config({"enabled": True})
    r = compute_fill_ratio({"volume_ratio": 3.0, "vol_tradeable": False}, cfg)
    assert r <= 0.35


def test_compute_slippage_bps_tiered() -> None:
    cfg = merge_execution_realism_config({"enabled": True, "base_slippage_bps": 10.0})
    low = compute_slippage_bps({}, 0.4, cfg)
    assert low >= 25.0
    hi = compute_slippage_bps({"breakout_strength": 0.9}, 0.9, cfg)
    assert hi >= 15.0
    pr = compute_slippage_bps({"execution_bucket": "tier2_probation"}, 0.9, cfg)
    assert pr >= 13.0


def test_derive_execution_status() -> None:
    cfg = merge_execution_realism_config({"reject_if_fill_ratio_below": 0.2})
    assert derive_execution_status(1.0, cfg) == "filled"
    assert derive_execution_status(0.5, cfg) == "partial"
    assert derive_execution_status(0.1, cfg) == "rejected"


def test_apply_execution_realism_to_positions_fields() -> None:
    cfg = merge_execution_realism_config(
        {"enabled": True, "spread_bps": 5.0, "reject_if_fill_ratio_below": 0.01}
    )
    pos = [
        {
            "ticker": "A",
            "tier": 1,
            "strategy_type": "breakout",
            "allocated_capital": 0.5,
            "volume_ratio": 2.0,
            "breakout_strength": 0.5,
        }
    ]
    out = apply_execution_realism_to_positions(pos, cfg)
    assert "execution_filled_capital" in out[0]
    assert out[0]["execution_slippage_bps"] is not None


def test_summarize_execution_realism() -> None:
    cfg = merge_execution_realism_config({"enabled": True})
    pos = [
        {
            "ticker": "A",
            "tier": 1,
            "strategy_type": "breakout",
            "allocated_capital": 0.4,
            "volume_ratio": 2.0,
            "breakout_strength": 0.5,
        }
    ]
    out = apply_execution_realism_to_positions(pos, cfg)
    s = summarize_execution_realism(out, cfg)
    assert s["requested_count"] >= 1
    assert "fill_rate" in s


def test_monitoring_snapshot_includes_execution_realism() -> None:
    snap = build_monitoring_snapshot(
        params={"execution_realism_snapshot": {"enabled": True, "summary": {"fill_rate": 0.5}}},
        output_paths={
            "auxiliary": {
                "execution_realism_summary": {
                    "enabled": True,
                    "summary": {
                        "fill_rate": 0.5,
                        "avg_slippage_bps": 18.0,
                        "partial_fill_count": 1,
                        "rejected_count": 0,
                        "total_filled_capital": 0.2,
                    },
                }
            }
        },
    )
    ex = snap["execution_summary"]
    assert ex.get("realism_enabled") is True
    assert ex.get("realism_fill_rate") == 0.5


def test_monitoring_insights_reacts_to_execution_realism() -> None:
    from src.monitoring_insights import derive_risk_insights

    snap = {
        "signal_counts": {},
        "tier_summary": {},
        "execution_summary": {
            "realism_enabled": True,
            "realism_fill_rate": 0.5,
            "realism_avg_slippage_bps": 30.0,
            "realism_rejected_count": 2,
        },
        "risk_summary": {},
        "adaptive_summary": {},
        "strategy_summary": {},
        "probation_summary": {},
        "shadow_summary": {},
    }
    ri = derive_risk_insights(snap)
    assert any("Execution realism" in x or "Yürütüm" in x or "slipaj" in x.lower() for x in ri)


def test_execution_realism_csv_append(tmp_path: Path) -> None:
    p = tmp_path / "execution_realism_log.csv"
    append_execution_realism_log_csv(
        {
            "requested_count": 2,
            "filled_count": 1,
            "partial_fill_count": 1,
            "rejected_count": 0,
            "avg_slippage_bps": 12.0,
            "avg_fill_ratio": 0.8,
            "total_requested_capital": 1.0,
            "total_filled_capital": 0.8,
        },
        run_id="r1",
        signal_date="2026-01-01",
        path=p,
    )
    append_execution_realism_log_csv(
        {
            "requested_count": 1,
            "filled_count": 1,
            "partial_fill_count": 0,
            "rejected_count": 0,
            "avg_slippage_bps": 10.0,
            "avg_fill_ratio": 1.0,
            "total_requested_capital": 0.5,
            "total_filled_capital": 0.5,
        },
        run_id="r2",
        signal_date="2026-01-02",
        path=p,
    )
    with p.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == list(EXECUTION_REALISM_LOG_COLUMNS)
        rows = list(r)
    assert len(rows) == 2


def test_simulate_execution_realism_shape() -> None:
    cfg = merge_execution_realism_config({"enabled": True})
    r = simulate_execution_realism(
        positions=[
            {
                "ticker": "Z",
                "tier": 1,
                "strategy_type": "breakout",
                "allocated_capital": 0.3,
                "volume_ratio": 1.0,
                "breakout_strength": 0.4,
            }
        ],
        config=cfg,
    )
    assert "positions" in r and "summary" in r


def test_write_execution_realism_log_safe_no_raise(tmp_path: Path) -> None:
    write_execution_realism_log_safe({}, run_id="x", signal_date="2026-01-01", reports_dir=tmp_path)
