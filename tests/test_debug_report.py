# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

from src.debug_report import build_daily_debug_report, save_daily_debug_report


def test_build_daily_debug_report_structure() -> None:
    report = build_daily_debug_report(
        date="2026-03-24",
        vix_value=18.2,
        vix_threshold=20.0,
        earnings_match_count=7,
        pead_pass_count=2,
        total_signals_before_filter=5,
        total_signals_after_filter=3,
        halted_by_risk_engine=False,
    )
    expected_keys = {
        "date",
        "vix",
        "vix_threshold",
        "earnings_match_count",
        "pead_pass_count",
        "signals_before_filter",
        "signals_after_filter",
        "risk_halted",
        "signals_high",
        "signals_medium",
        "signals_low",
        "signals_blocked_by_vix_per_tier",
        "signals_price_total",
        "signals_price_medium",
        "signals_price_low",
    }
    assert set(report.keys()) == expected_keys
    assert report["date"] == "2026-03-24"
    assert report["vix"] == 18.2
    assert report["risk_halted"] is False
    assert report["signals_high"] == 0
    assert report["signals_medium"] == 0
    assert report["signals_low"] == 0
    assert report["signals_blocked_by_vix_per_tier"] == {}
    assert report["signals_price_total"] == 0
    assert report["signals_price_medium"] == 0
    assert report["signals_price_low"] == 0


def test_save_daily_debug_report_creates_file_and_fields(tmp_path: Path) -> None:
    report = build_daily_debug_report(
        date="2026-03-24",
        vix_value=21.0,
        vix_threshold=20.0,
        earnings_match_count=0,
        pead_pass_count=0,
        total_signals_before_filter=0,
        total_signals_after_filter=0,
        halted_by_risk_engine=True,
    )
    out_path = save_daily_debug_report(report, output_dir=tmp_path)
    assert out_path.exists()
    assert out_path.name == "daily_debug_20260324.json"
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["vix"] == 21.0
    assert loaded["earnings_match_count"] == 0
    assert loaded["signals_after_filter"] == 0
    assert loaded["risk_halted"] is True
