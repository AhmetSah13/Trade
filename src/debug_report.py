# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def build_daily_debug_report(
    date,
    vix_value,
    vix_threshold,
    earnings_match_count,
    pead_pass_count,
    total_signals_before_filter,
    total_signals_after_filter,
    halted_by_risk_engine,
    signals_high: int = 0,
    signals_medium: int = 0,
    signals_low: int = 0,
    signals_blocked_by_vix_per_tier: Optional[Dict[str, int]] = None,
    signals_price_total: int = 0,
    signals_price_medium: int = 0,
    signals_price_low: int = 0,
):
    blok = signals_blocked_by_vix_per_tier if signals_blocked_by_vix_per_tier is not None else {}
    return {
        "date": str(date),
        "vix": vix_value,
        "vix_threshold": vix_threshold,
        "earnings_match_count": earnings_match_count,
        "pead_pass_count": pead_pass_count,
        "signals_before_filter": total_signals_before_filter,
        "signals_after_filter": total_signals_after_filter,
        "risk_halted": halted_by_risk_engine,
        "signals_high": int(signals_high),
        "signals_medium": int(signals_medium),
        "signals_low": int(signals_low),
        "signals_blocked_by_vix_per_tier": dict(blok),
        "signals_price_total": int(signals_price_total),
        "signals_price_medium": int(signals_price_medium),
        "signals_price_low": int(signals_price_low),
    }


def save_daily_debug_report(report: Dict[str, Any], output_dir: Path | str = "outputs/reports") -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = str(report.get("date", "")).replace("-", "")
    if not date_str:
        date_str = "unknown"
    out_path = out_dir / f"daily_debug_{date_str}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return out_path
