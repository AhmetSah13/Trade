# -*- coding: utf-8 -*-
"""Tier 2 (koşullu etiket) üretimi ve kapı mantığı testleri."""

from __future__ import annotations

import pandas as pd

from src.daily_signal_generator import (
    TIER_2_CONDITIONAL,
    TIER_3_WATCHLIST,
    _GateEvaluation,
    _build_tier2_signal_row,
    _tier2_conditional_eligible,
    _tier2_conditional_tier_reason,
    build_signals_for_effective_date,
)
from src.structural_filter_research import FilterConfig


def test_tier2_eligible_min_breakout_only():
    g = _GateEvaluation(
        min_breakout_passed=False,
        entry_core_passed=True,
        structural_mask_passed=True,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=False,
        reasons_failed=("min_breakout_strength_failed",),
    )
    assert _tier2_conditional_eligible(g)
    assert _tier2_conditional_tier_reason(g) == "conditional_min_breakout_failed"


def test_tier2_eligible_structural_only():
    g = _GateEvaluation(
        min_breakout_passed=True,
        entry_core_passed=True,
        structural_mask_passed=False,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=False,
        reasons_failed=("structural_mask_failed",),
    )
    assert _tier2_conditional_eligible(g)
    assert _tier2_conditional_tier_reason(g) == "conditional_structural_mask_failed"


def test_tier2_eligible_both_fails():
    g = _GateEvaluation(
        min_breakout_passed=False,
        entry_core_passed=True,
        structural_mask_passed=False,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=False,
        reasons_failed=("min_breakout_strength_failed", "structural_mask_failed"),
    )
    assert _tier2_conditional_eligible(g)
    assert _tier2_conditional_tier_reason(g) == "conditional_multiple_gate_fail"


def test_tier2_not_eligible_when_tradable():
    g = _GateEvaluation(
        min_breakout_passed=True,
        entry_core_passed=True,
        structural_mask_passed=True,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=True,
        reasons_failed=(),
    )
    assert not _tier2_conditional_eligible(g)


def test_tier2_not_eligible_when_entry_core_fails():
    g = _GateEvaluation(
        min_breakout_passed=False,
        entry_core_passed=False,
        structural_mask_passed=True,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=False,
        reasons_failed=("entry_core_failed",),
    )
    assert not _tier2_conditional_eligible(g)


def test_build_tier2_row_fields():
    row = pd.Series(
        {
            "breakout_strength": 0.2,
            "volume_ratio": 2.5,
            "trend_strength": 0.4,
            "rs_score": 0.6,
        }
    )
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    gates = _GateEvaluation(
        min_breakout_passed=False,
        entry_core_passed=True,
        structural_mask_passed=True,
        volume_gate_passed=True,
        raw_breakout=True,
        raw_volume_spike=True,
        breakout_confirmed=True,
        tradable_passed=False,
        reasons_failed=("min_breakout_strength_failed",),
    )
    sig = _build_tier2_signal_row(
        ticker="X",
        bar_date=pd.Timestamp("2024-06-03"),
        row=row,
        cfg=cfg,
        ranking_mode="combined_score",
        breakout=True,
        volume_spike_b=True,
        trend_confirmation=True,
        rsi_oversold=False,
        gates=gates,
        reasons_failed=["min_breakout_strength_failed"],
    )
    assert sig["tier"] == TIER_2_CONDITIONAL
    assert sig["tier_reason"] == "conditional_min_breakout_failed"
    assert "failed_gates" in sig


def test_build_signals_emits_tier2_near_miss(monkeypatch):
    """Tier 1 değil (min breakout fail), çekirdek + onay tamam → Tier 2."""
    monkeypatch.setattr(
        "src.daily_signal_generator._breakout_strength_meets_minimum",
        lambda row, mb: False,
    )
    ix = pd.DatetimeIndex([pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04")])
    base = {
        "Open": 100.0,
        "High": 110.0,
        "Low": 95.0,
        "Volume": 5_000_000.0,
        "PrevAvgVolume20": 1_000_000.0,
        "SMA20": 96.0,
        "SMA50": 90.0,
        "RSI14": 55.0,
        "PrevHigh20": 100.0,
        "breakout_strength": 0.01,
        "volume_ratio": 3.0,
        "trend_strength": 0.5,
        "rs_score": 0.55,
        "market_spy_above_sma50": True,
        "vol_tradeable": True,
        "alpha_quality_pass": True,
    }
    rows = [
        {**base, "Close": 105.0},
        {**base, "Close": 106.0},
    ]
    df = pd.DataFrame(rows, index=ix)
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    out = build_signals_for_effective_date(
        {"TEST": df},
        cfg,
        pd.Timestamp("2024-06-03"),
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.5,
        debug_bypass_structural=True,
        include_watchlist_tier3=True,
        include_tier2_conditional=True,
    )
    tier2 = [s for s in out if int(s.get("tier", 0)) == TIER_2_CONDITIONAL]
    assert len(tier2) == 1
    assert tier2[0]["ticker"] == "TEST"
    assert int(tier2[0]["tier"]) == TIER_2_CONDITIONAL
    assert not any(int(s.get("tier", 0)) == TIER_3_WATCHLIST for s in out)


def test_include_tier2_false_skips_tier2(monkeypatch):
    monkeypatch.setattr(
        "src.daily_signal_generator._breakout_strength_meets_minimum",
        lambda row, mb: False,
    )
    ix = pd.DatetimeIndex([pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04")])
    base = {
        "Open": 100.0,
        "High": 110.0,
        "Low": 95.0,
        "Volume": 5_000_000.0,
        "PrevAvgVolume20": 1_000_000.0,
        "SMA20": 96.0,
        "SMA50": 90.0,
        "RSI14": 55.0,
        "PrevHigh20": 100.0,
        "breakout_strength": 0.01,
        "volume_ratio": 3.0,
        "trend_strength": 0.5,
        "rs_score": 0.55,
        "market_spy_above_sma50": True,
        "vol_tradeable": True,
        "alpha_quality_pass": True,
    }
    rows = [
        {**base, "Close": 105.0},
        {**base, "Close": 106.0},
    ]
    df = pd.DataFrame(rows, index=ix)
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    out = build_signals_for_effective_date(
        {"TEST": df},
        cfg,
        pd.Timestamp("2024-06-03"),
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.5,
        debug_bypass_structural=True,
        include_tier2_conditional=False,
    )
    assert not any(int(s.get("tier", 0)) == TIER_2_CONDITIONAL for s in out)
