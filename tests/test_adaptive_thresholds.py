# -*- coding: utf-8 -*-
"""
Adaptif min_breakout_strength yardımcıları ve build_signals entegrasyonu.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.adaptive_thresholds import compute_adaptive_thresholds
from src.daily_signal_generator import (
    TIER_1_TRADABLE,
    TIER_2_CONDITIONAL,
    build_signals_for_effective_date,
    merge_adaptive_thresholds_config,
)
from src.structural_filter_research import FilterConfig


def _gun(i: int) -> pd.Timestamp:
    return pd.Timestamp("2024-01-02") + pd.Timedelta(days=i)


def test_adaptive_threshold_computed() -> None:
    """Grid üzerinde en iyi eşik seçilir; metrik özet dolu."""
    sinyaller = []
    for i in range(60):
        sinyaller.append(
            {
                "tier": TIER_1_TRADABLE,
                "signal_date": _gun(i),
                "breakout_strength": 0.05 if i < 30 else 0.5,
                "ret_5d": 0.02 if i < 30 else -0.01,
                "max_drawdown_5d": -0.02,
            }
        )
    sonuc = compute_adaptive_thresholds(
        signals=sinyaller,
        lookback_days=120,
        min_samples=10,
        baseline_min_breakout_strength=0.1,
        max_adjustment=0.5,
        confidence_floor=0.0,
        as_of_date=_gun(59),
    )
    assert sonuc["sample_size"] >= 10
    assert sonuc.get("recommended_min_breakout_strength") is not None
    assert "metric_summary" in sonuc


def test_fallback_insufficient_samples() -> None:
    """Örnek azsa baseline’a düşer."""
    az = [
        {
            "tier": TIER_1_TRADABLE,
            "signal_date": _gun(0),
            "breakout_strength": 0.2,
            "ret_5d": 0.01,
            "max_drawdown_5d": -0.01,
        }
    ]
    sonuc = compute_adaptive_thresholds(
        signals=az,
        min_samples=50,
        baseline_min_breakout_strength=0.15,
        as_of_date=_gun(0),
    )
    assert sonuc["fallback_reason"] == "insufficient_samples"
    assert abs(float(sonuc["recommended_min_breakout_strength"]) - 0.15) < 1e-9


def test_max_adjustment_clamp() -> None:
    """Öneri baseline ± max_adjustment ile sınırlanır."""
    sinyaller = []
    for i in range(80):
        sinyaller.append(
            {
                "tier": TIER_2_CONDITIONAL,
                "signal_date": _gun(i),
                "breakout_strength": float(i) / 100.0,
                "ret_5d": 0.03,
                "max_drawdown_5d": -0.01,
            }
        )
    sonuc = compute_adaptive_thresholds(
        signals=sinyaller,
        lookback_days=200,
        min_samples=20,
        baseline_min_breakout_strength=0.2,
        max_adjustment=0.1,
        confidence_floor=0.0,
        as_of_date=_gun(79),
    )
    if not sonuc.get("used_fallback"):
        rec = float(sonuc["recommended_min_breakout_strength"])
        assert 0.1 - 1e-9 <= rec <= 0.3 + 1e-9


def test_confidence_in_range() -> None:
    """Güven 0..1 aralığında."""
    sinyaller = []
    for i in range(55):
        sinyaller.append(
            {
                "tier": TIER_1_TRADABLE,
                "signal_date": _gun(i),
                "breakout_strength": 0.1 + (i % 10) * 0.01,
                "ret_5d": 0.01,
                "max_drawdown_5d": -0.015,
            }
        )
    sonuc = compute_adaptive_thresholds(
        signals=sinyaller,
        min_samples=30,
        baseline_min_breakout_strength=0.05,
        max_adjustment=0.2,
        confidence_floor=0.0,
        as_of_date=_gun(54),
    )
    c = float(sonuc.get("confidence") or 0.0)
    assert 0.0 <= c <= 1.0


def test_merge_adaptive_config_defaults() -> None:
    """Birleştirme eksik anahtarları doldurur."""
    m = merge_adaptive_thresholds_config({"enabled": True})
    assert m["lookback_days"] == 30
    assert m["enabled"] is True


def test_build_signals_adaptive_uses_recommended(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adaptive açıkken compute çıktısı Tier 2/3 min için kullanılır (mock)."""
    import src.daily_signal_generator as dsg

    def fake_compute(**_kwargs):
        return {
            "recommended_min_breakout_strength": 0.0,
            "baseline_min_breakout_strength": 0.99,
            "sample_size": 99,
            "metric_summary": {"avg_ret_5d": 0.01},
            "confidence": 0.95,
            "analysis_tier1": {},
            "analysis_tier2": {},
            "analysis_combined": {},
            "used_fallback": False,
            "fallback_reason": None,
            "raw_best_threshold": 0.0,
        }

    monkeypatch.setattr(dsg, "compute_adaptive_thresholds", fake_compute)
    monkeypatch.setattr(
        dsg,
        "_adaptive_calibration_trading_dates",
        lambda *_a, **_k: [pd.Timestamp("2024-06-03").normalize()],
    )

    ix = pd.date_range("2024-06-01", periods=30, freq="B")
    df = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 110.0,
            "Low": 95.0,
            "Close": 105.0,
            "Volume": 5e6,
            "PrevAvgVolume20": 1e6,
            "SMA20": 96.0,
            "SMA50": 90.0,
            "RSI14": 55.0,
            "PrevHigh20": 100.0,
            "breakout_strength": 0.02,
            "volume_ratio": 3.0,
            "trend_strength": 0.5,
            "rs_score": 0.55,
            "market_spy_above_sma50": True,
            "vol_tradeable": True,
            "alpha_quality_pass": True,
        },
        index=ix,
    )
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    data = {"TST": df}
    for tk, dfr in data.items():
        data[tk] = dfr
    ed = pd.Timestamp("2024-06-03")
    dbg: dict = {}
    out = build_signals_for_effective_date(
        data,
        cfg,
        ed,
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.99,
        debug_bypass_structural=True,
        include_watchlist_tier3=True,
        include_tier2_conditional=True,
        include_forward_outcomes=False,
        adaptive_thresholds_config={
            "enabled": True,
            "lookback_days": 5,
            "min_samples": 1,
            "max_adjustment": 1.0,
            "confidence_floor": 0.0,
        },
        adaptive_debug=dbg,
    )
    assert dbg.get("recommended_min_breakout_strength") == 0.0
    assert isinstance(out, list)
