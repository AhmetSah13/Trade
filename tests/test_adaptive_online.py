# -*- coding: utf-8 -*-
"""
Çevrimiçi adaptif durum, kalıcılık, yumuşatma ve sıkıştırma.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.adaptive_state import (
    AdaptiveThresholdState,
    load_adaptive_state,
    merge_adaptive_online_config,
    save_adaptive_state,
    update_online_thresholds,
    _smooth_and_clamp,
)
from src.daily_signal_generator import build_signals_for_effective_date, merge_adaptive_thresholds_config
from src.structural_filter_research import FilterConfig


def test_state_add_day_rolling() -> None:
    st = AdaptiveThresholdState(max_history_days=2)
    st.add_day([{"x": 1}], "2024-01-01")
    st.add_day([{"x": 2}], "2024-01-02")
    st.add_day([{"x": 3}], "2024-01-03")
    assert len(st.history) == 2
    assert st.get_history() == [{"x": 2}, {"x": 3}]


def test_state_same_day_replaces() -> None:
    st = AdaptiveThresholdState(max_history_days=10)
    st.add_day([{"a": 1}], "2024-06-01")
    st.add_day([{"a": 2}], "2024-06-01")
    assert len(st.history) == 1
    assert st.get_history() == [{"a": 2}]


def test_save_load_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "st.json"
    st = AdaptiveThresholdState(max_history_days=5)
    st.add_day([{"signal_date": "2024-01-02", "tier": 1}], "2024-01-02")
    st.last_thresholds = {"global": {"recommended_min_breakout_strength": 0.05}}
    save_adaptive_state(st, p)
    st2 = load_adaptive_state(p, max_history_days=5)
    assert st2.max_history_days == 5
    assert len(st2.history) == 1
    assert st2.last_thresholds["global"]["recommended_min_breakout_strength"] == 0.05


def test_load_corrupt_resets(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{", encoding="utf-8")
    st = load_adaptive_state(p, max_history_days=40)
    assert st.history == []
    assert st.last_thresholds is None
    assert st.max_history_days == 40


def test_smoothing_first_vs_second() -> None:
    b = 0.1
    ma = 1.0
    a = 0.5
    f1 = _smooth_and_clamp(0.5, None, b, a, ma)
    assert abs(f1 - 0.5) < 1e-9
    f2 = _smooth_and_clamp(0.9, 0.5, b, a, ma)
    assert abs(f2 - (0.5 * 0.9 + 0.5 * 0.5)) < 1e-9


def test_clamp_limits_step() -> None:
    b = 0.2
    ma = 0.05
    a = 1.0
    prev = 0.2
    y = _smooth_and_clamp(0.9, prev, b, a, ma)
    assert abs(y - 0.25) < 1e-9


def test_update_online_two_days_smooth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import src.adaptive_state as mod

    gun = pd.Timestamp("2024-04-01")
    s1 = {
        "tier": 1,
        "signal_date": gun,
        "breakout_strength": 0.5,
        "ret_5d": 0.02,
        "max_drawdown_5d": -0.01,
        "market_spy_above_sma50": True,
        "trend_strength": 0.65,
    }

    call_n = [0]

    def fake_regime(**_k):
        call_n[0] += 1
        v = 0.4 if call_n[0] == 1 else 0.6
        return {
            "global": {
                "recommended_min_breakout_strength": v,
                "used_fallback": False,
                "sample_size": 10,
                "confidence": 0.8,
            },
            "bull": {"recommended_min_breakout_strength": v, "used_fallback": False},
            "bear": {"recommended_min_breakout_strength": v, "used_fallback": False},
            "sideways": {"recommended_min_breakout_strength": v, "used_fallback": False},
        }

    monkeypatch.setattr(mod, "compute_regime_adaptive_thresholds", fake_regime)
    st = AdaptiveThresholdState(max_history_days=30)
    ac = merge_adaptive_thresholds_config({"min_samples": 1, "max_adjustment": 0.5, "lookback_days": 30})
    rc = {"min_samples_per_regime": 1}
    update_online_thresholds(
        state=st,
        today_signals=[s1],
        adaptive_config=ac,
        regime_config=rc,
        baseline_min_breakout_strength=0.1,
        as_of_date=gun,
        smoothing_alpha=0.3,
    )
    t0 = float(st.last_thresholds["global"]["recommended_min_breakout_strength"])
    update_online_thresholds(
        state=st,
        today_signals=[s1],
        adaptive_config=ac,
        regime_config=rc,
        baseline_min_breakout_strength=0.1,
        as_of_date=pd.Timestamp("2024-04-02"),
        smoothing_alpha=0.3,
    )
    t1 = float(st.last_thresholds["global"]["recommended_min_breakout_strength"])
    assert t0 == 0.4
    assert abs(t1 - (0.3 * 0.6 + 0.7 * 0.4)) < 1e-9


def test_merge_adaptive_online_defaults() -> None:
    m = merge_adaptive_online_config({"enabled": True})
    assert m["state_path"] == "data/adaptive_state.json"
    assert m["smoothing_alpha"] == 0.3


def test_build_signals_online_once() -> None:
    pkg = {
        "global": {
            "recommended_min_breakout_strength": 0.0,
            "baseline_min_breakout_strength": 0.5,
            "sample_size": 3,
            "confidence": 0.5,
            "used_fallback": False,
        },
        "bull": {"recommended_min_breakout_strength": 0.0, "used_fallback": False},
        "bear": {"recommended_min_breakout_strength": 0.0, "used_fallback": False},
        "sideways": {"recommended_min_breakout_strength": 0.0, "used_fallback": False},
    }
    ix = pd.date_range("2024-07-01", periods=15, freq="B")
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
            "trend_strength": 0.65,
            "rs_score": 0.5,
            "market_spy_above_sma50": True,
            "vol_tradeable": True,
            "alpha_quality_pass": True,
        },
        index=ix,
    )
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    out = build_signals_for_effective_date(
        {"Z": df},
        cfg,
        pd.Timestamp("2024-07-10"),
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.5,
        debug_bypass_structural=True,
        adaptive_thresholds_config=None,
        online_thresholds=pkg,
    )
    assert isinstance(out, list)
