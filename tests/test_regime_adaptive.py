# -*- coding: utf-8 -*-
"""
Rejim tespiti, rejim bazlı adaptif eşikler ve build_signals entegrasyonu.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.adaptive_thresholds import compute_regime_adaptive_thresholds, get_effective_threshold
from src.daily_signal_generator import (
    TIER_1_TRADABLE,
    TIER_2_CONDITIONAL,
    build_signals_for_effective_date,
    merge_regime_adaptive_config,
)
from src.regime_detection import detect_market_regime
from src.structural_filter_research import FilterConfig


def test_detect_market_regime_kurallar() -> None:
    assert detect_market_regime(row={"market_spy_above_sma50": True, "trend_strength": 0.7}) == "bull"
    assert detect_market_regime(row={"market_spy_above_sma50": False, "trend_strength": 0.2}) == "bear"
    assert detect_market_regime(row={"market_spy_above_sma50": True, "trend_strength": 0.5}) == "sideways"
    assert detect_market_regime(row={"market_spy_above_sma50": False, "trend_strength": 0.5}) == "sideways"


def test_regime_sinyal_gruplari_ve_global_anahtarlar() -> None:
    gun = pd.Timestamp("2024-03-01")
    ortak = {"ret_5d": 0.02, "max_drawdown_5d": -0.01, "signal_date": gun}
    bull_s = {"tier": TIER_1_TRADABLE, "breakout_strength": 0.5, "market_spy_above_sma50": True, "trend_strength": 0.65, **ortak}
    bear_s = {"tier": TIER_2_CONDITIONAL, "breakout_strength": 0.4, "market_spy_above_sma50": False, "trend_strength": 0.3, **ortak}
    sw_s = {"tier": TIER_1_TRADABLE, "breakout_strength": 0.45, "market_spy_above_sma50": True, "trend_strength": 0.5, **ortak}
    paket = compute_regime_adaptive_thresholds(
        signals=[bull_s, bear_s, sw_s],
        lookback_days=30,
        min_samples=2,
        min_samples_per_regime=1,
        baseline_min_breakout_strength=0.1,
        max_adjustment=0.5,
        confidence_floor=0.0,
        as_of_date=gun,
    )
    assert set(paket.keys()) == {"global", "bull", "bear", "sideways"}
    for k in ("global", "bull", "bear", "sideways"):
        assert "recommended_min_breakout_strength" in paket[k]


def test_get_effective_fallback_global_ve_baseline() -> None:
    baz = 0.2
    paket = {
        "global": {"recommended_min_breakout_strength": 0.35, "used_fallback": False},
        "bull": {"recommended_min_breakout_strength": 0.99, "used_fallback": True},
        "bear": {},
        "sideways": {},
    }
    assert abs(get_effective_threshold(regime="bull", thresholds=paket, baseline_min_breakout_strength=baz) - 0.35) < 1e-9
    assert (
        abs(
            get_effective_threshold(
                regime="bull",
                thresholds=paket,
                baseline_min_breakout_strength=baz,
                fallback_to_global=False,
            )
            - baz
        )
        < 1e-9
    )
    saf = {
        "global": {"recommended_min_breakout_strength": 0.11, "used_fallback": False},
        "bull": {"recommended_min_breakout_strength": 0.05, "used_fallback": False},
    }
    assert abs(get_effective_threshold(regime="bull", thresholds=saf, baseline_min_breakout_strength=baz) - 0.05) < 1e-9


def test_merge_regime_adaptive_defaults() -> None:
    m = merge_regime_adaptive_config({"enabled": True})
    assert m["fallback_to_global"] is True
    assert m["min_samples_per_regime"] == 20


def test_build_signals_regime_snap_dolu(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.daily_signal_generator as dsg

    def fake_regime_pkg(**_k):
        z = {
            "recommended_min_breakout_strength": 0.5,
            "used_fallback": False,
            "sample_size": 7,
            "confidence": 0.6,
        }
        return {"global": dict(z), "bull": dict(z), "bear": dict(z), "sideways": dict(z)}

    monkeypatch.setattr(dsg, "compute_regime_adaptive_thresholds", fake_regime_pkg)
    monkeypatch.setattr(
        dsg,
        "_adaptive_calibration_trading_dates",
        lambda *_a, **_k: [pd.Timestamp("2024-06-03").normalize()],
    )

    ix = pd.date_range("2024-06-01", periods=30, freq="B")
    ortak = {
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
        "rs_score": 0.55,
        "vol_tradeable": True,
        "alpha_quality_pass": True,
    }
    df_bull = pd.DataFrame({**ortak, "trend_strength": 0.65, "market_spy_above_sma50": True}, index=ix)
    df_bear = pd.DataFrame({**ortak, "trend_strength": 0.3, "market_spy_above_sma50": False}, index=ix)
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    ed = pd.Timestamp("2024-06-03")
    regime_snap: dict = {}
    build_signals_for_effective_date(
        {"BULL": df_bull, "BEAR": df_bear},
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
        adaptive_debug={},
        regime_adaptive_config={"enabled": True, "min_samples_per_regime": 1, "fallback_to_global": True},
        regime_thresholds_debug=regime_snap,
    )
    assert set(regime_snap.keys()) == {"global", "bull", "bear", "sideways"}
    assert regime_snap["bull"]["sample_size"] == 7


def test_build_signals_satir_basina_rejim_esik_cagrisi(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.daily_signal_generator as dsg

    def fake_regime_pkg(**_k):
        g = {"recommended_min_breakout_strength": 0.1, "used_fallback": False, "sample_size": 5, "confidence": 0.5}
        return {"global": g, "bull": g, "bear": g, "sideways": g}

    gorulen: list = []

    def fake_get_eff(*, regime: str, **kw):  # noqa: ANN003
        gorulen.append(regime)
        return 0.05

    monkeypatch.setattr(dsg, "compute_regime_adaptive_thresholds", fake_regime_pkg)
    monkeypatch.setattr(dsg, "get_effective_threshold", fake_get_eff)
    monkeypatch.setattr(
        dsg,
        "_adaptive_calibration_trading_dates",
        lambda *_a, **_k: [pd.Timestamp("2024-06-03").normalize()],
    )
    ix = pd.date_range("2024-06-01", periods=15, freq="B")
    ortak = {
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
        "rs_score": 0.5,
        "vol_tradeable": True,
        "alpha_quality_pass": True,
    }
    df_bull = pd.DataFrame({**ortak, "trend_strength": 0.65, "market_spy_above_sma50": True}, index=ix)
    df_bear = pd.DataFrame({**ortak, "trend_strength": 0.3, "market_spy_above_sma50": False}, index=ix)
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    build_signals_for_effective_date(
        {"B1": df_bull, "B2": df_bear},
        cfg,
        pd.Timestamp("2024-06-03"),
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.99,
        debug_bypass_structural=True,
        adaptive_thresholds_config={"enabled": True, "lookback_days": 3, "min_samples": 1, "confidence_floor": 0.0},
        regime_adaptive_config={"enabled": True, "min_samples_per_regime": 1},
        regime_thresholds_debug={},
    )
    assert "bull" in gorulen and "bear" in gorulen


def test_build_signals_regime_snap_icerik(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.daily_signal_generator as dsg

    def fake_regime_pkg(**_k):
        g = {"recommended_min_breakout_strength": 0.5, "used_fallback": False, "sample_size": 3, "confidence": 0.4}
        return {"global": g, "bull": dict(g), "bear": dict(g), "sideways": dict(g)}

    monkeypatch.setattr(dsg, "compute_regime_adaptive_thresholds", fake_regime_pkg)
    monkeypatch.setattr(
        dsg,
        "_adaptive_calibration_trading_dates",
        lambda *_a, **_k: [pd.Timestamp("2024-06-03").normalize()],
    )
    ix = pd.date_range("2024-06-01", periods=10, freq="B")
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
            "breakout_strength": 0.5,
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
    rsnap: dict = {}
    build_signals_for_effective_date(
        {"X": df},
        cfg,
        pd.Timestamp("2024-06-03"),
        "breakout_volume_confirmed",
        "combined_score",
        True,
        1.2,
        0.01,
        debug_bypass_structural=True,
        adaptive_thresholds_config={"enabled": True, "lookback_days": 3, "min_samples": 1, "confidence_floor": 0.0},
        regime_adaptive_config={"enabled": True, "min_samples_per_regime": 1},
        regime_thresholds_debug=rsnap,
    )
    assert rsnap.get("global", {}).get("sample_size") == 3
