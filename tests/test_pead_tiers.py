# -*- coding: utf-8 -*-
from __future__ import annotations

import pandas as pd

from src.portfolio_engine import PortfolioEngine
from src.shadow_tracker import ShadowTracker
from src.signals import (
    count_pead_vix_blocks_per_tier,
    resolve_pead_tier,
    tier_matches_pead,
)


def test_tier_matches_surprise_ve_momentum() -> None:
    yuksek = {
        "surprise_min": 0.05,
        "mom20_min": -0.10,
        "mom20_max": 0.0,
        "vix_max": 20,
        "weight_multiplier": 1.0,
    }
    assert tier_matches_pead(6.0, -5.0, 18.0, yuksek) is True
    assert tier_matches_pead(4.0, -5.0, 18.0, yuksek) is False
    assert tier_matches_pead(6.0, -5.0, 22.0, yuksek) is False


def test_resolve_pead_tier_en_yuksek_once_once() -> None:
    """Ayni kosullarda yuksek tier dusukten once eslesir."""
    tiers = {
        "pead_high": {
            "surprise_min": 0.05,
            "mom20_min": -0.10,
            "mom20_max": 0.0,
            "vix_max": 25,
            "weight_multiplier": 1.0,
        },
        "pead_medium": {
            "surprise_min": 0.03,
            "mom20_min": -0.15,
            "mom20_max": 0.0,
            "vix_max": 25,
            "weight_multiplier": 0.6,
        },
        "pead_low": {
            "surprise_min": 0.0,
            "mom20_min": -0.20,
            "mom20_max": 0.05,
            "vix_max": None,
            "weight_multiplier": 0.3,
        },
    }
    ix = pd.date_range("2024-01-01", periods=25, freq="B")
    df = pd.DataFrame({"Close": [100.0] * 25}, index=ix)
    sdt = ix[-1].date()

    r = resolve_pead_tier(sdt, df, 6.0, 20.0, tiers)
    assert r is not None
    assert r[0] == "pead_high"
    assert r[1] == "high"
    assert abs(r[2] - 1.0) < 1e-9


def test_portfolio_engine_pead_skor_carpan() -> None:
    motor = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    yuksek = pd.Series({"strategy_type": "pead", "weight_multiplier": 1.0})
    orta = pd.Series({"strategy_type": "pead", "weight_multiplier": 0.6})
    dusuk = pd.Series({"strategy_type": "pead", "weight_multiplier": 0.3})
    br = pd.Series({"strategy_type": "breakout"})
    assert abs(motor.compute_signal_score(yuksek) - 2.0) < 1e-9
    assert abs(motor.compute_signal_score(orta) - 1.2) < 1e-9
    assert abs(motor.compute_signal_score(dusuk) - 0.6) < 1e-9
    assert abs(motor.compute_signal_score(br) - 1.0) < 1e-9


def test_shadow_breakdown_pead_guven_ayrimi() -> None:
    takip = ShadowTracker()
    takip.trades = [
        {
            "ticker": "A",
            "status": "closed",
            "strategy_type": "pead",
            "confidence_level": "high",
            "realized_return": 0.04,
            "expected_return": 0.033,
        },
        {
            "ticker": "B",
            "status": "closed",
            "strategy_type": "pead",
            "confidence_level": "medium",
            "realized_return": 0.02,
            "expected_return": 0.033,
        },
    ]
    cikti = takip.compute_strategy_breakdown()
    assert set(cikti.keys()) == {"pead_high", "pead_medium"}
    assert cikti["pead_high"]["count"] == 1
    assert cikti["pead_medium"]["count"] == 1


def test_vix_yuksekken_sadece_yuksek_tier_vix_blok_sayimi() -> None:
    """Sürpriz+momentum yüksek tier'i geçer ama VIX yüksek — sadece o tier blok sayılır."""
    tiers = {
        "pead_high": {
            "surprise_min": 0.05,
            "mom20_min": -0.10,
            "mom20_max": 0.0,
            "vix_max": 20,
            "weight_multiplier": 1.0,
        },
        "pead_medium": {
            "surprise_min": 0.03,
            "mom20_min": -0.15,
            "mom20_max": 0.0,
            "vix_max": 25,
            "weight_multiplier": 0.6,
        },
        "pead_low": {
            "surprise_min": 0.0,
            "mom20_min": -0.20,
            "mom20_max": 0.05,
            "vix_max": None,
            "weight_multiplier": 0.3,
        },
    }
    c = count_pead_vix_blocks_per_tier(6.0, -5.0, 22.0, tiers)
    assert c["pead_high"] == 1
    assert c["pead_medium"] == 0
    assert c["pead_low"] == 0


def test_orta_tier_orta_vix_altinda_eslesir() -> None:
    """VIX 22 iken yüksek elenir, orta tier hâlâ seçilebilir (baseline benzeri)."""
    tiers = {
        "pead_high": {
            "surprise_min": 0.05,
            "mom20_min": -0.10,
            "mom20_max": 0.0,
            "vix_max": 20,
            "weight_multiplier": 1.0,
        },
        "pead_medium": {
            "surprise_min": 0.03,
            "mom20_min": -0.15,
            "mom20_max": 0.0,
            "vix_max": 25,
            "weight_multiplier": 0.6,
        },
        "pead_low": {
            "surprise_min": 0.0,
            "mom20_min": -0.20,
            "mom20_max": 0.05,
            "vix_max": None,
            "weight_multiplier": 0.3,
        },
    }
    ix = pd.date_range("2024-01-01", periods=25, freq="B")
    df = pd.DataFrame({"Close": [100.0] * 25}, index=ix)
    sdt = ix[-1].date()
    r = resolve_pead_tier(sdt, df, 6.0, 22.0, tiers)
    assert r is not None
    assert r[0] == "pead_medium"


def test_dusuk_tier_vix_max_null_ile_cok_yuksek_vix() -> None:
    """vix_max null iken VIX değeri dikkate alınmaz (düşük katman)."""
    tiers = {
        "pead_high": {
            "surprise_min": 0.05,
            "mom20_min": -0.10,
            "mom20_max": 0.0,
            "vix_max": 20,
            "weight_multiplier": 1.0,
        },
        "pead_medium": {
            "surprise_min": 0.03,
            "mom20_min": -0.15,
            "mom20_max": 0.0,
            "vix_max": 25,
            "weight_multiplier": 0.6,
        },
        "pead_low": {
            "surprise_min": 0.0,
            "mom20_min": -0.20,
            "mom20_max": 0.05,
            "vix_max": None,
            "weight_multiplier": 0.3,
        },
    }
    ix = pd.date_range("2024-01-01", periods=25, freq="B")
    df = pd.DataFrame({"Close": [100.0] * 25}, index=ix)
    sdt = ix[-1].date()
    r = resolve_pead_tier(sdt, df, 6.0, 45.0, tiers)
    assert r is not None
    assert r[0] == "pead_low"
