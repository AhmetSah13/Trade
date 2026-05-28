# -*- coding: utf-8 -*-
"""
Tier 2 probation seçimi ve etiketleme birim testleri.
"""

from __future__ import annotations

import pandas as pd

from src.daily_signal_generator import CANONICAL_DEFAULTS, signals_to_dataframe
from src.portfolio_engine import PortfolioEngine, apply_tier2_probation_fields_to_tier2_signals
from src.structural_filter_research import FilterConfig


def _d() -> pd.Timestamp:
    return pd.Timestamp("2024-03-01")


def test_tier2_probation_selection_basic() -> None:
    """Tier 2 havuzundan max_positions kadar seçilir."""
    gun = _d()
    sinyaller = [
        {
            "tier": 2,
            "ticker": "A",
            "signal_date": gun,
            "tier_reason": "x",
            "ranking_score": 1.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "B",
            "signal_date": gun,
            "tier_reason": "x",
            "ranking_score": 9.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "C",
            "signal_date": gun,
            "tier_reason": "x",
            "ranking_score": 5.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
    ]
    secilen = PortfolioEngine.select_tier2_probation_positions(
        signals=sinyaller,
        max_positions=2,
        capital=1.0,
        dedupe_against_tier1=False,
    )
    assert len(secilen) == 2
    assert {x["ticker"] for x in secilen} == {"B", "C"}
    assert all(x.get("execution_bucket") == "tier2_probation" for x in secilen)


def test_tier2_probation_dedupe_against_tier1() -> None:
    """Aynı gün Tier 1 ticker Tier 2 probation havuzundan çıkar."""
    gun = _d()
    sinyaller = [
        {
            "tier": 1,
            "ticker": "DUP",
            "signal_date": gun,
            "ranking_score": 10.0,
            "breakout_strength": 2.0,
            "volume_ratio": 2.0,
        },
        {
            "tier": 2,
            "ticker": "DUP",
            "signal_date": gun,
            "tier_reason": "y",
            "ranking_score": 8.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "ONLY",
            "signal_date": gun,
            "tier_reason": "y",
            "ranking_score": 7.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
    ]
    secilen = PortfolioEngine.select_tier2_probation_positions(
        signals=sinyaller,
        max_positions=5,
        capital=1.0,
        dedupe_against_tier1=True,
    )
    assert len(secilen) == 1
    assert secilen[0]["ticker"] == "ONLY"


def test_tier2_probation_capital_allocation() -> None:
    """Eşit ağırlıkta probation_capital toplamı kova sermayesine eşit."""
    gun = _d()
    sinyaller = [
        {
            "tier": 2,
            "ticker": "X",
            "signal_date": gun,
            "tier_reason": "z",
            "ranking_score": 5.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "Y",
            "signal_date": gun,
            "tier_reason": "z",
            "ranking_score": 4.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
    ]
    kova = 100.0
    secilen = PortfolioEngine.select_tier2_probation_positions(
        signals=sinyaller,
        max_positions=5,
        capital=kova,
        dedupe_against_tier1=False,
    )
    toplam = sum(float(x["probation_capital"]) for x in secilen)
    assert abs(toplam - kova) < 1e-6
    assert abs(secilen[0]["probation_weight"] - 0.5) < 1e-9


def test_probation_disabled_no_effect() -> None:
    """Bayrak kapalıyken seçim boş; apply boş liste tüm Tier 2’de False bırakır."""
    gun = _d()
    t2 = [
        {
            "tier": 2,
            "ticker": "Z",
            "signal_date": gun,
            "tier_reason": "q",
            "ranking_score": 3.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        }
    ]
    apply_tier2_probation_fields_to_tier2_signals(t2, [])
    assert t2[0]["probation_selected"] is False
    assert t2[0]["execution_bucket"] is None


def test_dataframe_probation_columns() -> None:
    """include_tier2_probation_columns ile şema genişler."""
    gun = _d()
    tier2 = [
        {
            "tier": 2,
            "ticker": "T",
            "signal_date": gun,
            "tier_reason": "c",
            "ranking_score": 5.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            "trend_strength": 0.5,
            "rs_score": 0.3,
            "volume_spike": False,
            "market_regime_pass": True,
            "relative_strength_pass": True,
            "trend_quality_pass": True,
            "suggested_priority_rank": None,
        }
    ]
    cfg = FilterConfig(market_regime="any", relative_strength="none", trend_quality="none")
    params = {**CANONICAL_DEFAULTS, "include_tier2_probation_columns": True}
    df = signals_to_dataframe(tier2, cfg, params, gun)
    for c in ("probation_selected", "probation_weight", "probation_capital", "execution_bucket"):
        assert c in df.columns


def test_execution_bucket_tagging() -> None:
    """apply sonrası seçilenler tier2_probation, execution_bucket doğru."""
    gun = _d()
    t2 = [
        {
            "tier": 2,
            "ticker": "S",
            "signal_date": gun,
            "tier_reason": "c",
            "ranking_score": 8.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        }
    ]
    secilen = PortfolioEngine.select_tier2_probation_positions(
        signals=t2,
        max_positions=1,
        capital=0.5,
        dedupe_against_tier1=False,
    )
    apply_tier2_probation_fields_to_tier2_signals(t2, secilen)
    assert t2[0]["execution_bucket"] == "tier2_probation"
    assert t2[0]["probation_selected"] is True
