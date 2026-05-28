# -*- coding: utf-8 -*-
"""
Risk sizing: inverse_vol ve PortfolioEngine tahsisi.
"""

from __future__ import annotations

import pandas as pd

from src.portfolio_engine import PortfolioEngine, merge_risk_sizing_config
from src.risk_engine import merge_risk_engine_config


def test_merge_risk_sizing_defaults() -> None:
    m = merge_risk_sizing_config(None)
    assert m["enabled"] is False
    assert m["mode"] == "inverse_vol"


def test_inverse_vol_weights_normalize() -> None:
    """Ters vol ağırlıkları toplamı 1."""
    df = pd.DataFrame(
        {
            "max_drawdown_5d": [-0.10, -0.05],
        }
    )
    eng = PortfolioEngine({"max_positions": 2, "capital": 1.0, "risk_sizing": merge_risk_sizing_config(None)})
    w = eng._compute_inverse_vol_weights(df)
    assert abs(float(w.sum()) - 1.0) < 1e-9
    assert len(w) == 2
    # Daha küçük |dd| → daha küçük vol_proxy → daha yüksek pay
    assert float(w.iloc[1]) > float(w.iloc[0])


def test_vol_proxy_from_max_drawdown() -> None:
    df = pd.DataFrame({"max_drawdown_5d": [-0.02, None]})
    eng = PortfolioEngine({"max_positions": 2, "capital": 1.0})
    vp = eng._compute_vol_proxy_series(df)
    assert abs(float(vp.iloc[0]) - (0.02 + 1e-6)) < 1e-12
    assert float(vp.iloc[1]) == 1.0


def test_risk_sizing_clamp() -> None:
    """min/max kısıtı sonrası yeniden normalize."""
    df = pd.DataFrame({"max_drawdown_5d": [-0.01, -0.01]})
    eng = PortfolioEngine(
        {
            "max_positions": 2,
            "capital": 1.0,
            "risk_sizing": merge_risk_sizing_config(
                {"enabled": True, "min_weight": 0.45, "max_weight": 0.55}
            ),
        }
    )
    base = pd.Series([0.5, 0.5], index=df.index)
    out, applied = eng._apply_risk_sizing_to_base(base, df)
    assert applied is True
    assert abs(float(out.sum()) - 1.0) < 1e-9
    assert float(out.min()) >= 0.45 - 1e-9
    assert float(out.max()) <= 0.55 + 1e-9


def test_disabled_matches_without_sizing() -> None:
    """Kapalı ile risk_sizing anahtarı yokken aynı tahsis (ranking oranı)."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "max_drawdown_5d": -0.50,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "max_drawdown_5d": -0.01,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    cfg = {
        "max_positions": 5,
        "capital": 100.0,
        "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 2}),
    }
    eng_default = PortfolioEngine(dict(cfg))
    eng_explicit_off = PortfolioEngine({**cfg, "risk_sizing": merge_risk_sizing_config({"enabled": False})})
    for eng in (eng_default, eng_explicit_off):
        sel = eng.select_positions(df)
        alloc = eng.allocate_capital(sel)
        wa = float(alloc.loc[alloc["ticker"] == "A", "weight"].iloc[0])
        wb = float(alloc.loc[alloc["ticker"] == "B", "weight"].iloc[0])
        assert abs(wa - 0.25) < 1e-9 and abs(wb - 0.75) < 1e-9
        snap = getattr(eng, "_last_risk_sizing_snapshot", None) or {}
        assert snap.get("applied") is False


def test_enabled_changes_weights_and_snapshot() -> None:
    """Açıkken snapshot ve kolonlar dolu; ağırlıklar geçerli."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "max_drawdown_5d": -0.10,
                "rs_score": 0.2,
                "trend_strength": 0.8,
                "tier_reason": "a",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "max_drawdown_5d": -0.02,
                "rs_score": 0.8,
                "trend_strength": 0.2,
                "tier_reason": "b",
            },
        ]
    )
    eng = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 1.0,
            "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 5}),
            "risk_sizing": merge_risk_sizing_config({"enabled": True, "mode": "inverse_vol"}),
        }
    )
    sel = eng.select_positions(df)
    out = eng.allocate_capital(sel)
    snap = getattr(eng, "_last_risk_sizing_snapshot", None)
    assert isinstance(snap, dict)
    assert snap.get("enabled") is True
    assert snap.get("applied") is True
    assert "vol_proxy" in out.columns
    assert "risk_adjusted_weight" in out.columns
    assert abs(float(out["weight"].sum()) - 1.0) < 1e-8
