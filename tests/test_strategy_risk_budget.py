# -*- coding: utf-8 -*-
"""
strategy_risk_budget: skor, softmax, min/max, yumuşatma ve multi-strategy entegrasyon testleri.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.strategy_risk_budget import compute_strategy_risk_budgets, merge_strategy_risk_budget_config
from src.strategy_runner import run_multi_strategy_day
from src.structural_filter_research import FilterConfig


def test_kapali_iken_bos_doner() -> None:
    w, snap = compute_strategy_risk_budgets(
        strategy_performance={"a": {"avg_ret_5d": 0.1}},
        config={"enabled": False},
    )
    assert w == {}
    assert snap["enabled"] is False


def test_varsayilan_birlestirme() -> None:
    m = merge_strategy_risk_budget_config(None)
    assert m["enabled"] is False
    assert m["min_strategy_weight"] == 0.1
    assert m["max_strategy_weight"] == 0.7


def test_agirlik_skor_yonu(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Yüksek performanslı strateji softmax sonrası daha yüksek ağırlık alır (yumuşatma 1)."""
    monkeypatch.setattr("src.strategy_risk_budget._project_root", lambda: tmp_path)
    perf = {
        "dusuk": {
            "avg_ret_5d": 0.01,
            "win_rate_5d": 0.2,
            "avg_drawdown": -0.05,
            "signal_count": 30,
        },
        "yuksek": {
            "avg_ret_5d": 0.2,
            "win_rate_5d": 0.8,
            "avg_drawdown": -0.02,
            "signal_count": 30,
        },
    }
    w, snap = compute_strategy_risk_budgets(
        strategy_performance=perf,
        config={
            "enabled": True,
            "min_strategy_weight": 0.0,
            "max_strategy_weight": 1.0,
            "smoothing_alpha": 1.0,
            "state_path": "durum.json",
        },
    )
    assert snap["enabled"] is True
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["yuksek"] > w["dusuk"]


def test_min_max_sinirlama(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr("src.strategy_risk_budget._project_root", lambda: tmp_path)
    perf = {
        "a": {"avg_ret_5d": 10.0, "win_rate_5d": 1.0, "avg_drawdown": 0.0, "signal_count": 100},
        "b": {"avg_ret_5d": 0.01, "win_rate_5d": 0.01, "avg_drawdown": 0.0, "signal_count": 100},
    }
    w, _ = compute_strategy_risk_budgets(
        strategy_performance=perf,
        config={
            "enabled": True,
            "min_strategy_weight": 0.35,
            "max_strategy_weight": 0.65,
            "smoothing_alpha": 1.0,
            "state_path": "durum.json",
        },
    )
    assert min(w.values()) >= 0.35 - 1e-9
    assert max(w.values()) <= 0.65 + 1e-9
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_yumusatma_iki_cagri(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr("src.strategy_risk_budget._project_root", lambda: tmp_path)
    cfg = {
        "enabled": True,
        "min_strategy_weight": 0.0,
        "max_strategy_weight": 1.0,
        "smoothing_alpha": 0.5,
        "state_path": "durum.json",
    }
    perf1 = {
        "x": {"avg_ret_5d": 0.1, "win_rate_5d": 0.5, "avg_drawdown": 0.0, "signal_count": 30},
        "y": {"avg_ret_5d": 0.2, "win_rate_5d": 0.5, "avg_drawdown": 0.0, "signal_count": 30},
    }
    w1, _ = compute_strategy_risk_budgets(strategy_performance=perf1, config=cfg)
    perf2 = {
        "x": {"avg_ret_5d": 0.5, "win_rate_5d": 0.9, "avg_drawdown": 0.0, "signal_count": 30},
        "y": {"avg_ret_5d": 0.01, "win_rate_5d": 0.1, "avg_drawdown": 0.0, "signal_count": 30},
    }
    w2, _ = compute_strategy_risk_budgets(strategy_performance=perf2, config=cfg)
    assert (tmp_path / "durum.json").exists()
    # İkinci çağrıda önceki ağırlıklar karıştığı için tamamen softmax ile aynı olmaz
    assert w1 != w2


def test_entegrasyon_run_multi_strategy_day(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr("src.strategy_risk_budget._project_root", lambda: tmp_path)

    def fake_build(*args, **kwargs):
        sm = str(args[3]) if len(args) > 3 else str(kwargs.get("strategy_mode", ""))
        ret = 0.08 if "alpha_v1" in sm else 0.01
        return [
            {
                "ticker": "Z",
                "signal_date": pd.Timestamp("2024-06-03"),
                "tier": 1,
                "ranking_score": 1.0,
                "ret_5d": ret,
                "max_drawdown_5d": -0.01,
            }
        ]

    monkeypatch.setattr("src.daily_signal_generator.build_signals_for_effective_date", fake_build)

    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    gb = {
        "cfg": cfg,
        "effective_date": pd.Timestamp("2024-06-03"),
        "strategy_mode": "breakout_volume_momentum_exit_alpha_v1",
        "ranking_mode": "combined_score",
        "require_volume_spike": True,
        "volume_spike_multiplier": 1.2,
        "min_breakout_strength": 0.01,
        "debug_bypass_structural": True,
        "include_watchlist_tier3": True,
        "include_tier2_conditional": True,
        "include_forward_outcomes": False,
        "adaptive_thresholds_config": None,
        "adaptive_debug": None,
        "regime_adaptive_config": None,
        "regime_thresholds_debug": None,
        "online_thresholds": None,
        "strategy_risk_budget": {
            "enabled": True,
            "min_strategy_weight": 0.1,
            "max_strategy_weight": 0.7,
            "smoothing_alpha": 1.0,
            "state_path": "meta_srb.json",
        },
    }
    strats = [
        {
            "name": "p1",
            "enabled": True,
            "weight": 1.0,
            "config_overrides": {"strategy_mode": "breakout_volume_momentum_exit_alpha_v1"},
        },
        {
            "name": "p2",
            "enabled": True,
            "weight": 1.0,
            "config_overrides": {"strategy_mode": "breakout_volume_confirmed"},
        },
    ]
    merged, perf, weights, budget_snap = run_multi_strategy_day(
        market_data={"Z": pd.DataFrame()},
        cfg=cfg,
        effective_date=pd.Timestamp("2024-06-03"),
        strategies=strats,
        global_build=gb,
    )
    assert budget_snap is not None
    assert budget_snap.get("enabled") is True
    assert budget_snap.get("smoothed") is True
    assert "weights" in budget_snap
    assert set(weights.keys()) == {"p1", "p2"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    # p1 daha iyi outcome → risk bütçesi softmax’ta p1 lehine sapar (softmax ile birebir olmayabilir ama sıralama genelde korunur)
    assert weights["p1"] > weights["p2"]
    assert len(merged) >= 1
