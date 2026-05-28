# -*- coding: utf-8 -*-
"""
Çoklu strateji meta katmanı: softmax, birleştirme, sermaye etiketi.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.strategy_performance import compute_strategy_metrics, meta_score_from_metrics, softmax_weights
from src.strategy_runner import (
    merge_meta_strategy_config,
    merge_signals_by_ticker_best_rank,
    tag_tier1_meta_capital,
)


def test_softmax_normalizes() -> None:
    w = softmax_weights([1.0, 2.0, 3.0])
    assert len(w) == 3
    assert abs(sum(w) - 1.0) < 1e-9


def test_metrics_and_score() -> None:
    s = [
        {"ret_5d": 0.02, "max_drawdown_5d": -0.01},
        {"ret_5d": -0.01, "max_drawdown_5d": -0.02},
    ]
    m = compute_strategy_metrics(s)
    assert m["signal_count"] == 2
    assert m["valid_outcome_count"] == 2
    sc = meta_score_from_metrics(m)
    assert sc > 0


def test_merge_same_ticker_best_rank() -> None:
    per = {
        "a": [
            {"ticker": "X", "signal_date": pd.Timestamp("2024-01-02"), "ranking_score": 1.0, "tier": 1},
        ],
        "b": [
            {"ticker": "X", "signal_date": pd.Timestamp("2024-01-02"), "ranking_score": 9.0, "tier": 1},
        ],
    }
    m = merge_signals_by_ticker_best_rank(per)
    assert len(m) == 1
    assert m[0]["ranking_score"] == 9.0
    assert m[0]["meta_strategy_name"] == "b"


def test_tag_tier1_capital() -> None:
    sig = [
        {"tier": 1, "ticker": "A", "meta_strategy_name": "s1"},
        {"tier": 2, "ticker": "B", "meta_strategy_name": "s1"},
    ]
    w = {"s1": 0.5, "s2": 0.5}
    tag_tier1_meta_capital(sig, w, 100000.0)
    assert sig[0]["meta_strategy_weight"] == 0.5
    assert sig[0]["meta_allocated_capital"] == 50000.0
    assert "meta_allocated_capital" not in sig[1]


def test_merge_meta_config() -> None:
    m = merge_meta_strategy_config({"enabled": True})
    assert m["enabled"] is True


def test_multi_strategy_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.strategy_runner import run_multi_strategy_day
    from src.structural_filter_research import FilterConfig

    calls = []

    def fake_build(*_a, **kwargs):
        calls.append(kwargs.get("strategy_mode"))
        return [{"ticker": "Z", "signal_date": pd.Timestamp("2024-06-03"), "tier": 1, "ranking_score": 1.0}]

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
    merged, perf, weights, _budget = run_multi_strategy_day(
        market_data={"Z": pd.DataFrame()},
        cfg=cfg,
        effective_date=pd.Timestamp("2024-06-03"),
        strategies=strats,
        global_build=gb,
    )
    assert len(calls) == 2
    assert set(weights.keys()) == {"p1", "p2"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert "p1" in perf and "p2" in perf
    assert len(merged) >= 1
