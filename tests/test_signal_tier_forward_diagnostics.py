# -*- coding: utf-8 -*-
"""Forward outcome, tier özeti ve promotion readiness testleri."""

from __future__ import annotations

import pandas as pd

from src.daily_signal_generator import TIER_1_TRADABLE, TIER_2_CONDITIONAL, TIER_3_WATCHLIST
from src.signal_tier_diagnostics import (
    PROMOTION_TIER2_MIN_COUNT,
    analyze_tier2_promotion_readiness,
    summarize_signal_tiers,
)
from src.signal_tier_outcomes import evaluate_candidate_forward_outcomes


def test_forward_outcomes_basic():
    ix = pd.date_range("2024-01-02", periods=6, freq="B")
    df = pd.DataFrame(
        {
            "Close": [100.0, 110.0, 105.0, 120.0, 115.0, 130.0],
            "High": [101.0, 115.0, 108.0, 122.0, 118.0, 132.0],
            "Low": [99.0, 104.0, 103.0, 112.0, 113.0, 125.0],
        },
        index=ix,
    )
    out = evaluate_candidate_forward_outcomes(
        signal_date=pd.Timestamp("2024-01-02"),
        ticker="X",
        df=df,
        entry_price_col="close",
    )
    assert out["ret_1d"] is not None
    assert abs(out["ret_1d"] - 0.10) < 1e-9
    assert out["ret_3d"] is not None
    assert abs(out["ret_3d"] - (120.0 / 100.0 - 1.0)) < 1e-9
    assert out["max_upside_3d"] is not None
    assert out["max_upside_3d"] >= out["ret_3d"] - 1e-9


def test_forward_outcomes_missing_future_bars():
    ix = pd.date_range("2024-01-02", periods=3, freq="B")
    df = pd.DataFrame(
        {
            "Close": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
        },
        index=ix,
    )
    out = evaluate_candidate_forward_outcomes(
        signal_date=pd.Timestamp("2024-01-02"),
        ticker="X",
        df=df,
    )
    assert out["ret_1d"] is not None
    assert out["ret_10d"] is None
    assert out["max_upside_10d"] is None


def test_tier_diagnostics_summary():
    signals = [
        {
            "tier": TIER_1_TRADABLE,
            "tier_reason": "tradable_full_pass",
            "ranking_score": 1.0,
            "breakout_strength": 0.5,
            "volume_ratio": 2.0,
            "trend_strength": 0.1,
            "rs_score": 0.6,
            "ret_5d": 0.02,
        },
        {
            "tier": TIER_2_CONDITIONAL,
            "tier_reason": "conditional_min_breakout_failed",
            "ranking_score": 0.8,
            "breakout_strength": 0.4,
            "volume_ratio": 1.5,
            "trend_strength": 0.2,
            "rs_score": 0.55,
            "failed_gates": ["min_breakout_strength_failed"],
            "ret_5d": -0.01,
        },
        {
            "tier": TIER_3_WATCHLIST,
            "tier_reason": "watchlist_raw_ok_entry_core_failed",
            "ranking_score": 0.5,
            "breakout_strength": 0.3,
            "volume_ratio": 1.2,
            "trend_strength": 0.0,
            "rs_score": 0.5,
            "failed_gates": ["entry_core_failed", "min_breakout_strength_failed"],
            "ret_5d": 0.03,
        },
    ]
    s = summarize_signal_tiers(signals)
    assert s["total_count"] == 3
    assert s["tier1_count"] == 1
    assert s["tier2_count"] == 1
    assert s["tier3_count"] == 1
    assert s["failed_gate_counts"].get("min_breakout_strength_failed", 0) >= 1
    assert s["tier2_reason_counts"].get("conditional_min_breakout_failed") == 1
    assert "forward" in s
    assert s["forward"]["tier2"].get("win_rate_5d") is not None


def test_promotion_readiness_helper():
    t1 = [{"ret_5d": 0.05, "max_drawdown_5d": -0.08} for _ in range(5)]
    t2 = [{"ret_5d": 0.02, "max_drawdown_5d": -0.10} for _ in range(PROMOTION_TIER2_MIN_COUNT)]
    r = analyze_tier2_promotion_readiness(t1, t2)
    assert r["tier2_count"] == PROMOTION_TIER2_MIN_COUNT
    assert r["ret_gap_5d"] is not None
    assert r["win_rate_gap_5d"] is not None
    assert r["promotion_candidate"] is True

    t2_bad = [{"ret_5d": -0.05, "max_drawdown_5d": -0.50} for _ in range(PROMOTION_TIER2_MIN_COUNT)]
    r2 = analyze_tier2_promotion_readiness(t1, t2_bad)
    assert r2["promotion_candidate"] is False


def test_generate_signals_dataframe_with_forward_outcomes(monkeypatch):
    import src.daily_signal_generator as dsg

    ix = pd.date_range("2024-01-02", periods=25, freq="B")
    base = {
        "Open": 100.0,
        "High": 112.0,
        "Low": 98.0,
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
    rows = []
    for k, dt in enumerate(ix):
        c = 105.0 + float(k) * 0.2
        rows.append({**base, "Close": c})
    df = pd.DataFrame(rows, index=ix)

    def fake_load(*_a, **_k):
        return {"TST": df}

    monkeypatch.setattr(dsg, "load_strategy_data", fake_load)
    monkeypatch.setattr(dsg, "filter_data_by_liquidity", lambda x: x)
    monkeypatch.setattr(dsg, "_fetch_benchmarks", lambda period: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(dsg, "_build_filter_columns", lambda data, *_args, **_kwargs: data)
    monkeypatch.setattr(dsg, "allow_signal_generation_for_date", lambda *a, **k: True)
    monkeypatch.setattr(
        "src.daily_signal_generator._breakout_strength_meets_minimum",
        lambda row, mb: False,
    )

    out = dsg.generate_signals_dataframe(
        {
            "ticker_file": "data/x.txt",
            "market_regime_filter": "none",
            "relative_strength_filter": "none",
            "trend_quality_filter": "none",
            "strategy_mode": "breakout_volume_confirmed",
        },
        as_of_date="2024-01-02",
        period="1y",
        include_forward_outcomes=True,
    )
    if out.empty:
        return
    assert "ret_5d" in out.columns
    cond = out["strategy_type"].astype(str) == "conditional"
    if bool(cond.any()):
        assert out.loc[cond, "ret_1d"].notna().any()
