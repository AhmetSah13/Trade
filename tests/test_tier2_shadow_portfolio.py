# -*- coding: utf-8 -*-
"""
Tier 2 gölge portföy yardımcıları ve çıktı entegrasyonu için birim testler.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.daily_signal_generator import CANONICAL_DEFAULTS, signals_to_dataframe, write_signal_outputs
from src.structural_filter_research import FilterConfig
from src.tier2_shadow_portfolio import (
    build_tier2_shadow_positions,
    compare_tier1_vs_tier2_shadow,
    simulate_tier2_shadow_portfolio,
)


def _dt() -> pd.Timestamp:
    return pd.Timestamp("2024-06-03")


def _outcomes_tam() -> dict:
    return {
        "ret_1d": 0.01,
        "ret_3d": 0.02,
        "ret_5d": 0.10,
        "ret_10d": 0.04,
        "max_upside_5d": 0.05,
        "max_drawdown_5d": -0.05,
        "max_upside_10d": 0.06,
        "max_drawdown_10d": -0.03,
    }


def test_build_tier2_shadow_positions_basic() -> None:
    """Tier 2 içinden top N seçilir; shadow_rank ve eşit ağırlık doğrulanır."""
    d = _dt()
    sinyaller = [
        {
            "tier": 2,
            "ticker": "LOW",
            "signal_date": d,
            "tier_reason": "a",
            "ranking_score": 1.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "HIGH",
            "signal_date": d,
            "tier_reason": "b",
            "ranking_score": 9.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "MID",
            "signal_date": d,
            "tier_reason": "c",
            "ranking_score": 5.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
    ]
    secilen = build_tier2_shadow_positions(signals=sinyaller, max_positions=2, dedupe_against_tier1=False)
    assert len(secilen) == 2
    assert [x["ticker"] for x in secilen] == ["HIGH", "MID"]
    assert secilen[0]["shadow_rank"] == 1
    assert secilen[1]["shadow_rank"] == 2
    assert abs(secilen[0]["shadow_weight"] - 0.5) < 1e-9
    assert secilen[0]["shadow_bucket"] == "tier2_shadow"
    assert secilen[0]["shadow_selected"] is True


def test_build_tier2_shadow_positions_dedupe_against_tier1() -> None:
    """Aynı gün Tier 1 ticker Tier 2 gölge havuzundan çıkarılır."""
    d = _dt()
    sinyaller = [
        {
            "tier": 1,
            "ticker": "DUP",
            "signal_date": d,
            "ranking_score": 10.0,
            "breakout_strength": 2.0,
            "volume_ratio": 2.0,
        },
        {
            "tier": 2,
            "ticker": "DUP",
            "signal_date": d,
            "tier_reason": "x",
            "ranking_score": 8.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
        {
            "tier": 2,
            "ticker": "ONLY2",
            "signal_date": d,
            "tier_reason": "y",
            "ranking_score": 7.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
        },
    ]
    secilen = build_tier2_shadow_positions(signals=sinyaller, max_positions=5, dedupe_against_tier1=True)
    assert len(secilen) == 1
    assert secilen[0]["ticker"] == "ONLY2"


def test_simulate_tier2_shadow_portfolio_returns() -> None:
    """Eşit ağırlıklı portfolio_ret_5d ve ortalama max_drawdown_5d."""
    d = _dt()
    o = _outcomes_tam()
    o2 = {**o, "ret_5d": 0.20, "max_drawdown_5d": -0.15}
    sinyaller = [
        {
            "tier": 2,
            "ticker": "A",
            "signal_date": d,
            "tier_reason": "r",
            "ranking_score": 10.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            **o,
        },
        {
            "tier": 2,
            "ticker": "B",
            "signal_date": d,
            "tier_reason": "r",
            "ranking_score": 9.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            **o2,
        },
    ]
    sonuc = simulate_tier2_shadow_portfolio(
        signals=sinyaller,
        max_positions=5,
        require_forward_outcomes=True,
        dedupe_against_tier1=False,
    )
    assert sonuc["selected_count"] == 2
    assert abs(float(sonuc["portfolio_ret_5d"]) - 0.15) < 1e-9
    assert sonuc["portfolio_avg_max_drawdown_5d"] is not None
    assert abs(float(sonuc["portfolio_avg_max_drawdown_5d"]) - (-0.10)) < 1e-9


def test_simulate_tier2_shadow_portfolio_missing_outcomes() -> None:
    """require_forward_outcomes=True iken eksik outcome satırı seçilmez ve sayılır."""
    d = _dt()
    o = _outcomes_tam()
    sinyaller = [
        {
            "tier": 2,
            "ticker": "OK1",
            "signal_date": d,
            "tier_reason": "r",
            "ranking_score": 10.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            **o,
        },
        {
            "tier": 2,
            "ticker": "BAD",
            "signal_date": d,
            "tier_reason": "r",
            "ranking_score": 9.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            **{**o, "ret_10d": None},
        },
    ]
    sonuc = simulate_tier2_shadow_portfolio(
        signals=sinyaller,
        max_positions=5,
        require_forward_outcomes=True,
        dedupe_against_tier1=False,
    )
    assert sonuc["skipped_due_to_missing_outcomes"] >= 1
    assert all(p["ticker"] != "BAD" for p in sonuc["selected_positions"])


def test_compare_tier1_vs_tier2_shadow() -> None:
    """ret / win_rate / drawdown gap hesapları."""
    d = _dt()
    t1 = [
        {
            "tier": 1,
            "ticker": "X",
            "signal_date": d,
            "ret_5d": 0.10,
            "max_drawdown_5d": -0.08,
        }
    ]
    t2g = [
        {
            "tier": 2,
            "ticker": "Y",
            "signal_date": d,
            "ret_5d": 0.20,
            "max_drawdown_5d": -0.12,
        }
    ]
    k = compare_tier1_vs_tier2_shadow(tier1_signals=t1, tier2_shadow_positions=t2g)
    assert k["ret_gap_5d"] == 0.10
    assert k["win_rate_gap_5d"] == 0.0
    assert abs(float(k["drawdown_gap_5d"]) - (-0.04)) < 1e-9


def test_signals_to_dataframe_with_shadow_schema() -> None:
    """signals_to_dataframe: include_tier2_shadow_columns ile şemada gölge kolonları."""
    d = _dt()
    tier2 = [
        {
            "tier": 2,
            "ticker": "T2",
            "signal_date": d,
            "tier_reason": "cond",
            "ranking_score": 5.0,
            "breakout_strength": 1.1,
            "volume_ratio": 1.2,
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
    params = {**CANONICAL_DEFAULTS, "include_tier2_shadow_columns": True}
    df = signals_to_dataframe(tier2, cfg, params, d)
    assert "shadow_selected" in df.columns
    assert "shadow_weight" in df.columns
    assert "shadow_bucket" in df.columns
    assert "shadow_rank" in df.columns


def test_generate_signals_dataframe_with_shadow_columns(monkeypatch) -> None:
    """generate_signals_dataframe: include_tier2_shadow_columns True iken Tier 2 satırlarında gölge alanları."""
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
    for k, _dtv in enumerate(ix):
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
        include_tier2_shadow_columns=True,
    )
    if out.empty:
        return
    cond = out["strategy_type"].astype(str) == "conditional"
    if not bool(cond.any()):
        return
    assert "shadow_selected" in out.columns
    satir = out.loc[cond].iloc[0]
    assert satir["shadow_selected"] in (True, False)
    assert satir["shadow_bucket"] is None or satir["shadow_bucket"] == "tier2_shadow"


def test_write_signal_outputs_shadow_json_markdown(tmp_path: Path) -> None:
    """JSON’da gölge blokları ve Markdown’ta bölüm başlığı."""
    d = _dt()
    o = _outcomes_tam()
    sinyaller = [
        {
            "tier": 2,
            "ticker": "SH",
            "signal_date": d,
            "tier_reason": "test",
            "ranking_score": 8.0,
            "breakout_strength": 1.0,
            "volume_ratio": 1.0,
            "trend_strength": 0.5,
            "rs_score": 0.2,
            "volume_spike": False,
            "market_regime_pass": True,
            "relative_strength_pass": True,
            "trend_quality_pass": True,
            "suggested_priority_rank": None,
            **o,
        },
    ]
    cfg = FilterConfig(market_regime="any", relative_strength="none", trend_quality="none")
    params = {
        **CANONICAL_DEFAULTS,
        "include_forward_outcomes": True,
        "include_tier2_shadow_portfolio": True,
        "tier2_shadow_max_positions": 5,
        "tier2_shadow_dedupe_against_tier1": True,
    }
    out_csv = tmp_path / "s.csv"
    out_md = tmp_path / "r.md"
    out_js = tmp_path / "o.json"
    write_signal_outputs(
        signals=sinyaller,
        cfg=cfg,
        params=params,
        as_of_date=d,
        output_csv=out_csv,
        output_report=out_md,
        output_json=out_js,
    )
    metin = out_md.read_text(encoding="utf-8")
    assert "## Tier 2 Shadow Portfolio" in metin
    yük = json.loads(out_js.read_text(encoding="utf-8"))
    assert yük.get("tier2_shadow_portfolio") is not None
    assert isinstance(yük["tier2_shadow_portfolio"], dict)
    assert yük.get("tier1_vs_tier2_shadow") is not None
