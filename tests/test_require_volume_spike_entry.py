# -*- coding: utf-8 -*-
"""Girişte volume_spike zorunluluğu (signals.entry_condition_met + günlük filtre koruması)."""

from __future__ import annotations

import pandas as pd

from src.backtest import Trade
from src.daily_signal_generator import filter_valid_signals_for_date
from src.signals import entry_condition_met
from src.structural_filter_research import FilterConfig


def test_entry_momentum_exit_volume_zorunlu_trend_yerine_gecmez():
    assert not entry_condition_met(
        True,
        False,
        True,
        "breakout_volume_momentum_exit",
        require_volume_spike=True,
    )
    assert entry_condition_met(
        True,
        False,
        True,
        "breakout_volume_momentum_exit",
        require_volume_spike=False,
    )
    assert entry_condition_met(
        True,
        True,
        False,
        "breakout_volume_momentum_exit",
        require_volume_spike=True,
    )


def test_entry_semis_cycle_volume_zorunlu():
    assert not entry_condition_met(
        True,
        False,
        True,
        "breakout_volume_momentum_exit_semis_cycle",
        semis_cycle_bull=True,
        require_volume_spike=True,
    )
    assert entry_condition_met(
        True,
        True,
        False,
        "breakout_volume_momentum_exit_semis_cycle",
        semis_cycle_bull=True,
        require_volume_spike=True,
    )


def test_guardrail_satir_hacimsiz_ise_trade_elenir():
    """Trade.volume_spike True olsa bile bar verisi hacim göstermiyorsa sinyal üretilmez."""
    d = pd.Timestamp("2024-06-03")
    idx = pd.DatetimeIndex([d])
    df = pd.DataFrame(
        {
            "Close": [110.0],
            "Volume": [1_000_000.0],
            "SMA20": [105.0],
            "SMA50": [100.0],
            "RSI14": [50.0],
            "PrevHigh20": [100.0],
            "PrevAvgVolume20": [5_000_000.0],
            "breakout_strength": [1.0],
            "volume_ratio": [0.2],
            "trend_strength": [0.5],
            "rs_score": [0.5],
        },
        index=idx,
    )
    t = Trade(
        ticker="TEST",
        entry_date=d,
        exit_date=d,
        entry_price_raw=100.0,
        entry_price_effective=100.0,
        exit_price_raw=100.0,
        exit_price_effective=100.0,
        exit_reason="test",
        return_pct=0.0,
        max_drawdown_pct=0.0,
        breakout=True,
        volume_spike=True,
        trend_confirmation=False,
        score_at_entry=5,
        strategy_mode="breakout_volume_momentum_exit",
        ranking_score=1.0,
    )
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    out = filter_valid_signals_for_date(
        {"TEST": df},
        [t],
        cfg,
        d,
        "combined_score",
        require_volume_spike=True,
        volume_spike_multiplier=1.2,
    )
    assert out == []


def test_uretilen_sinyal_hacim_var_volume_spike_true():
    d = pd.Timestamp("2024-06-04")
    idx = pd.DatetimeIndex([d])
    df = pd.DataFrame(
        {
            "Close": [110.0],
            "Volume": [10_000_000.0],
            "SMA20": [105.0],
            "SMA50": [100.0],
            "RSI14": [50.0],
            "PrevHigh20": [100.0],
            "PrevAvgVolume20": [1_000_000.0],
            "breakout_strength": [1.0],
            "volume_ratio": [5.0],
            "trend_strength": [0.5],
            "rs_score": [0.5],
        },
        index=idx,
    )
    t = Trade(
        ticker="OK",
        entry_date=d,
        exit_date=d,
        entry_price_raw=100.0,
        entry_price_effective=100.0,
        exit_price_raw=100.0,
        exit_price_effective=100.0,
        exit_reason="test",
        return_pct=0.0,
        max_drawdown_pct=0.0,
        breakout=True,
        volume_spike=True,
        trend_confirmation=False,
        score_at_entry=5,
        strategy_mode="breakout_volume_momentum_exit",
        ranking_score=1.0,
    )
    cfg = FilterConfig(market_regime="none", relative_strength="none", trend_quality="none")
    out = filter_valid_signals_for_date(
        {"OK": df},
        [t],
        cfg,
        d,
        "combined_score",
        require_volume_spike=True,
        volume_spike_multiplier=1.2,
    )
    assert len(out) == 1
    assert out[0]["volume_spike"] is True
