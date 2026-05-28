# -*- coding: utf-8 -*-
"""alpha_pead_v1 PEAD-proksi giriş sinyali."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from src.signals import (
    PEAD_V1_GAP_MAX_PCT,
    PEAD_V1_GAP_MIN_PCT,
    PEAD_V1_SCORE_CANDIDATE_PERCENTILE,
    PEAD_V1_SCORE_RANK_MODE,
    PEAD_V1_SCORE_TOP_N_PER_DAY,
    PEAD_V1_VOLUME_RATIO_MIN,
    compute_pead_v1_score_from_row,
    compute_raw_signals_from_row,
    entry_condition_met,
)


def _row(**kwargs) -> pd.Series:
    base = {
        "Close": 100.0,
        "Open": 100.0,
        "High": 101.0,
        "Low": 99.0,
        "Volume": 1e6,
        "PrevClose": 97.0,
        "PrevBarHigh": 98.5,
        "PrevHigh20": 95.0,
        "PrevAvgVolume20": 5e5,
        "SMA20": 99.0,
        "SMA50": 98.0,
        "RSI14": 50.0,
        "volume_ratio": 2.0,
        "pead_spy_regime_ok": True,
    }
    base.update(kwargs)
    return pd.Series(base)


def test_pead_v1_tam_eslesme():
    """Gap bandı, hacim, önceki kapanış üstü, SPY rejimi, üst bölge kapanış; skor sabit eşikte değil."""
    prev_c = 100.0
    o = 108.0  # %8 gap (üst band)
    close = 109.0
    r = _row(
        PrevClose=prev_c,
        Open=o,
        Close=close,
        High=110.0,
        Low=100.0,
        volume_ratio=4.0,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_gap_ok"] is True
    assert raw["pead_vol_ratio_ok"] is True
    assert raw["pead_close_above_prev_close_ok"] is True
    assert raw["pead_spy_regime_ok"] is True
    assert raw["pead_follow_through_ok"] is True
    assert raw["pead_score"] is not None
    assert raw["pead_score_ok"] is True
    assert raw["pead_v1_entry"] is True
    assert entry_condition_met(
        False,
        False,
        False,
        "alpha_pead_v1",
        pead_v1_entry=raw["pead_v1_entry"],
    ) is True


def test_pead_v1_dusuk_skor_yine_giris():
    """Düşük pead_score: çekirdek filtreler geçiyorsa giriş açılır (sıralama backtest’te)."""
    r = _row(
        PrevClose=100.0,
        Open=102.0,  # %2 gap (alt sınır)
        Close=102.5,
        High=103.0,
        Low=100.0,
        volume_ratio=PEAD_V1_VOLUME_RATIO_MIN,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_gap_ok"] is True
    assert raw["pead_score_ok"] is True
    assert raw["pead_v1_entry"] is True


def test_pead_v1_gap_asiri_buyuk():
    """gap_percent > %8 reddedilir."""
    r = _row(
        PrevClose=100.0,
        Open=109.5,
        Close=110.0,
        High=111.0,
        Low=100.0,
        volume_ratio=2.0,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_gap_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_gap_alt_sinir_alti():
    o = 101.5  # %1.5 < PEAD_V1_GAP_MIN_PCT
    r = _row(PrevClose=100.0, Open=o, Close=102.0, High=103.0, Low=100.0, volume_ratio=2.0)
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_gap_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_hacim_orani_dusuk():
    r = _row(
        PrevClose=100.0,
        Open=103.0,
        Close=104.0,
        High=105.0,
        Low=100.0,
        volume_ratio=PEAD_V1_VOLUME_RATIO_MIN - 0.01,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_vol_ratio_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_spy_rejim_kapali():
    r = _row(
        PrevClose=100.0,
        Open=108.0,
        Close=109.0,
        High=110.0,
        Low=100.0,
        volume_ratio=4.0,
        pead_spy_regime_ok=False,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_spy_regime_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_follow_through_zayif():
    r = _row(
        PrevClose=100.0,
        Open=103.0,
        Close=100.5,
        High=110.0,
        Low=100.0,
        volume_ratio=2.0,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_follow_through_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_kapanis_onceki_kapanisa_esit_degil():
    r = _row(
        PrevClose=100.0,
        Open=103.0,
        Close=100.0,
        High=104.0,
        Low=99.0,
        volume_ratio=2.0,
        pead_spy_regime_ok=True,
    )
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_close_above_prev_close_ok"] is False
    assert raw["pead_v1_entry"] is False


def test_pead_v1_acilis_yoksa_giris_yok():
    r = _row(Open=pd.NA, PrevClose=100.0, Close=102.0, High=103.0, Low=100.0, volume_ratio=2.0)
    raw = compute_raw_signals_from_row(r, volume_spike_multiplier=1.2)
    assert raw["pead_gap_ok"] is False


def test_pead_v1_gap_sinirlari_sabit():
    assert PEAD_V1_GAP_MIN_PCT == 2.0
    assert PEAD_V1_GAP_MAX_PCT == 8.0
    assert PEAD_V1_SCORE_RANK_MODE == "top_n"
    assert PEAD_V1_SCORE_TOP_N_PER_DAY == 10
    assert PEAD_V1_SCORE_CANDIDATE_PERCENTILE == 80.0


def test_compute_pead_v1_score_formul():
    """
    (gap_pct/5)*(volume_ratio/2)*follow_through_fraction
    gap 5%, vr 2, ft 1 -> 1*1*1 = 1
    """
    r = pd.Series(
        {
            "PrevClose": 100.0,
            "Open": 105.0,
            "High": 106.0,
            "Low": 100.0,
            "Close": 106.0,
            "volume_ratio": 2.0,
        }
    )
    s = compute_pead_v1_score_from_row(r)
    assert s is not None
    assert abs(s - 1.0) < 1e-6


def test_apply_pead_v1_score_ranking_top_n():
    """Aynı gün üç aday; top_n=2 iken en yüksek iki pead_score kalır."""
    from src.backtest import Trade, apply_pead_v1_score_ranking

    g = pd.Timestamp("2024-06-01")

    def _t(ticker: str, ps: float) -> Trade:
        return Trade(
            ticker=ticker,
            entry_date=g,
            exit_date=g,
            entry_price_raw=1.0,
            entry_price_effective=1.0,
            exit_price_raw=1.0,
            exit_price_effective=1.0,
            exit_reason="time_exit",
            return_pct=0.0,
            max_drawdown_pct=0.0,
            breakout=False,
            volume_spike=False,
            trend_confirmation=False,
            score_at_entry=0,
            strategy_mode="alpha_pead_v1",
            ranking_score=0.0,
            pead_score_at_entry=ps,
        )

    inp = [_t("A", 0.1), _t("B", 0.9), _t("C", 0.5)]
    with patch("src.signals.PEAD_V1_SCORE_TOP_N_PER_DAY", 2):
        out = apply_pead_v1_score_ranking(inp, "alpha_pead_v1")
    tickers = {t.ticker for t in out}
    assert tickers == {"B", "C"}


def test_apply_pead_v1_score_ranking_breakout_modu_degistirmez():
    from src.backtest import Trade, apply_pead_v1_score_ranking

    g = pd.Timestamp("2024-06-01")
    t = Trade(
        ticker="X",
        entry_date=g,
        exit_date=g,
        entry_price_raw=1.0,
        entry_price_effective=1.0,
        exit_price_raw=1.0,
        exit_price_effective=1.0,
        exit_reason="x",
        return_pct=0.0,
        max_drawdown_pct=0.0,
        breakout=True,
        volume_spike=True,
        trend_confirmation=False,
        score_at_entry=0,
        strategy_mode="breakout_volume_momentum_exit",
        ranking_score=1.0,
        pead_score_at_entry=None,
    )
    assert apply_pead_v1_score_ranking([t], "breakout_volume_momentum_exit") == [t]
