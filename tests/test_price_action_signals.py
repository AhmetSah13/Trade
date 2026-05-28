# -*- coding: utf-8 -*-
from __future__ import annotations

import pandas as pd

from src.portfolio_engine import PortfolioEngine
from src.shadow_tracker import ShadowTracker
from src.signals import PRICE_SIGNAL_BREAKOUT, PRICE_SIGNAL_MEAN_REV, detect_price_signals


def _df_breakout_icin() -> pd.DataFrame:
    """PrevHigh20 / PrevAvgVolume20 ile kesin breakout + hacim."""
    ix = pd.date_range("2024-01-01", periods=30, freq="B")
    close = [100.0 + i * 0.05 for i in range(30)]
    vol = [1_000_000.0 + i * 1000 for i in range(30)]
    df = pd.DataFrame(
        {
            "Close": close,
            "Volume": vol,
            "Open": [c - 0.1 for c in close],
            "PrevHigh20": [close[i - 1] if i > 0 else 99.0 for i in range(30)],
            "PrevAvgVolume20": [800_000.0] * 30,
            "RSI14": [50.0] * 30,
        },
        index=ix,
    )
    df.iloc[-1, df.columns.get_loc("Close")] = df.iloc[-2]["PrevHigh20"] + 2.0
    df.iloc[-1, df.columns.get_loc("Volume")] = 2_000_000.0
    return df


def test_detect_price_signals_breakout() -> None:
    df = _df_breakout_icin()
    gun = df.index[-1].date()
    cikti = detect_price_signals(df, signal_date=gun, volume_multiplier=1.2)
    assert len(cikti) == 1
    assert cikti[0]["strategy_type"] == "price_action"
    assert cikti[0]["signal_subtype"] == PRICE_SIGNAL_BREAKOUT
    assert cikti[0]["confidence_level"] == "medium"


def test_detect_price_signals_mean_reversion() -> None:
    ix = pd.date_range("2024-01-01", periods=30, freq="B")
    close = [100.0 + (i % 3) * 0.1 for i in range(30)]
    df = pd.DataFrame(
        {
            "Close": close,
            "Volume": [1_500_000.0] * 30,
            "Open": [c - 0.2 for c in close],
            "PrevHigh20": [110.0] * 30,
            "PrevAvgVolume20": [1_000_000.0] * 30,
            "RSI14": [25.0] * 30,
        },
        index=ix,
    )
    df.iloc[-1, df.columns.get_loc("Close")] = float(df.iloc[-2]["Close"]) + 0.5
    df.iloc[-1, df.columns.get_loc("Open")] = float(df.iloc[-1]["Close"]) - 0.3
    gun = df.index[-1].date()
    cikti = detect_price_signals(df, signal_date=gun, volume_multiplier=1.2, rsi_oversold_max=30.0)
    assert len(cikti) == 1
    assert cikti[0]["signal_subtype"] == PRICE_SIGNAL_MEAN_REV
    assert cikti[0]["confidence_level"] == "low"


def test_portfolio_engine_price_action_skor() -> None:
    motor = PortfolioEngine({"max_positions": 5, "capital": 1.0})
    orta = pd.Series({"strategy_type": "price_action", "weight_multiplier": 1.0})
    dusuk = pd.Series({"strategy_type": "price_action", "weight_multiplier": 0.5})
    assert abs(motor.compute_signal_score(orta) - 1.0) < 1e-9
    assert abs(motor.compute_signal_score(dusuk) - 0.5) < 1e-9


def test_shadow_breakdown_price_medium_low() -> None:
    takip = ShadowTracker()
    takip.trades = [
        {
            "ticker": "X",
            "status": "closed",
            "strategy_type": "price_action",
            "confidence_level": "medium",
            "realized_return": 0.01,
            "expected_return": 0.012,
        },
        {
            "ticker": "Y",
            "status": "closed",
            "strategy_type": "price_action",
            "confidence_level": "low",
            "realized_return": -0.005,
            "expected_return": 0.012,
        },
    ]
    cikti = takip.compute_strategy_breakdown()
    assert "price_medium" in cikti
    assert "price_low" in cikti
