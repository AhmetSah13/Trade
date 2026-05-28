# -*- coding: utf-8 -*-
"""Likidite filtresi testleri (90 gün roadmap)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.liquidity_filter import (
    filter_liquid_universe,
    filter_data_by_liquidity,
    DEFAULT_MIN_AVG_DOLLAR_VOLUME,
    DEFAULT_MIN_CLOSE,
)


def test_filter_liquid_universe_passes_high_volume_and_price() -> None:
    """Yüksek hacim ve fiyat > 5 geçer."""
    n = 25
    # Close=10, Volume=3e6 -> dollar_vol=30e6 ortalaması
    df = pd.DataFrame(
        {"Close": [10.0] * n, "Volume": [3_000_000.0] * n},
        index=pd.date_range("2024-01-01", periods=n, freq="B"),
    )
    out = filter_liquid_universe(df, min_avg_dollar_volume=20_000_000, min_close=5.0, lookback_days=20)
    assert not out.empty
    assert len(out) == n


def test_filter_liquid_universe_fails_low_volume() -> None:
    """Düşük ortalama dollar volume elenir."""
    n = 25
    df = pd.DataFrame(
        {"Close": [10.0] * n, "Volume": [100_000.0] * n},  # 1M dollar vol < 20M
        index=pd.date_range("2024-01-01", periods=n, freq="B"),
    )
    out = filter_liquid_universe(df, min_avg_dollar_volume=20_000_000, min_close=5.0, lookback_days=20)
    assert out.empty


def test_filter_liquid_universe_fails_low_price() -> None:
    """Fiyat < 5 elenir."""
    n = 25
    df = pd.DataFrame(
        {"Close": [3.0] * n, "Volume": [50_000_000.0] * n},
        index=pd.date_range("2024-01-01", periods=n, freq="B"),
    )
    out = filter_liquid_universe(df, min_avg_dollar_volume=20_000_000, min_close=5.0, lookback_days=20)
    assert out.empty


def test_filter_liquid_universe_insufficient_rows_returns_empty() -> None:
    """20 günden az veri boş döner."""
    df = pd.DataFrame(
        {"Close": [10.0] * 10, "Volume": [5e6] * 10},
        index=pd.date_range("2024-01-01", periods=10, freq="B"),
    )
    out = filter_liquid_universe(df, lookback_days=20)
    assert out.empty


def test_filter_data_by_liquidity_removes_low_volume_stocks() -> None:
    """Evren sözlüğünde düşük likiditeli ticker'lar çıkarılır."""
    n = 25
    data = {
        "AAPL": pd.DataFrame(
            {"Close": [150.0] * n, "Volume": [1_000_000.0] * n},
            index=pd.date_range("2024-01-01", periods=n, freq="B"),
        ),
        "PENNY": pd.DataFrame(
            {"Close": [2.0] * n, "Volume": [1e6] * n},
            index=pd.date_range("2024-01-01", periods=n, freq="B"),
        ),
    }
    out = filter_data_by_liquidity(data, min_avg_dollar_volume=20_000_000, min_close=5.0)
    assert "AAPL" in out
    assert "PENNY" not in out
