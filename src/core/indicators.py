# -*- coding: utf-8 -*-
"""
Araştırma stratejileri için OHLCV üzerinde SMA20/50/200, ATR14, gerçek aralık (TR).
Mevcut src.indicators fonksiyonlarını yeniden kullanır.
"""

from __future__ import annotations

import pandas as pd

from src.indicators import calculate_atr, calculate_sma


def enrich_research_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Date index veya sütunlu OHLCV DataFrame'ine strateji kolonlarını ekler.
    Index DatetimeIndex değilse 'Date' sütunu index yapılır (data_loader bunu sağlar).
    """
    out = df.copy()
    if "Close" not in out.columns:
        raise ValueError("DataFrame Close kolonu içermeli")

    high = out["High"]
    low = out["Low"]
    close = out["Close"]
    prev_close = close.shift(1)
    out["TR"] = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["SMA20"] = calculate_sma(close, 20)
    out["SMA50"] = calculate_sma(close, 50)
    out["SMA200"] = calculate_sma(close, 200)
    out["ATR14"] = calculate_atr(high, low, close, period=14)
    return out
