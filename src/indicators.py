from __future__ import annotations

"""
Temel teknik indikatör fonksiyonları.
SMA, RSI, yuvarlanan en yüksek değer ve ortalama hacim hesaplamaları içerir.
"""

from typing import Optional

import pandas as pd

from config.settings import DATA_SETTINGS


def calculate_sma(series: pd.Series, window: int) -> pd.Series:
    """
    Basit hareketli ortalama (SMA) hesaplar.
    """
    return series.rolling(window=window, min_periods=window).mean()


def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    """
    Klasik RSI(14) formülüne yakın bir hesaplama yapar.
    Bu fonksiyon yalnızca kapanış fiyat serisini kullanır.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(to_replace=0, value=pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_rolling_high(series: pd.Series, window: int) -> pd.Series:
    """
    Belirli bir pencere için yuvarlanan en yüksek fiyatı hesaplar.
    """
    return series.rolling(window=window, min_periods=window).max()


def calculate_average_volume(series: pd.Series, window: int) -> pd.Series:
    """
    Belirli bir pencere için ortalama hacmi hesaplar.
    """
    return series.rolling(window=window, min_periods=window).mean()


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range (ATR) hesaplar.
    TR = max(high-low, |high-prev_close|, |low-prev_close|); ATR = rolling mean(TR, period).
    """
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def enrich_with_indicators(
    df: pd.DataFrame,
    breakout_lookback: Optional[int] = None,
) -> pd.DataFrame:
    """
    Verilen fiyat DataFrame'ine temel indikatör kolonlarını ekler.
    breakout_lookback verilirse deney parametresi olarak kullanılır; yoksa config kullanılır.
    Beklenen kolonlar:
    - Close
    - High
    - Volume
    """
    df = df.copy()

    lookback = breakout_lookback if breakout_lookback is not None else DATA_SETTINGS.breakout_lookback

    df["SMA20"] = calculate_sma(df["Close"], DATA_SETTINGS.sma_short_window)
    df["SMA50"] = calculate_sma(df["Close"], DATA_SETTINGS.sma_long_window)
    df["RSI14"] = calculate_rsi(df["Close"], DATA_SETTINGS.rsi_period)
    df["AvgVolume20"] = calculate_average_volume(df["Volume"], DATA_SETTINGS.volume_avg_window)

    # alpha_pead_v1: önceki bar kapanış / tepe (gap ve önceki gün tepesi kırılımı)
    df["PrevClose"] = df["Close"].shift(1)
    df["PrevBarHigh"] = df["High"].shift(1)

    # Kırılma için: bugünkü kapanış ile önceki N günün en yükseğini karşılaştırmak istiyoruz.
    rolling_high = calculate_rolling_high(df["High"], lookback)
    # Look-ahead bias engellemek için bugünün sinyalinde dünkü maksimumu kullanıyoruz.
    df["PrevHigh20"] = rolling_high.shift(1)

    # Hacim ortalaması için de bugünkü hacmi önceki günlerin ortalamasıyla kıyaslamak adına shift kullanılır.
    df["PrevAvgVolume20"] = df["AvgVolume20"].shift(1)

    # breakout_volume_low_vol: günlük getiri, 20 günlük volatilite, 60 günlük medyan eşik
    df["DailyReturn"] = df["Close"].pct_change()
    vol_20 = df["DailyReturn"].rolling(window=20, min_periods=20).std()
    df["Vol20"] = vol_20
    df["Vol20Median60"] = vol_20.rolling(window=60, min_periods=60).median()

    # breakout_volume_atr_stop: ATR(14) dinamik stop için
    df["ATR14"] = calculate_atr(df["High"], df["Low"], df["Close"], period=14)

    # Sinyal sıralama (ranking) özellikleri; mevcut kolonları değiştirmez.
    # breakout_strength: kapanışın kırılım seviyesinin ne kadar üstünde olduğu (oran).
    prev_high = df["PrevHigh20"]
    df["breakout_strength"] = (df["Close"] - prev_high) / prev_high.replace(0, float("nan"))

    # volume_ratio: günlük hacim / ortalama hacim (aynı lookback).
    avg_vol = df["PrevAvgVolume20"].replace(0, float("nan"))
    df["volume_ratio"] = df["Volume"] / avg_vol

    # trend_strength: kapanış / SMA50 (trend gücü oranı).
    df["trend_strength"] = df["Close"] / df["SMA50"].replace(0, float("nan"))

    return df

