# -*- coding: utf-8 -*-
"""
Evren seviyesinde likidite filtresi (Phase 1 / 90 gün roadmap).

Kurallar:
- avg_dollar_volume_20d = son 20 gün ortalama(Close * Volume) > min_avg_dollar_volume
- close_price (son fiyat) > min_close

Backtest ve günlük sinyal üretiminde kullanılabilir.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

# Varsayılan eşikler (roadmap: $20M, $5)
DEFAULT_MIN_AVG_DOLLAR_VOLUME = 20_000_000.0
DEFAULT_MIN_CLOSE = 5.0
DEFAULT_LOOKBACK_DAYS = 20


def filter_liquid_universe(
    price_df: pd.DataFrame,
    min_avg_dollar_volume: float = DEFAULT_MIN_AVG_DOLLAR_VOLUME,
    min_close: float = DEFAULT_MIN_CLOSE,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Tek bir ticker'ın fiyat DataFrame'ini likidite kurallarına göre filtreler.

    Koşullar:
    - Son lookback_days günde ortalama(Close * Volume) >= min_avg_dollar_volume
    - Son kapanış fiyatı > min_close

    Geçerse aynı DataFrame döner, geçmezse boş DataFrame döner.
    """
    if price_df is None or price_df.empty:
        return pd.DataFrame()
    df = price_df.copy()
    if "Close" not in df.columns or "Volume" not in df.columns:
        return pd.DataFrame()
    # Son lookback_days satır
    tail = df.tail(lookback_days)
    if len(tail) < lookback_days:
        return pd.DataFrame()
    dollar_vol = (tail["Close"] * tail["Volume"]).astype(float)
    avg_dollar_volume_20d = float(dollar_vol.mean())
    last_close = float(tail["Close"].iloc[-1])
    if avg_dollar_volume_20d >= min_avg_dollar_volume and last_close >= min_close:
        return df
    return pd.DataFrame()


def filter_data_by_liquidity(
    data_by_ticker: Dict[str, pd.DataFrame],
    min_avg_dollar_volume: float = DEFAULT_MIN_AVG_DOLLAR_VOLUME,
    min_close: float = DEFAULT_MIN_CLOSE,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> Dict[str, pd.DataFrame]:
    """
    Ticker bazlı veri sözlüğünü likidite filtresinden geçirir.
    Geçemeyen ticker'lar çıkarılır.
    """
    out: Dict[str, pd.DataFrame] = {}
    for ticker, df in data_by_ticker.items():
        passed = filter_liquid_universe(
            df,
            min_avg_dollar_volume=min_avg_dollar_volume,
            min_close=min_close,
            lookback_days=lookback_days,
        )
        if not passed.empty:
            out[ticker] = passed
    return out
