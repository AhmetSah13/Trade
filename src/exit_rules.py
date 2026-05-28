# -*- coding: utf-8 -*-
"""
Modüler çıkış kuralı çerçevesi.
Koruyucu çıkışlar (stop_loss, take_profit) backtest içinde önce değerlendirilir;
bu modül strateji/discretionary çıkışları (momentum, time, atr_trailing, n_day_low, vb.) değerlendirir.

Öncelik (aynı bar’da birden fazla tetiklenirse):
  1) Koruyucu: stop_loss, take_profit (backtest katmanında)
  2) Discretionary: exit_mode’a göre bu modülde
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import VALID_EXIT_MODES

logger = logging.getLogger(__name__)


def _safe_float(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        return None if (v != v) else v
    except (TypeError, ValueError):
        return None


def _get_atr_series(
    df: pd.DataFrame,
    atr_period: int,
) -> pd.Series:
    """
    İstenen periyot için ATR serisini döndürür.

    - Eğer DataFrame'de hazır bir ATR kolonu varsa (örn. ATR14) onu kullanır.
    - Aksi halde df[High, Low, Close] üzerinden ATR'i yeniden hesaplar ve
      sonuç serisini döndürür.
    """
    atr_col = f"ATR{atr_period}"
    if atr_col in df.columns:
        return df[atr_col]
    if "ATR14" in df.columns and atr_period == 14:
        return df["ATR14"]

    # Dinamik hesaplama: indicators.calculate_atr kullanılır.
    try:
        from .indicators import calculate_atr  # yerel import, döngüden kaçınmak için
    except ImportError:  # pragma: no cover - teorik hata
        raise

    return calculate_atr(df["High"], df["Low"], df["Close"], period=atr_period)


def evaluate_discretionary_exit(
    exit_mode: str,
    df: pd.DataFrame,
    entry_index: int,
    current_index: int,
    entry_price_raw: float,
    holding_days: int,
    atr_period: int = 14,
    atr_multiplier: float = 2.0,
    exit_lookback: int = 10,
) -> Tuple[bool, str, float]:
    """
    Strateji/discretionary çıkışı değerlendirir.
    Koruyucu (stop_loss / take_profit) backtest tarafında önce kontrol edilir; burada sadece
    exit_mode’a göre momentum, time, atr_trailing, n_day_low, hybrid mantığı vardır.

    Döndürür: (triggered, exit_reason, exit_price_raw).
    exit_price_raw tetiklenmediyse 0.0 olabilir; backtest kapanış fiyatını kullanır.
    """
    mode = (exit_mode or "momentum_sma20").strip().lower()
    if mode not in VALID_EXIT_MODES:
        logger.warning("Bilinmeyen exit_mode '%s', momentum_sma20 kullanılıyor.", exit_mode)
        mode = "momentum_sma20"

    today = df.iloc[current_index]
    close = float(today["Close"])
    bars_held = current_index - entry_index

    # --- time_exit: sadece max holding süresi
    if mode == "time_exit":
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # --- momentum_sma20: close < SMA20
    if mode == "momentum_sma20":
        sma20 = today.get("SMA20")
        if sma20 is not None and _safe_float(sma20) is not None:
            if close < float(sma20):
                return True, "momentum_sma20", close
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # --- hybrid_momentum_time: close < SMA20 VEYA holding_days
    if mode == "hybrid_momentum_time":
        sma20 = today.get("SMA20")
        if sma20 is not None and _safe_float(sma20) is not None and close < float(sma20):
            return True, "momentum_sma20", close
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # --- atr_trailing: trailing stop = highest_since_entry - atr_multiplier * ATR
    if mode == "atr_trailing":
        df_since = df.iloc[entry_index : current_index + 1]
        highest_since = float(df_since["Close"].max())
        atr_series = _get_atr_series(df, atr_period)
        atr_val = atr_series.iloc[current_index]
        atr_f = _safe_float(atr_val)
        if atr_f is not None and atr_f > 0:
            trail = highest_since - atr_multiplier * atr_f
            if close < trail:
                return True, "atr_trailing", close
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # --- n_day_low_exit: close < son exit_lookback günün (dün dahil) en düşük low’u (look-ahead yok)
    if mode == "n_day_low_exit":
        start_prev = max(0, current_index - exit_lookback)
        end_prev = current_index  # bugün hariç, düne kadar
        if end_prev > start_prev and "Low" in df.columns:
            rolling_low = float(df["Low"].iloc[start_prev:end_prev].min())
            if close < rolling_low:
                return True, "n_day_low_exit", close
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # --- take_profit_stop_loss: discretionary kısmı sadece time (take_profit/stop backtest’te)
    if mode == "take_profit_stop_loss":
        if bars_held >= holding_days:
            return True, "time_exit", close
        return False, "", 0.0

    # Varsayılan: momentum_sma20 + time
    sma20 = today.get("SMA20")
    if sma20 is not None and _safe_float(sma20) is not None and close < float(sma20):
        return True, "momentum_sma20", close
    if bars_held >= holding_days:
        return True, "time_exit", close
    return False, "", 0.0


def check_protective_take_profit(
    current_close: float,
    entry_price_raw: float,
    take_profit_pct: Optional[float],
) -> Tuple[bool, float]:
    """
    Koruyucu take profit: getiri >= take_profit_pct ise çık.
    Döndürür: (triggered, exit_price_raw).
    """
    if take_profit_pct is None or take_profit_pct <= 0:
        return False, 0.0
    threshold = entry_price_raw * (1.0 + take_profit_pct)
    if current_close >= threshold:
        return True, current_close
    return False, 0.0


def check_protective_stop_loss(
    low_price: float,
    entry_price_raw: float,
    stop_loss: float,
) -> Tuple[bool, float]:
    """
    Koruyucu stop loss: gün içi low <= entry * (1 - stop_loss) ise çık.
    Döndürür: (triggered, exit_price_raw). exit_price_raw = entry * (1 - stop_loss).
    """
    if stop_loss <= 0:
        return False, 0.0
    stop_level = entry_price_raw * (1.0 - stop_loss)
    if low_price <= stop_level:
        return True, stop_level
    return False, 0.0
