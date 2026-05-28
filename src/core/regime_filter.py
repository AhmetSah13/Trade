# -*- coding: utf-8 -*-
"""
Benchmark (endeks) rejim tespiti: trend + volatilite; sinyaller shift(1) ile geciktirilir.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from src.indicators import calculate_atr, calculate_sma


def _son_yuzdelik_sira(seri: pd.Series, pencere: int) -> pd.Series:
    """Yuvarlanan pencerede son ATR değerinin yüzdelik sırası."""

    def _son(x: pd.Series) -> float:
        if x is None or len(x) < 2:
            return float("nan")
        return float(x.rank(pct=True).iloc[-1])

    min_gerek = max(pencere // 2, 20)
    return seri.rolling(int(pencere), min_periods=min_gerek).apply(_son, raw=False)


class MarketRegimeFilter:
    """Endeks OHLC üzerinde rejim kolonları üretir."""

    @staticmethod
    def detect_regime(
        df: pd.DataFrame,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Girdi: benchmark DataFrame, index tarih; High, Low, Close zorunlu.

        Çıktı: bench_SMA100, bench_SMA100_slope, bench_ATR14, bench_ATR_pct_rank,
        trend_ok, vol_ok, regime_ok (bool; shift(1) uygulanmış kararlar).
        """
        cfg = cfg or {}
        sma_p = int(cfg.get("regime_sma_period", 100))
        egim_n = int(cfg.get("regime_slope_lookback", 20))
        atr_pencere = int(cfg.get("regime_atr_window", 100))
        atr_esik = float(cfg.get("regime_atr_pct_threshold", 0.7))

        out = pd.DataFrame(index=df.index)
        close = df["Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)

        sma100 = calculate_sma(close, sma_p)
        out["bench_SMA100"] = sma100
        egim = sma100 - sma100.shift(egim_n)
        out["bench_SMA100_slope"] = egim

        atr14 = calculate_atr(high, low, close, period=14)
        out["bench_ATR14"] = atr14
        out["bench_ATR_pct_rank"] = _son_yuzdelik_sira(atr14, atr_pencere)

        trend_ham = (close > sma100) & (egim > 0)
        vol_ham = out["bench_ATR_pct_rank"] < atr_esik

        out["trend_ok"] = trend_ham.shift(1).fillna(False).astype(bool)
        out["vol_ok"] = vol_ham.shift(1).fillna(False).astype(bool)
        out["regime_ok"] = (out["trend_ok"] & out["vol_ok"]).astype(bool)

        return out
