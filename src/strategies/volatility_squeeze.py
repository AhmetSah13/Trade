# -*- coding: utf-8 -*-
"""Düşük ATR yüzdelik dilimi + günlük genişleme + uzun trend."""

from __future__ import annotations

import pandas as pd

from .base_strategy import BaseStrategy


class VolatilitySqueezeStrategy(BaseStrategy):
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        window = int(self.config.get("atr_percentile_window", 60))
        threshold = float(self.config.get("squeeze_threshold", 0.2))

        # Pencere içinde son ATR'ın yüzdelik sırası
        out["atr_pct"] = out["ATR14"].rolling(window, min_periods=window).rank(pct=True)

        tr_ort = out["TR"].rolling(10, min_periods=10).mean()
        squeeze = out["atr_pct"] < threshold
        expansion = (out["High"] - out["Low"]) > tr_ort
        trend = out["Close"] > out["SMA200"]

        out["signal"] = (squeeze & expansion & trend).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "atr_pct" not in out.columns:
            out = self.generate_signals(out)
        out["score"] = -out["atr_pct"]
        return out
