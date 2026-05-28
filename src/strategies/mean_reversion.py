# -*- coding: utf-8 -*-
"""Kısa vadeli aralık konumu + uzun trend filtresi ile mean reversion sinyali."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n = int(self.config.get("lookback_N", 10))
        threshold = float(self.config.get("threshold", 0.2))

        out["low_N"] = out["Low"].rolling(n, min_periods=n).min()
        out["high_N"] = out["High"].rolling(n, min_periods=n).max()
        aralik = (out["high_N"] - out["low_N"]).replace(0, np.nan)
        out["range_pos"] = (out["Close"] - out["low_N"]) / aralik

        out["signal"] = (
            (out["range_pos"] < threshold)
            & (out["Close"] > out["SMA50"])
            & (out["SMA50"] > out["SMA200"])
        ).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "range_pos" not in out.columns:
            out = self.generate_signals(out)
        out["score"] = -out["range_pos"]
        return out
