# -*- coding: utf-8 -*-
"""
Kazanç surprizi sonrasi drift: sinyal T gunu (bilinen surpriz), giris T+1 acilis (entry_timing).

Yalnizca earnings_surprise > esik ile long; diger gunler sinyal yok.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


class EarningsDriftStrategy(BaseStrategy):
    """eps_actual / eps_estimate tabanli surpriz; NaN satirlarda sinyal uretilmez."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        esik = float(self.config.get("surprise_threshold", 0.05))
        if "earnings_surprise" not in out.columns:
            out["earnings_surprise"] = np.nan
        sur = pd.to_numeric(out["earnings_surprise"], errors="coerce")
        out["signal"] = ((sur > esik) & sur.notna()).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "earnings_surprise" not in out.columns:
            out["earnings_surprise"] = np.nan
        sk = pd.to_numeric(out["earnings_surprise"], errors="coerce")
        out["score"] = sk.fillna(0.0)
        return out
