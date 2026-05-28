# -*- coding: utf-8 -*-
"""
MVP sistem stratejisi:
- momentum_20 = Close / Close.shift(20) - 1
- market_momentum = bench_Close / bench_Close.shift(50) - 1
- signal = (earnings_surprise > 0.05) ve (momentum_20 > 0) ve (market_good)
- score = earnings_surprise

Not: Giris T+1 acilis ve cikis 5 gun sonra, konfigurasyon/simulator ile yonetilir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


class MVPSystemStrategy(BaseStrategy):
    """Earnings + momentum kombinasyonu icin minimum uygulanabilir strateji."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        esik = float(self.config.get("surprise_threshold", 0.05))
        m_lb = int(self.config.get("market_momentum_lookback", 50))
        if "earnings_surprise" not in out.columns:
            out["earnings_surprise"] = np.nan
        if "bench_Close" not in out.columns:
            out["bench_Close"] = np.nan
        out["momentum_20"] = out["Close"] / out["Close"].shift(20) - 1.0
        out["market_momentum"] = out["bench_Close"] / out["bench_Close"].shift(m_lb) - 1.0
        out["market_good"] = (pd.to_numeric(out["market_momentum"], errors="coerce") > 0.0).astype(int)
        sur = pd.to_numeric(out["earnings_surprise"], errors="coerce")
        mom = pd.to_numeric(out["momentum_20"], errors="coerce")
        mkt = pd.to_numeric(out["market_good"], errors="coerce")
        out["signal"] = ((sur > esik) & (mom > 0.0) & (mkt > 0.0)).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "earnings_surprise" not in out.columns:
            out["earnings_surprise"] = np.nan
        out["score"] = pd.to_numeric(out["earnings_surprise"], errors="coerce").fillna(0.0)
        return out
