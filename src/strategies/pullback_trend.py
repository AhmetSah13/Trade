# -*- coding: utf-8 -*-
"""
Uzun trend içinde SMA20'ye yakınlık + kırılım tetikleyici.

İsteğe bağlı güçlü kırılım: günlük aralık, ortalama günlük aralığın üzerinde olmalı
(weak bounce elemesi). Ortalama bir gün geri kaydırılır (lookahead önlemi).
"""

from __future__ import annotations

import pandas as pd

from .base_strategy import BaseStrategy


class PullbackTrendStrategy(BaseStrategy):
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        dist = float(self.config.get("pullback_atr_dist", 1.0))
        atr = out["ATR14"].replace(0, float("nan"))
        out["dist_to_sma20"] = (out["Close"] - out["SMA20"]).abs() / atr

        trend = (out["Close"] > out["SMA200"]) & (out["SMA50"] > out["SMA200"])
        pullback = out["dist_to_sma20"] < dist
        trigger = out["Close"] > out["High"].shift(1)

        pencere = int(self.config.get("avg_range_window", 20))
        carpim = float(self.config.get("range_vs_avg_mult", 1.2))
        gunluk_aralik = out["High"] - out["Low"]
        ort_aralik = gunluk_aralik.rolling(pencere, min_periods=max(3, pencere // 4)).mean().shift(1)
        out["avg_range"] = ort_aralik
        out["range_genis"] = gunluk_aralik > carpim * ort_aralik
        out["strong_break"] = trigger & out["range_genis"]

        kullan_guclu = bool(self.config.get("use_strong_break", False))
        tetik = out["strong_break"] if kullan_guclu else trigger

        out["momentum_filter"] = out["Close"].pct_change(3) > -0.02

        out["signal"] = (trend & pullback & tetik & out["momentum_filter"]).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "dist_to_sma20" not in out.columns:
            out = self.generate_signals(out)
        out["score"] = out["SMA50"].diff() + (1.0 / (out["dist_to_sma20"] + 1e-5))
        return out
