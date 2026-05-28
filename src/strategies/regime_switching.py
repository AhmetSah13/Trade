# -*- coding: utf-8 -*-
"""
Rejim anahtarlama: trend gunlerinde kesit momentum, yatay + dusuk-vol ortaminda ortalamaya donus adaylari.

Rejim siniflari (bench trend_ok / vol_ok):
- trend_regime: trend_ok ve vol_ok
- sideways_regime: (not trend_ok) ve vol_ok
- risk_off: vol_ok degil -> islem yok
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


def _rejim_sinifi(trend_ok: bool, vol_ok: bool) -> str:
    if not vol_ok:
        return "risk_off"
    if trend_ok:
        return "trend"
    return "sideways"


class RegimeSwitchingStrategy(BaseStrategy):
    """generate_signals_universe: gunluk rejime gore momentum veya MR secimi."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        lb = int(self.config.get("momentum_lookback", 20))
        out["momentum"] = out["Close"] / out["Close"].shift(lb) - 1.0
        out = self._mr_sutunlari_ekle(out)
        out["signal"] = 0
        return out

    def _mr_sutunlari_ekle(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n = int(self.config.get("mr_range_lookback", 20))
        d5 = int(self.config.get("mr_down_lookback", 5))
        out["low_N"] = out["Low"].rolling(n, min_periods=max(5, n // 2)).min()
        out["high_N"] = out["High"].rolling(n, min_periods=max(5, n // 2)).max()
        aralik = (out["high_N"] - out["low_N"]).replace(0, np.nan)
        out["range_pos"] = (out["Close"] - out["low_N"]) / aralik
        out["mr_down"] = (out["Close"] / out["Close"].shift(d5) - 1.0) < 0
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "momentum" not in out.columns:
            lb = int(self.config.get("momentum_lookback", 20))
            out["momentum"] = out["Close"] / out["Close"].shift(lb) - 1.0
        if "range_pos" not in out.columns:
            out = self._mr_sutunlari_ekle(out)
        if "rank_score" not in out.columns:
            out["rank_score"] = np.nan
        sk = out["rank_score"].fillna(out["momentum"])
        sk = sk.fillna(-out["range_pos"].fillna(0.5))
        out["score"] = sk.fillna(0.0)
        return out

    def _gun_rejim(self, gun_grup: pd.DataFrame) -> str:
        if "trend_ok" not in gun_grup.columns or "vol_ok" not in gun_grup.columns:
            return "risk_off"
        t = bool(gun_grup["trend_ok"].fillna(False).iloc[0])
        v = bool(gun_grup["vol_ok"].fillna(False).iloc[0])
        return _rejim_sinifi(t, v)

    def generate_signals_universe(
        self, veri: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        lb = int(self.config.get("momentum_lookback", 20))
        top_k = int(self.config.get("top_k", 5))
        if top_k <= 0:
            top_k = 5
        yeniden = int(self.config.get("rebalance_every_trading_days", 5))
        mr_esik = float(self.config.get("mr_range_threshold", 0.3))

        n = int(self.config.get("mr_range_lookback", 20))
        d5 = int(self.config.get("mr_down_lookback", 5))

        satirlar: list[pd.DataFrame] = []
        for tk, df in veri.items():
            if df is None or df.empty or "Close" not in df.columns:
                continue
            parca = df.copy()
            parca["momentum"] = parca["Close"] / parca["Close"].shift(lb) - 1.0
            parca["low_N"] = parca["Low"].rolling(n, min_periods=max(5, n // 2)).min()
            parca["high_N"] = parca["High"].rolling(n, min_periods=max(5, n // 2)).max()
            aralik = (parca["high_N"] - parca["low_N"]).replace(0, np.nan)
            parca["range_pos"] = (parca["Close"] - parca["low_N"]) / aralik
            parca["mr_down"] = (parca["Close"] / parca["Close"].shift(d5) - 1.0) < 0
            parca["ticker"] = tk
            satirlar.append(parca)

        if not satirlar:
            return {}

        panel = pd.concat(satirlar, axis=0)
        panel["gun"] = pd.DatetimeIndex(panel.index).normalize()

        tum_gunler = sorted(panel["gun"].unique())
        if yeniden <= 1:
            izinli_gunler = set(tum_gunler)
        else:
            izinli_gunler = {tum_gunler[i] for i in range(0, len(tum_gunler), yeniden)}

        cikti: Dict[str, pd.DataFrame] = {}
        for tk, df in veri.items():
            if df is None or df.empty:
                continue
            c = df.copy()
            c["momentum"] = c["Close"] / c["Close"].shift(lb) - 1.0
            c = self._mr_sutunlari_ekle(c)
            c["signal"] = 0
            c["rank_score"] = np.nan
            cikti[tk] = c

        for _, gun_grup in panel.groupby("gun", sort=True):
            gun = gun_grup["gun"].iloc[0]
            if gun not in izinli_gunler:
                continue

            rej = self._gun_rejim(gun_grup)
            if rej == "risk_off":
                continue

            if rej == "trend":
                gecerli = gun_grup.dropna(subset=["momentum"])
                if gecerli.empty:
                    continue
                adet = min(top_k, len(gecerli))
                ust = gecerli.nlargest(adet, "momentum", keep="first")
                for tarih, satir in ust.iterrows():
                    tk = str(satir["ticker"])
                    if tk not in cikti or tarih not in cikti[tk].index:
                        continue
                    cikti[tk].loc[tarih, "signal"] = 1
                    cikti[tk].loc[tarih, "rank_score"] = float(satir["momentum"])

            else:
                # sideways: 5 gun dusus + aralik alt bandi
                g = gun_grup.dropna(subset=["range_pos"])
                g = g[g["mr_down"].fillna(False)]
                g = g[g["range_pos"] < mr_esik]
                if g.empty:
                    continue
                g = g.copy()
                g["_mr_skor"] = -g["range_pos"]
                adet = min(top_k, len(g))
                ust = g.nlargest(adet, "_mr_skor", keep="first")
                for tarih, satir in ust.iterrows():
                    tk = str(satir["ticker"])
                    if tk not in cikti or tarih not in cikti[tk].index:
                        continue
                    cikti[tk].loc[tarih, "signal"] = 1
                    cikti[tk].loc[tarih, "rank_score"] = float(satir["_mr_skor"])

        return cikti
