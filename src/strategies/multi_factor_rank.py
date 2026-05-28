# -*- coding: utf-8 -*-
"""
Gunluk kesit coklu faktor siralama: momentum, dusuk vol, likidite, trend gucu.

Faktorler bir gun kaydirilmis (shift(1)); her islem gunu rank(pct=True) ile birlestirilir.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


def _agirliklari_al(cfg: Dict[str, Any]) -> Dict[str, float]:
    w = cfg.get("weights")
    if not isinstance(w, dict):
        w = {}
    return {
        "momentum": float(w.get("momentum", 0.4)),
        "low_vol": float(w.get("low_vol", 0.2)),
        "liquidity": float(w.get("liquidity", 0.2)),
        "trend": float(w.get("trend", 0.2)),
    }


class MultiFactorRankStrategy(BaseStrategy):
    """generate_signals_universe ile gunluk top_k; istege bagli regime_ok filtresi."""

    def _faktorler(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ticker bazli faktor serileri (sinyal gunu icin shift(1) uygulanmis)."""
        out = df.copy()
        lb = int(self.config.get("momentum_lookback", 20))
        vw = int(self.config.get("vol_window", 20))

        mom = out["Close"] / out["Close"].shift(lb) - 1.0
        out["f_momentum"] = mom.shift(1)

        getiri = out["Close"].pct_change()
        rv = getiri.rolling(vw, min_periods=max(5, vw // 2)).std()
        out["f_low_vol"] = (-rv).shift(1)

        dv = out["Close"] * out["Volume"].astype(float)
        adv20 = dv.rolling(20, min_periods=10).mean().shift(1)
        out["f_liquidity"] = np.log(adv20.clip(lower=1.0))

        atr = out["ATR14"].replace(0, np.nan)
        out["f_trend"] = ((out["Close"] - out["SMA50"]) / atr).shift(1)
        return out

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        o = self._faktorler(df)
        o["signal"] = 0
        return o

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        o = df.copy()
        if "mf_score" not in o.columns:
            o = self._faktorler(o)
            o["mf_score"] = 0.0
        o["score"] = o["mf_score"].fillna(0.0)
        return o

    def generate_signals_universe(
        self, veri: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        lb = int(self.config.get("momentum_lookback", 20))
        top_k = int(self.config.get("top_k", 5))
        if top_k <= 0:
            top_k = 5
        yeniden = int(self.config.get("rebalance_every_trading_days", 5))
        rejim = bool(self.config.get("use_regime_filter", False))

        ag = _agirliklari_al(self.config)
        s = sum(ag.values())
        if s > 0:
            ag = {k: v / s for k, v in ag.items()}

        parcalar: list[pd.DataFrame] = []
        for tk, df in veri.items():
            if df is None or df.empty or "Close" not in df.columns:
                continue
            if "SMA50" not in df.columns or "ATR14" not in df.columns:
                continue
            p = self._faktorler(df.copy())
            p["ticker"] = tk
            parcalar.append(p)

        if not parcalar:
            return {}

        panel = pd.concat(parcalar, axis=0)
        panel["gun"] = pd.DatetimeIndex(panel.index).normalize()

        tum_gunler = sorted(panel["gun"].unique())
        if yeniden <= 1:
            izinli = set(tum_gunler)
        else:
            izinli = {tum_gunler[i] for i in range(0, len(tum_gunler), yeniden)}

        cikti: Dict[str, pd.DataFrame] = {}
        for tk, df in veri.items():
            if df is None or df.empty:
                continue
            c = self._faktorler(df.copy())
            c["signal"] = 0
            c["mf_score"] = np.nan
            cikti[tk] = c

        faktor_kolonlari = ["f_momentum", "f_low_vol", "f_liquidity", "f_trend"]

        for _, gun_grup in panel.groupby("gun", sort=True):
            gun = gun_grup["gun"].iloc[0]
            if gun not in izinli:
                continue

            if rejim:
                if "regime_ok" not in gun_grup.columns:
                    continue
                if not bool(gun_grup["regime_ok"].fillna(False).iloc[0]):
                    continue

            g = gun_grup.dropna(subset=faktor_kolonlari)
            if g.empty:
                continue

            r_m = g["f_momentum"].rank(method="average", pct=True)
            r_v = g["f_low_vol"].rank(method="average", pct=True)
            r_l = g["f_liquidity"].rank(method="average", pct=True)
            r_t = g["f_trend"].rank(method="average", pct=True)

            toplam = (
                ag["momentum"] * r_m
                + ag["low_vol"] * r_v
                + ag["liquidity"] * r_l
                + ag["trend"] * r_t
            )
            g = g.copy()
            g["_mf_toplam"] = toplam.values
            adet = min(top_k, len(g))
            ust = g.nlargest(adet, "_mf_toplam", keep="first")

            for tarih, satir in ust.iterrows():
                tk = str(satir["ticker"])
                if tk not in cikti or tarih not in cikti[tk].index:
                    continue
                cikti[tk].loc[tarih, "signal"] = 1
                cikti[tk].loc[tarih, "mf_score"] = float(satir["_mf_toplam"])

        return cikti
