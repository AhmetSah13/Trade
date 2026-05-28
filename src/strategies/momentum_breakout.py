# -*- coding: utf-8 -*-
"""
Güçlü fiyat hareketinin devamı (kırılım + ivme; ortalamaya dönüş değil).

İsteğe bağlı: hacim oranı, ATR rejim yüzdesi, piyasa endeks filtresi, kırılım tamponu.
Tüm gecikmeli bilgi shift ile; bugünkü Volume/Close ile güncel tetik.
"""

from __future__ import annotations

import pandas as pd

from .base_strategy import BaseStrategy


def _yuvarlanan_yuzdelik_sira(seri: pd.Series, pencere: int) -> pd.Series:
    """Pencere içinde son ATR değerinin yüzdelik sırası (yalnız geçmiş çubuklar)."""

    def _son(x: pd.Series) -> float:
        if x is None or len(x) < 2:
            return float("nan")
        return float(x.rank(pct=True).iloc[-1])

    min_gerek = max(pencere // 2, 20)
    return seri.rolling(int(pencere), min_periods=min_gerek).apply(_son, raw=False)


class MomentumBreakoutStrategy(BaseStrategy):
    """Yükselen trend içinde N günlük yüksek kırılımı; filtreler YAML ile açılıp kapanır."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n = int(self.config.get("breakout_lookback", 20))
        w = int(self.config.get("avg_range_window", 20))
        carpim = float(self.config.get("range_vs_avg_mult", 1.5))
        mom_lb = int(self.config.get("momentum_lookback", 5))

        hacim_filtre = bool(self.config.get("use_volume_filter", False))
        vol_pencere = int(self.config.get("volume_ma_window", 20))
        vol_esik = float(self.config.get("volume_ratio_min", 1.5))

        atr_filtre = bool(self.config.get("use_atr_regime_filter", False))
        atr_pencere = int(self.config.get("atr_rank_window", 126))
        atr_ust_sinir = float(self.config.get("atr_rank_max_pct", 0.7))

        piyasa_filtre = bool(self.config.get("use_market_regime_filter", False))
        tampon = float(self.config.get("breakout_buffer_pct", 0.0))

        onceki_max_high = out["High"].rolling(n, min_periods=n).max().shift(1)
        out["breakout_ref_high"] = onceki_max_high
        esik_fiyat = onceki_max_high * (1.0 + tampon)
        kirilim = out["Close"] > esik_fiyat

        trend = (out["Close"] > out["SMA50"]) & (out["SMA50"] > out["SMA200"])

        gunluk_aralik = out["High"] - out["Low"]
        ort_aralik = gunluk_aralik.rolling(w, min_periods=w).mean().shift(1)
        out["avg_range"] = ort_aralik
        genis_aralik = gunluk_aralik > carpim * ort_aralik

        mom_getiri = out["Close"] / out["Close"].shift(mom_lb) - 1.0
        out["momentum_return"] = mom_getiri
        mom_pozitif = mom_getiri > 0

        kosul = kirilim & trend & genis_aralik & mom_pozitif

        if hacim_filtre:
            if "Volume" not in out.columns:
                kosul = pd.Series(False, index=out.index)
            else:
                vol_orta = (
                    out["Volume"]
                    .rolling(vol_pencere, min_periods=vol_pencere)
                    .mean()
                    .shift(1)
                )
                oran = out["Volume"] / vol_orta.replace(0, float("nan"))
                out["volume_ratio"] = oran
                kosul = kosul & (oran > vol_esik)

        if atr_filtre and "ATR14" in out.columns:
            atr_pct = _yuvarlanan_yuzdelik_sira(out["ATR14"], atr_pencere)
            out["atr_pct_rank"] = atr_pct
            kosul = kosul & atr_pct.notna() & (atr_pct < atr_ust_sinir)

        if piyasa_filtre:
            if "bench_Close" in out.columns and "bench_SMA200" in out.columns:
                piyasa_ok = (out["bench_Close"] > out["bench_SMA200"]) & out[
                    "bench_Close"
                ].notna() & out["bench_SMA200"].notna()
                kosul = kosul & piyasa_ok
            else:
                kosul = pd.Series(False, index=out.index)

        out["signal"] = kosul.fillna(False).astype(int)
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "breakout_ref_high" not in out.columns:
            out = self.generate_signals(out)

        ref_guvenli = out["breakout_ref_high"].where(out["breakout_ref_high"] > 0)
        kirim_gucu = out["Close"] / ref_guvenli

        mom = out["momentum_return"]
        ort_guvenli = out["avg_range"].where(out["avg_range"] > 0)
        gunluk_aralik = out["High"] - out["Low"]
        aralik_oran = gunluk_aralik / (ort_guvenli + 1e-9)

        skor = kirim_gucu.fillna(0) + mom.fillna(0) + aralik_oran.fillna(0)
        if "volume_ratio" in out.columns:
            skor = skor + out["volume_ratio"].fillna(0).clip(upper=5.0)
        skor = skor.replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
        out["score"] = skor
        return out
