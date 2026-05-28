# -*- coding: utf-8 -*-
"""
Günlük kesit sıralama: momentum (+ isteğe bağlı çoklu faktör).

İsteğe bağlı: piyasa rejimi (endeks > yapılandırılabilir MA, eğim), N günde bir rebalance,
likidite tabanı, kesit volatilite tavanı, düşük-vol / boyut eğimi (ADV sıralaması).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy


class CrossSectionalMomentumStrategy(BaseStrategy):
    """Tarih bazında birleşik sıralama; `generate_signals_universe` run_research tarafından çağrılır."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        lb = int(self.config.get("momentum_lookback", 20))
        out = df.copy()
        out["momentum"] = out["Close"] / out["Close"].shift(lb) - 1.0
        out["signal"] = 0
        return out

    def compute_score(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "momentum" not in out.columns:
            lb = int(self.config.get("momentum_lookback", 20))
            out["momentum"] = out["Close"] / out["Close"].shift(lb) - 1.0
        if "rank_score" in out.columns:
            out["score"] = out["rank_score"].fillna(out["momentum"]).fillna(0.0)
        else:
            out["score"] = out["momentum"].fillna(0.0)
        return out

    def _rejim_gunuygunmu(self, gun_grup: pd.DataFrame) -> bool:
        if not bool(self.config.get("use_market_regime_filter", False)):
            return True
        kol_ma = str(self.config.get("market_regime_ma_column", "bench_SMA_regime"))
        if kol_ma not in gun_grup.columns:
            kol_ma = "bench_SMA200"
        if "bench_Close" not in gun_grup.columns or kol_ma not in gun_grup.columns:
            return False
        bc = float(gun_grup["bench_Close"].iloc[0])
        bma = float(gun_grup[kol_ma].iloc[0])
        if not (np.isfinite(bc) and np.isfinite(bma) and bc > bma):
            return False
        if bool(self.config.get("use_market_regime_slope", False)):
            if "bench_regime_slope" not in gun_grup.columns:
                return False
            sl = float(gun_grup["bench_regime_slope"].iloc[0])
            if not np.isfinite(sl) or sl < float(
                self.config.get("market_regime_min_slope", 0.0)
            ):
                return False
        return True

    def generate_signals_universe(
        self, veri: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        lb = int(self.config.get("momentum_lookback", 20))
        top_k = int(self.config.get("top_k", 5))
        if top_k <= 0:
            top_k = 5

        yeniden = int(self.config.get("rebalance_every_trading_days", 1))
        coklu = bool(self.config.get("use_multi_factor_rank", False))

        rv_pencere = int(self.config.get("realized_vol_window", 20))
        min_adv = self.config.get("min_dollar_volume_ma20")
        min_adv_f = float(min_adv) if min_adv is not None else None
        vol_pct_ust = self.config.get("max_cross_sectional_vol_pctile")
        vol_pct_f = float(vol_pct_ust) if vol_pct_ust is not None else None

        agirlik_vol = float(self.config.get("multi_factor_vol_rank_weight", 0.0))
        agirlik_boyut = float(self.config.get("multi_factor_adv_rank_weight", 0.0))

        satirlar: list[pd.DataFrame] = []
        for tk, df in veri.items():
            if df is None or df.empty or "Close" not in df.columns:
                continue
            parca = df.copy()
            parca["momentum"] = parca["Close"] / parca["Close"].shift(lb) - 1.0
            getiri = parca["Close"].pct_change()
            parca["rv20"] = getiri.rolling(rv_pencere, min_periods=max(5, rv_pencere // 2)).std()
            dv = parca["Close"] * parca["Volume"].astype(float)
            parca["adv_ma20"] = dv.rolling(20, min_periods=10).mean().shift(1)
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
            getiri = c["Close"].pct_change()
            c["rv20"] = getiri.rolling(rv_pencere, min_periods=max(5, rv_pencere // 2)).std()
            dv = c["Close"] * c["Volume"].astype(float)
            c["adv_ma20"] = dv.rolling(20, min_periods=10).mean().shift(1)
            c["signal"] = 0
            c["rank_score"] = np.nan
            cikti[tk] = c

        for _, gun_grup in panel.groupby("gun", sort=True):
            gun = gun_grup["gun"].iloc[0]
            if gun not in izinli_gunler:
                continue
            if bool(self.config.get("use_regime_filter", False)):
                if "regime_ok" not in gun_grup.columns:
                    continue
                ro = gun_grup["regime_ok"].iloc[0]
                if not bool(ro):
                    continue
            elif not self._rejim_gunuygunmu(gun_grup):
                continue

            gecerli = gun_grup.dropna(subset=["momentum"])
            if min_adv_f is not None and min_adv_f > 0 and "adv_ma20" in gecerli.columns:
                gecerli = gecerli[gecerli["adv_ma20"] >= min_adv_f]
            gecerli = gecerli.dropna(subset=["momentum"])
            if gecerli.empty:
                continue

            if vol_pct_f is not None and 0 < vol_pct_f < 1 and "rv20" in gecerli.columns:
                gv = gecerli.dropna(subset=["rv20"])
                if not gv.empty:
                    esik = gv["rv20"].quantile(vol_pct_f)
                    gecerli = gv[gv["rv20"] <= esik]

            if gecerli.empty:
                continue

            if coklu and (agirlik_vol > 0 or agirlik_boyut > 0):
                mom_s = gecerli["momentum"].rank(method="average", pct=True)
                skor = mom_s.copy()
                if agirlik_vol > 0 and "rv20" in gecerli.columns:
                    rv_s = gecerli["rv20"].rank(method="average", pct=True)
                    skor = skor - agirlik_vol * rv_s
                if agirlik_boyut > 0 and "adv_ma20" in gecerli.columns:
                    adv_log = np.log(gecerli["adv_ma20"].clip(lower=1.0))
                    adv_s = adv_log.rank(method="average", pct=True)
                    skor = skor - agirlik_boyut * adv_s
                gecerli = gecerli.copy()
                gecerli["_rank_score"] = skor
                adet = min(top_k, len(gecerli))
                ust = gecerli.nlargest(adet, "_rank_score", keep="first")
            else:
                adet = min(top_k, len(gecerli))
                ust = gecerli.nlargest(adet, "momentum", keep="first")

            for tarih, satir in ust.iterrows():
                tk = str(satir["ticker"])
                if tk not in cikti:
                    continue
                if tarih not in cikti[tk].index:
                    continue
                cikti[tk].loc[tarih, "signal"] = 1
                if "_rank_score" in satir.index and pd.notna(satir["_rank_score"]):
                    cikti[tk].loc[tarih, "rank_score"] = float(satir["_rank_score"])
                else:
                    cikti[tk].loc[tarih, "rank_score"] = float(satir["momentum"])

        return cikti
