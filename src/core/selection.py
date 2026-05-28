# -*- coding: utf-8 -*-
"""Evren genelinde günlük en iyi sinyal seçimi (skor tabanlı)."""

from __future__ import annotations

from typing import Dict, Set, Tuple

import pandas as pd


def gunluk_ust_k_izin_kumesi(
    veri: Dict[str, pd.DataFrame],
    top_k: int,
) -> Set[Tuple[str, pd.Timestamp]]:
    """
    Her takvim gününde signal==1 olan satırlar arasından en yüksek top_k skoru seçer.
    Dönüş: {(ticker, gün_normalleştirilmiş)} kümesi.
    """
    if top_k <= 0:
        return set()
    satirlar: list[dict] = []
    for tk, df in veri.items():
        if df is None or df.empty or "signal" not in df.columns:
            continue
        for i in range(len(df)):
            sv = df["signal"].iloc[i]
            if sv != 1 and not (isinstance(sv, float) and sv == 1.0):
                continue
            ts = df.index[i]
            gun = pd.Timestamp(ts).normalize()
            skor = df["score"].iloc[i]
            try:
                skor_f = float(skor)
            except (TypeError, ValueError):
                skor_f = 0.0
            if pd.isna(skor_f):
                skor_f = 0.0
            satirlar.append({"ticker": tk, "gun": gun, "score": skor_f})

    if not satirlar:
        return set()

    gdf = pd.DataFrame(satirlar)
    izinli: Set[Tuple[str, pd.Timestamp]] = set()
    for _, grp in gdf.groupby("gun", sort=True):
        ust = grp.nlargest(min(top_k, len(grp)), "score")
        for _, r in ust.iterrows():
            izinli.add((str(r["ticker"]), r["gun"]))
    return izinli


def sinyalleri_gunluk_top_k_ile_kirp(
    veri: Dict[str, pd.DataFrame],
    top_k: int,
) -> None:
    """
    Her DataFrame'de signal=1 olan satırları, günlük top_k dışında sıfırlar (yerinde).
    top_k <= 0 ise seçim yapılmaz (tüm sinyaller kalır).
    """
    if top_k <= 0:
        return
    izinli = gunluk_ust_k_izin_kumesi(veri, top_k)
    for tk, df in veri.items():
        if "signal" not in df.columns:
            continue
        yeni = df["signal"].astype(int).copy()
        for i in range(len(df)):
            sv = int(yeni.iloc[i]) if not pd.isna(yeni.iloc[i]) else 0
            if sv != 1:
                continue
            gun = pd.Timestamp(df.index[i]).normalize()
            if (tk, gun) not in izinli:
                yeni.iloc[i] = 0
        df["signal"] = yeni
