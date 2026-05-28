# -*- coding: utf-8 -*-
"""Portföy sermaye eğrisi: CAGR, yıllık Sharpe, kalite senaryosu."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .metrics import sharpe


def islem_gunleri_yillari(tarihler: List[pd.Timestamp]) -> float:
    """İlk ve son tarih arasındaki yaklaşık yıl (takvim)."""
    if len(tarihler) < 2:
        return 0.0
    a = pd.Timestamp(tarihler[0]).to_pydatetime()
    b = pd.Timestamp(tarihler[-1]).to_pydatetime()
    gun = max((b - a).days, 1)
    return gun / 365.25


def cagr_sermaye(baslangic: float, bitis: float, yil: float) -> float:
    """Bileşik yıllık büyüme oranı."""
    if baslangic <= 0 or yil <= 0 or bitis <= 0:
        return float("nan")
    return float((bitis / baslangic) ** (1.0 / yil) - 1.0)


def sharpe_gunluk_yillik(gunluk_getiriler: List[float], islem_gunu_sayisi: int = 252) -> float:
    """Günlük getiri serisinden yıllıklandırılmış Sharpe (basit: sqrt(252) * günlük Sharpe)."""
    ham = sharpe(gunluk_getiriler)
    return float(ham * np.sqrt(islem_gunu_sayisi))


def kalite_senaryosu(
    sharpe_yillik: float,
    max_dd_sermaye: float,
) -> Tuple[str, str]:
    """
    A: Sharpe < 0.5 → edge zayıf
    B: Sharpe ~ 1.0 ama DD yüksek → portföy/risk kötü
    C: Sharpe > 1.2 → sistem ciddi
    """
    sy = sharpe_yillik if np.isfinite(sharpe_yillik) else 0.0
    dd = max_dd_sermaye if np.isfinite(max_dd_sermaye) else 1.0
    if sy < 0.5:
        return "A", "Sharpe (yillik) 0.5 alti: edge zayif veya gurultu."
    if sy >= 1.2:
        return "C", "Sharpe (yillik) 1.2 ustu: ciddi seviye adayi (OOS sart)."
    if sy >= 0.5 and dd > 0.35:
        return "B", "Sharpe orta ama drawdown yuksek: risk veya portfoy yapisi zayif olabilir."
    return "ARASI", "Gri bolge: daha fazla ornek ve walk-forward gerekir."


def portfoy_ozet_raporu(
    gunluk_tarih: List[pd.Timestamp],
    gunluk_equity: List[float],
    gunluk_getiri: List[float],
    baslangic_sermaye: float,
    max_dd_sermaye: float,
) -> Dict[str, Any]:
    """CAGR, Sharpe yıllık, senaryo yorumu."""
    yil = islem_gunleri_yillari(gunluk_tarih)
    son_eq = gunluk_equity[-1] if gunluk_equity else baslangic_sermaye
    cg = cagr_sermaye(baslangic_sermaye, son_eq, yil)
    sy = sharpe_gunluk_yillik(gunluk_getiri)
    kod, aciklama = kalite_senaryosu(sy, max_dd_sermaye)
    return {
        "cagr": cg,
        "sharpe_gunluk_ham": sharpe(gunluk_getiri),
        "sharpe_gunluk_yillik": sy,
        "orneklem_yil": yil,
        "kalite_senaryo_kodu": kod,
        "kalite_senaryo_aciklama": aciklama,
    }
