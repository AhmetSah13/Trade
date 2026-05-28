# -*- coding: utf-8 -*-
"""
Kuyruk (tail) odaklı strateji tanısı: en iyi işlemler toplam kazanca ne kadar hükmediyor?
"""

from __future__ import annotations

from typing import Any, Dict, List


def islem_dolar_pnl(t: Dict[str, Any]) -> float:
    """Yaklaşık gerçekleşen dolar PnL (komisyonsuz)."""
    s = float(t.get("shares") or 0.0)
    e = float(t.get("entry_price") or 0.0)
    r = float(t.get("return_pct") or 0.0)
    return s * e * r


def kuyruk_konsantrasyonu(
    islemler: List[Dict[str, Any]],
    ust_n: int = 20,
) -> Dict[str, Any]:
    """
    Kazanan işlemlerde: en yüksek PnL'li üst N işlemin, toplam brüt kazanca oranı.
    Oran ~0.8+ ise 'tail-driven / kuyruk yakalama' hipotezi güçlenir.
    """
    if not islemler:
        return {
            "ust_n": ust_n,
            "kazanan_islem_sayisi": 0,
            "brut_kazanc_toplam": 0.0,
            "ust_n_kazanc_toplam": 0.0,
            "ust_n_kazanca_oran": None,
            "kuyruk_orani_anlamli": False,
            "tail_driven_adayi": False,
        }

    kazananlar = [t for t in islemler if float(t.get("return_pct") or 0) > 0]
    if not kazananlar:
        return {
            "ust_n": ust_n,
            "kazanan_islem_sayisi": 0,
            "brut_kazanc_toplam": 0.0,
            "ust_n_kazanc_toplam": 0.0,
            "ust_n_kazanca_oran": None,
            "kuyruk_orani_anlamli": False,
            "tail_driven_adayi": False,
        }

    pnls = sorted([islem_dolar_pnl(t) for t in kazananlar], reverse=True)
    brut = sum(pnls)
    n = min(ust_n, len(pnls))
    ust_toplam = sum(pnls[:n])
    oran = float(ust_toplam / brut) if brut > 0 else None
    # Kazanan sayisi ust_n'den azsa oran her zaman 1.0 olur; tanı anlamsız.
    yeterli_ornek = len(kazananlar) > ust_n
    tail_aday = bool(
        oran is not None and oran >= 0.80 and yeterli_ornek
    )
    return {
        "ust_n": ust_n,
        "kazanan_islem_sayisi": len(kazananlar),
        "brut_kazanc_toplam": brut,
        "ust_n_kazanc_toplam": ust_toplam,
        "ust_n_kazanca_oran": oran,
        "kuyruk_orani_anlamli": yeterli_ornek,
        "tail_driven_adayi": tail_aday,
    }
