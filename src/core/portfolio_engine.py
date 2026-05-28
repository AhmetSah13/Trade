# -*- coding: utf-8 -*-
"""
Portföy ve pozisyon boyutu (iskelet).

Günlük top_k seçimi selection modülünde yapılır.
İleride: açık pozisyon takibi, marj, korelasyon limitleri.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class PortfoyAyarlari:
    """Araştırma portföy parametreleri."""

    gunluk_ust_sinyal: int = 10
    boyutlandirma: str = "equal"
    """equal: her slot teorik olarak 1/top_k sermaye (rapor notu)."""


def esit_agirlik_getiri_olcegi(getiriler: List[float], slot_sayisi: int) -> List[float]:
    """
    Tüm işlemlerin aynı anda açık ve eşit ağırlıklı olduğu basit varsayım.
    Portföy günlük getirisi ≈ ortalama; burada işlem bazlı ölçek: r * (1/slot).
    """
    if slot_sayisi <= 0:
        return getiriler
    k = 1.0 / float(slot_sayisi)
    return [float(r) * k for r in getiriler]
