# -*- coding: utf-8 -*-
"""
Yürüyen pencere: her satır için test (OOS) giriş tarih aralığı tanımlanır.
Eğitim penceresi raporu isteğe bağlı; varsayılan odak test metrikleridir.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List

# Varsayılan: yıl bazlı OOS (YAML yoksa). Özel pencereler için config/walkforward kullanın.
VARSAYILAN_WALKFORWARD_PENCERELERI: List[Dict[str, str]] = [
    {
        "ad": "wf_2016_2019_train_2020_test",
        "train_baslangic": "2016-01-01",
        "train_bitis": "2019-12-31",
        "test_baslangic": "2020-01-01",
        "test_bitis": "2020-12-31",
    },
    {
        "ad": "wf_2017_2020_train_2021_test",
        "train_baslangic": "2017-01-01",
        "train_bitis": "2020-12-31",
        "test_baslangic": "2021-01-01",
        "test_bitis": "2021-12-31",
    },
    {
        "ad": "wf_2018_2021_train_2022_test",
        "train_baslangic": "2018-01-01",
        "train_bitis": "2021-12-31",
        "test_baslangic": "2022-01-01",
        "test_bitis": "2022-12-31",
    },
]


def yaml_pencereleri_al(ham_cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    """walkforward.windows YAML listesini okur; yoksa varsayılanı döner."""
    wf = ham_cfg.get("walkforward") or {}
    pencereler = wf.get("windows")
    if isinstance(pencereler, list) and pencereler:
        cikti: List[Dict[str, str]] = []
        for i, p in enumerate(pencereler):
            if not isinstance(p, dict):
                continue
            cikti.append(
                {
                    "ad": str(p.get("ad") or f"pencere_{i + 1}"),
                    "train_baslangic": str(p["train_start"]),
                    "train_bitis": str(p["train_end"]),
                    "test_baslangic": str(p["test_start"]),
                    "test_bitis": str(p["test_end"]),
                }
            )
        return cikti
    return deepcopy(VARSAYILAN_WALKFORWARD_PENCERELERI)


def konfig_test_giris_araligi(cfg: Dict[str, Any], pen: Dict[str, str]) -> Dict[str, Any]:
    """Backtester'ın entry_start / entry_end alanlarını test penceresine ayarlar."""
    out = dict(cfg)
    out["entry_start"] = pen["test_baslangic"]
    out["entry_end"] = pen["test_bitis"]
    return out


def konfig_train_giris_araligi(cfg: Dict[str, Any], pen: Dict[str, str]) -> Dict[str, Any]:
    """İsteğe bağlı IS raporu için eğitim giriş aralığı."""
    out = dict(cfg)
    out["entry_start"] = pen["train_baslangic"]
    out["entry_end"] = pen["train_bitis"]
    return out
