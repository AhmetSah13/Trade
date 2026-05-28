# -*- coding: utf-8 -*-
"""
Pullback DENEY A (gevşek) vs DENEY B (sert) tek tabloda karşılaştırır.

Kullanım (proje kökünden):
  venv\\Scripts\\python.exe scripts/pullback_ab_karsilastirma.py
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

_KOK = Path(__file__).resolve().parents[1]
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))

from config.paths import PROJECT_ROOT

from src.run_research import _birlesik_konfig, tek_calistirma
from src.utils.config_loader import load_config


def _satir(etiket: str, oz: dict) -> dict:
    return {
        "deney": etiket,
        "islem_sayisi": oz.get("islem_sayisi", 0),
        "sharpe_yillik": round(float(oz.get("sharpe_gunluk_yillik") or 0.0), 4),
        "cagr": round(float(oz.get("cagr") or 0.0), 6),
        "max_dd": round(float(oz.get("max_drawdown_sermaye") or 0.0), 4),
        "sermaye_son": round(float(oz.get("sermaye_son") or 0.0), 2),
        "ort_kazanc": oz.get("ortalama_kazanc"),
        "ort_kayip": oz.get("ortalama_kayip"),
    }


def main() -> None:
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    ust = PROJECT_ROOT / "outputs" / "research" / f"pullback_ab_{damga}"
    ust.mkdir(parents=True, exist_ok=True)

    sonuclar = []
    for yol, etik in [
        ("config/pullback_experiment_a.yaml", "A_gevsek"),
        ("config/pullback_experiment_b.yaml", "B_sert"),
        ("config/pullback_experiment_c.yaml", "C_ultra_hard"),
    ]:
        cfg_p = PROJECT_ROOT / yol
        ham = load_config(cfg_p)
        cfg = _birlesik_konfig(deepcopy(ham))
        alt = ust / etik
        oz = tek_calistirma(cfg, ham, "pullback_trend", cfg_p, alt)
        sonuclar.append(_satir(etik, oz))

    tablo = Path(ust / "karsilastirma.json")
    tablo.write_text(json.dumps(sonuclar, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Pullback A vs B vs C ===")
    print(f"Cikti: {ust}")
    for s in sonuclar:
        print(s)
    a, b, c = sonuclar[0], sonuclar[1], sonuclar[2]
    print("\n--- Ozet ---")
    print(f"Islem A={a['islem_sayisi']} B={b['islem_sayisi']} C={c['islem_sayisi']}")
    print(f"Sharpe(yillik) A={a['sharpe_yillik']} B={b['sharpe_yillik']} C={c['sharpe_yillik']}")
    print(f"CAGR A={a['cagr']} B={b['cagr']} C={c['cagr']}")
    if b["sharpe_yillik"] > a["sharpe_yillik"] and b["cagr"] > a["cagr"]:
        print("\nB, A'ya gore goreceli iyilesme (hipotez: secim onemli).")
    if c["islem_sayisi"] < b["islem_sayisi"] and c["sharpe_yillik"] >= b["sharpe_yillik"]:
        print("C: daha az islem, Sharpe B'den dusuk degil / daha iyi — kalite yolu destekler.")


if __name__ == "__main__":
    main()
