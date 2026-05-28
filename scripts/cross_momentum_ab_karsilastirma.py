# -*- coding: utf-8 -*-
"""
Kesit momentum: A (günlük + ATR çıkış) vs B (rejim + 5 gün rebalance + 5 gün tut).

Kullanım (proje kökünden):
  venv\\Scripts\\python.exe scripts/cross_momentum_ab_karsilastirma.py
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
        "senaryo": etiket,
        "islem_sayisi": oz.get("islem_sayisi", 0),
        "sharpe_yillik": round(float(oz.get("sharpe_gunluk_yillik") or 0.0), 4),
        "cagr": round(float(oz.get("cagr") or 0.0), 6),
        "max_dd": round(float(oz.get("max_drawdown_sermaye") or 0.0), 4),
        "sermaye_son": round(float(oz.get("sermaye_son") or 0.0), 2),
    }


def main() -> None:
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    ust = PROJECT_ROOT / "outputs" / "research" / f"cross_momentum_ab_{damga}"
    ust.mkdir(parents=True, exist_ok=True)

    karsilastirma = []
    for yol, etik in [
        ("config/cross_momentum_A_atr.yaml", "A_gunluk_atr_cikis"),
        ("config/cross_momentum_B_time5.yaml", "B_rejim_rebal5_hold5"),
    ]:
        cfg_p = PROJECT_ROOT / yol
        ham = load_config(cfg_p)
        cfg = _birlesik_konfig(deepcopy(ham))
        alt = ust / etik
        oz = tek_calistirma(cfg, ham, "cross_sectional_momentum", cfg_p, alt)
        karsilastirma.append(_satir(etik, oz))

    tablo = ust / "ab_karsilastirma.json"
    tablo.write_text(json.dumps(karsilastirma, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Kesit momentum A vs B ===")
    print(f"Cikti: {ust}")
    for s in karsilastirma:
        print(s)
    a, b = karsilastirma[0], karsilastirma[1]
    print("\n--- Kisa yorum ---")
    if b["sharpe_yillik"] > a["sharpe_yillik"] and b["max_dd"] < a["max_dd"]:
        print("B: Sharpe daha yuksek ve MaxDD daha dusuk (bu ornekte).")
    elif b["sharpe_yillik"] > a["sharpe_yillik"]:
        print("B: Sharpe daha yuksek; MaxDD karsilastirmasi tabloya bakin.")
    else:
        print("Bu orneklemde B, A'yi net asmamis olabilir; parametre ve OOS ile devam.")


if __name__ == "__main__":
    main()
