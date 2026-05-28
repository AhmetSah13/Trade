# -*- coding: utf-8 -*-
"""
Hold suresi robustluk: max_hold 3 / 5 / 7 / 10 karsilastirmasi (tek veri seti).

Kullanim (proje kokunden):
  venv\\Scripts\\python.exe scripts/cross_momentum_hold_robustlik.py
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


def main() -> None:
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    ust = PROJECT_ROOT / "outputs" / "research" / f"cross_momentum_hold_robust_{damga}"
    ust.mkdir(parents=True, exist_ok=True)

    sablon = PROJECT_ROOT / "config" / "cross_momentum.yaml"
    ham_temel = load_config(sablon)
    ham_temel.pop("walkforward", None)

    sonuclar = []
    for gun in (3, 5, 7, 10):
        ham = deepcopy(ham_temel)
        if "backtest" not in ham or not isinstance(ham["backtest"], dict):
            ham["backtest"] = {}
        ham["backtest"]["max_hold"] = gun
        cfg = _birlesik_konfig(deepcopy(ham))
        alt = ust / f"hold_{gun}"
        oz = tek_calistirma(cfg, ham, "cross_sectional_momentum", sablon, alt)
        sonuclar.append(
            {
                "max_hold": gun,
                "islem": oz.get("islem_sayisi"),
                "sharpe_yillik": round(float(oz.get("sharpe_gunluk_yillik") or 0), 4),
                "cagr": round(float(oz.get("cagr") or 0), 6),
                "max_dd": round(float(oz.get("max_drawdown_sermaye") or 0), 4),
            }
        )

    (ust / "ozet.json").write_text(
        json.dumps(sonuclar, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("=== Hold robustluk (3/5/7/10) ===")
    print(f"Cikti: {ust}")
    for s in sonuclar:
        print(s)


if __name__ == "__main__":
    main()
