from __future__ import annotations

"""
Deney metadata yardımcı modülü.

Amaç:
- Replay, scan ve diğer deney runner'ları için output klasörüne standart bir
  `run_metadata.json` dosyası yazmak.

Notlar:
- Strateji davranışını değiştirmez; sadece konfigürasyon / kimlik bilgisi yazar.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import json

BASELINE_NAME = "canonical_breakout_v2_paper_baseline"


def _infer_universe_name(ticker_file: Optional[str]) -> Optional[str]:
    if not ticker_file:
        return None
    s = str(ticker_file).lower()
    if "nasdaq100" in s:
        return "nasdaq100"
    if "sp500" in s:
        return "sp500"
    return None


def write_run_metadata(output_dir: str | Path, metadata: Dict[str, Any]) -> None:
    """
    Verilen output klasörüne standart bir run_metadata.json yazar.

    Zorunlu alanlar:
    - baseline_name (içeride otomatik doldurulur)
    - metadata_version
    - generated_at (UTC ISO)

    Diğer alanlar caller tarafından metadata sözlüğüne eklenir.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).isoformat()

    base: Dict[str, Any] = {
        "baseline_name": BASELINE_NAME,
        "metadata_version": 1,
        "generated_at": now,
    }
    # Kullanıcının verdiği alanlar base'i override edebilir (gerekirse)
    base.update(metadata)

    # Evren adı, ticker_file üzerinden tahmin edilebiliyorsa ekle (varsa override etmez)
    tf = base.get("ticker_file")
    if "universe_name" not in base:
        base["universe_name"] = _infer_universe_name(tf)

    path = out_dir / "run_metadata.json"
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=2)
    except Exception:
        # Metadata yazılamazsa sessizce yut; strateji davranışı etkilenmemeli.
        return

